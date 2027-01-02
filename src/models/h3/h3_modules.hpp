#pragma once

#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// Dynamically probed dimensions for all 35 non-block tensors in MiniMax-H3.
struct H3NonBlockDims {
    int32_t hidden_size = 0;         // e.g. 5376
    int32_t num_heads = 0;           // e.g. 56
    int32_t head_dim = 0;            // e.g. 128
    int32_t ffn_size = 0;            // e.g. 14336
    int32_t text_dim = 0;            // e.g. 5120
    int32_t time_freq_dim = 0;       // e.g. 256
    int32_t time_hidden_dim = 0;     // e.g. 5376
    int32_t time_embed_dim = 0;      // e.g. 2688
    int32_t video_patch_dim = 0;     // e.g. 96 (C=24 * 1 * 2 * 2)
    int32_t video_channels = 0;      // e.g. 24
    int32_t patch_t = 1;
    int32_t patch_h = 2;
    int32_t patch_w = 2;
    int32_t audio_patch_dim = 0;     // e.g. 32
    int32_t audio_channels = 2;
    int32_t rope_inv_freq_len = 0;   // e.g. 16 -> half_rot = 48, rot_dim = 96
    int32_t refiner_layers = 0;      // e.g. 2
    int32_t final_modalities = 1;    // e.g. 1 (FinalLayer AdalnProj expand=2, modalities=1 -> 10752)
    bool use_adaln_curves = false;   // true for curve-form checkpoints (adaln_t_table, no time_embedder, apply_silu=false)
    int32_t adaln_curve_rows = 0;    // e.g. 1025 for MiniMax-H3-Image
    int32_t pdd_steps = 1;           // e.g. 6 for MiniMax-H3-Image PDD 6-head bank
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    float final_norm_eps = 1e-5f;
};

struct H3RefinerLayerWeights {
    const __hip_bfloat16* norm1_w = nullptr;    // [hidden]
    const __hip_bfloat16* norm2_w = nullptr;    // [hidden]
    const __hip_bfloat16* qkv_w = nullptr;      // [3 * inner, hidden]
    const __hip_bfloat16* q_norm_w = nullptr;   // [head_dim]
    const __hip_bfloat16* k_norm_w = nullptr;   // [head_dim]
    const __hip_bfloat16* out_w = nullptr;      // [hidden, inner]
    const __hip_bfloat16* fc1_w = nullptr;      // [2 * ffn, hidden]
    const __hip_bfloat16* fc2_w = nullptr;      // [hidden, ffn]
};

struct H3ModulesWorkspace {
    int32_t max_m = 0;
    int32_t max_l_txt = 0;
    int32_t max_video_tokens = 0;
    int32_t max_audio_tokens = 0;

    // TimeEmbedder scratch
    float* te_sinusoid_f32 = nullptr;   // [max_m, time_freq_dim]
    float* te_hidden_f32 = nullptr;     // [max_m, time_hidden_dim]
    float* te_out_f32 = nullptr;        // [max_m, time_embed_dim]

    // TokenRefiner scratch
    __hip_bfloat16* ref_norm_bf16 = nullptr;   // [max_l_txt, hidden]
    __hip_bfloat16* ref_qkv_bf16 = nullptr;    // [max_l_txt, 3 * inner]
    __hip_bfloat16* ref_attn_bf16 = nullptr;   // [max_l_txt, inner]
    __hip_bfloat16* ref_fc1_bf16 = nullptr;    // [max_l_txt, 2 * ffn]
    __hip_bfloat16* ref_mlp_in_bf16 = nullptr; // [max_l_txt, ffn]
    __hip_bfloat16* ref_proj_bf16 = nullptr;   // [max_l_txt, hidden]

    // PatchEmbed / FinalLayer scratch
    int32_t max_proj_chunk = 0;
    float* patch_buf_f32 = nullptr;            // [max(max_video_tokens*96, max_audio_tokens*32)]
    float* proj_f32 = nullptr;                 // [min(max(max_video_tokens, max_audio_tokens), kMaxProjChunkTokens), hidden]
    __hip_bfloat16* final_tsilu_bf16 = nullptr;// [max_m, time_embed_dim]
    __hip_bfloat16* final_adaln_bf16 = nullptr;// [max_m * final_modalities, 2 * hidden]
};

// Device kernel launchers implemented in h3_modules.hip (all 0-spill, 0-scratch, 0-ds_bpermute)
void launch_time_sinusoid_f32(
    const float* t_f32,
    float* out_emb_f32,
    int32_t M,
    int32_t freq_dim,
    hipStream_t stream);

// Curve-form AdaLN table linear interpolation (matches ComfyUI MiniMaxH3Model::_time_embedding):
//   pos = clamp(t, 0, 1) * (table_rows - 1), i0 = min(floor(pos), table_rows - 2),
//   val = lerp(table[i0, c], table[i0 + 1, c], pos - i0).
void launch_adaln_curve_interp_f32(
    const float* t_f32,
    const float* adaln_t_table_f32,
    __hip_bfloat16* out_bf16,
    float* out_f32_opt,
    int32_t M,
    int32_t table_rows,
    int32_t embed_dim,
    hipStream_t stream);

void launch_silu_inplace_f32(
    float* x,
    int64_t n,
    hipStream_t stream);

void launch_silu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int64_t n,
    hipStream_t stream);

void launch_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t n,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int32_t rows,
    int32_t cols,
    float eps,
    hipStream_t stream);

// Per-head QK RMSNorm in-place on packed qkv [S, 3 * H * D] (no RoPE, used by TokenRefiner)
void launch_qk_rmsnorm_no_rope_inplace_bf16(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps,
    hipStream_t stream);

// Exact FP32-accumulated Dense Attention for short text sequences (L_txt <= ~1024)
// Reads Q, K, V directly from packed qkv [L, 3 * H * D], writes contiguous [L, H * D] BF16.
void launch_refiner_dense_attn_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale,
    hipStream_t stream);

// SwiGLU on [rows, 2 * ffn] ([gate | up] split-half): out[r, c] = silu(fc1[r, c]) * fc1[r, c + ffn]
void launch_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    __hip_bfloat16* out_bf16,
    int32_t rows,
    int32_t ffn,
    hipStream_t stream);

void launch_add_inplace_bf16(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    int64_t n,
    hipStream_t stream);

// Video patchify (pad H/W to multiple of patch_h/patch_w with replicate/edge or zero? See ComfyUI pad_to_patch_size)
// ComfyUI pad_to_patch_size uses circular/reflect/constant=0? Checked in model.py -> pad_to_patch_size!
void launch_patchify_video_f32(
    const float* video_ncthw, // [1, C, T, H, W]
    float* out_patches_f32,   // [T * (H_pad/ph) * (W_pad/pw), C * pt * ph * pw]
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    hipStream_t stream);

void launch_unpatchify_video_f32(
    const float* rows_f32,    // [t_tok * h_tok * w_tok, C * pt * ph * pw]
    float* out_video_ncthw,   // [1, C, T_orig, H_orig, W_orig]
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
    hipStream_t stream);

void launch_pack_audio_f32(
    const float* audio_f32,   // [1, C=32, ch=2, Ta]
    float* out_rows_f32,      // [ch * Ta, C]
    int32_t C,
    int32_t ch,
    int32_t Ta,
    hipStream_t stream);

void launch_unpack_audio_f32(
    const float* rows_f32,    // [ch * Ta, C]
    float* out_audio_f32,     // [1, C, ch, Ta]
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream);

// 3-axis RoPE cos/sin generator from position_ids [S, 3] (F64 or F32) x inv_freq [16] -> cos_f32, sin_f32 [S, 48]
void launch_rope_3axis_cos_sin_from_f64(
    const double* pos_f64,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream);

void launch_rope_3axis_cos_sin_from_f32(
    const float* pos_f32,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream);

// FinalLayer modulation: h_f32[r, c] = float(bf16_rmsnorm(x[start + r]) * (1 + scale[mod_row]) + shift[mod_row])
// Matches model.py FinalLayer._modulate exact BF16 intermediate rounding then .to(torch.float32)!
void launch_final_modulate_to_f32(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16, // [M * final_modalities, 2 * hidden] ([shift | scale])
    float* out_mod_f32,               // [seg_len, hidden]
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps,
    hipStream_t stream);

// R3-5a Wave32 0-spill fused Video PatchEmbed: circular-pad + linear_f32 + BF16 RNE in 1 pass
void launch_video_patch_embed_fused_bf16(
    const float* video_ncthw_f32,     // [1, C, T, H, W]
    const float* weight_f32,          // [hidden, C*pt*ph*pw]
    const float* bias_f32,            // [hidden] (optional, may be nullptr)
    __hip_bfloat16* out_tokens_bf16,  // [t_tok * h_tok * w_tok, hidden]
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
    hipStream_t stream);

// R3-5a Wave32 0-spill fused Audio PatchEmbed: [1, C, ch, Ta] -> [ch * Ta, hidden] BF16 in 1 pass
void launch_audio_patch_embed_fused_bf16(
    const float* audio_f32,           // [1, C, ch, Ta]
    const float* weight_f32,          // [hidden, C]
    const float* bias_f32,            // [hidden] (optional, may be nullptr)
    __hip_bfloat16* out_tokens_bf16,  // [ch * Ta, hidden]
    int32_t C,
    int32_t ch,
    int32_t Ta,
    int32_t hidden,
    hipStream_t stream);

// R3-5a Wave32 0-spill fused FinalLayer Video: exact BF16 modulate + FP32 linear + unpatchify/crop (-out)
// When d_mod_row_opt != nullptr, reads mod_row from GPU memory for zero-recapture HIP Graphs.
void launch_final_modulate_linear_unpatchify_video(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16, // [M * final_modalities, 2 * hidden]
    const float* weight_f32,          // [C*pt*ph*pw, hidden]
    const float* bias_f32,            // [C*pt*ph*pw] (optional, may be nullptr)
    float* out_video_ncthw_f32,       // [1, C, T_orig, H_orig, W_orig]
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
    hipStream_t stream);

// R3-5a Wave32 0-spill fused FinalLayer Audio: exact BF16 modulate + FP32 linear + unpack (-out)
// When d_mod_row_opt != nullptr, reads mod_row from GPU memory for zero-recapture HIP Graphs.
void launch_final_modulate_linear_unpack_audio(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16, // [M * final_modalities, 2 * hidden]
    const float* weight_f32,          // [C, hidden]
    const float* bias_f32,            // [C] (optional, may be nullptr)
    float* out_audio_f32,             // [1, C, ch, Ta]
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
    hipStream_t stream);

// Device-resident FP64-accumulating Euler / CFG / Keyframe Reinject kernels (compiled with -ffp-contract=off)
void launch_init_euler_state_f64acc(
    const float* d_noise,
    const float* d_init,
    float* d_x_out,
    size_t n,
    float sigma0,
    bool partial_denoise,
    hipStream_t stream);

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
    hipStream_t stream);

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
    hipStream_t stream);

void launch_writeback_video_post_step_f64acc(
    float* d_x_next_inplace,
    const float* d_video_clean,
    const float* d_mask_t,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    hipStream_t stream);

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
    hipStream_t stream);

void launch_writeback_audio_post_step_f64acc(
    float* d_x_next_inplace,
    const float* d_audio_clean,
    const float* d_mask_l,
    int32_t planes,
    int32_t L,
    bool lock_audio,
    hipStream_t stream);

// W4-MODULES: Dual-Clock b-Exact ABM32-PEC fused single-step kernel (FP64 accumulation).
// Computes: x^{(n+1)} = x^{(n)} + c0 * v^{(n)} + c1 * v^{(n-1)} + c2 * v^{(n-2)}
// with optional fused CFG (when cfg_scale > 1.0f && d_v_uncond != nullptr) and optional
// in-place history shift (d_v_hist2 <- d_v_hist1, d_v_hist1 <- v^{(n)}).
// Red-team guardrail: whenever d_mask_t != nullptr and mask > 0.0f (FL2VA keyframes and
// soft-feathered boundary pixels), strictly forces 1st-order Euler (c0 = dt_euler, c1 = c2 = 0).
// Mask indexing: when mask_len == 0, reads d_mask_t[idx]; when mask_len > 0, reads
// d_mask_t[(idx / mask_inner_stride) % mask_len] (e.g., mask_inner_stride=H*W, mask_len=T for video).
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
    hipStream_t stream);

// v0.5.0 Dual-Clock UniPC-bh2+ fused single-step kernel (FP64 accumulation) with optional
// 24-channel per-voxel (t,h,w) joint-L2 isotropic soft TVD gating (tvd_beta == 0 -> 100% lossless).
void launch_cfg_unipc_step_f64acc(
    float* d_x_inout,
    const float* d_x_model_in,
    const float* d_v_cond,
    const float* d_v_uncond,
    float* d_v_hist1,
    float* d_v_hist2,
    size_t n,
    int32_t channels,
    int32_t spatial_hw,
    float cfg_scale,
    double c0,
    double c1,
    double c2,
    double dt_euler,
    bool update_history,
    float tvd_beta,
    const float* d_mask_t,
    size_t mask_inner_stride,
    size_t mask_len,
    uint32_t* d_nan_flag,
    hipStream_t stream);

// v0.5.0 3D Sparse v2 options: isolate causal t_lat=0 into 1x8x8=64 2D anchor bricks,
// build 3D temporal halo neighbors {prev_t, self, next_t}, and compute B1->B2 Laplacian priority.
struct H3CubePermV2Config {
    bool isolate_causal_t0 = true;   // Separate t_lat=0 (and tail remainder) into 1x8x8 anchor bricks
    float t0_anchor_min_ratio = 0.35f;
    int32_t token_aug = 64;          // Rescue budget for isolated fine-detail tokens
    float homogeneity_guard = 0.82f; // SpargeAttn rho_hom >= 0.82 guard
};

struct H3TemporalHaloNeighbors {
    int32_t prev_qb = -1;
    int32_t self_qb = -1;
    int32_t next_qb = -1;
}; // Indexed by 64-token Spark query block id

void build_phase_aligned_4x4x4_cube_permutation_v2(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    int32_t base_linear_index,
    const H3CubePermV2Config& cfg,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr,
    std::vector<H3TemporalHaloNeighbors>* out_temporal_halo = nullptr);

// Compute per-64-token-brick 3D Laplacian energy priority from noiseless Stage C z_up [1, C, T, H, W].
void compute_3d_laplacian_brick_priority(
    const float* z_up_ncthw,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    const std::vector<int32_t>& perm_idx,
    std::vector<float>& out_brick_priority);

// v0.6.0 Wave 3: GPU 3D Laplacian brick priority directly from device Stage C z_up [1, C, T, H, W]
// into normalized [0, 1] out_brick_priority [NK] (zero host copy).
void launch_compute_3d_laplacian_brick_priority(
    const float* d_z_up_ncthw,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    const int32_t* d_perm_idx,
    int32_t vid_seg_start,
    int32_t vid_tokens,
    int32_t total_nk,
    float* d_out_brick_priority,
    hipStream_t stream);

// v0.5.0 16-token micro-brick DC-FBCache drift gate summary (544p Draft opt-in only; B2 forbidden).
struct H3DcFbCacheGateMetrics {
    float max_brick16_drift = 0.0f; // Gate < 0.14
    float p995_token_drift = 0.0f;  // Gate < 0.22
    float max_audio_drift = 0.0f;   // Gate < 0.040
    uint32_t pass_flag = 0;         // 1 iff all three gates satisfied
}; // 16 B device-resident summary

void launch_dc_fbcache_drift_gate_bf16(
    const __hip_bfloat16* d_curr_dyn_bf16,
    const __hip_bfloat16* d_prev_dyn_bf16,
    int32_t n_vid_tokens,
    int32_t n_aud_tokens,
    int32_t hidden,
    float brick16_thresh,
    float p995_thresh,
    float audio_thresh,
    H3DcFbCacheGateMetrics* d_out_metrics,
    hipStream_t stream);

// W4-MODULES: Segment descriptor for full-sequence 4x4x4 cube permutation (supports Text,
// RefAudio, Audio, multiple RV2V multi-frame CondVideo segments, and target Video).
// Non-visual segments set is_visual = false and remain at identity [start..stop).
struct H3CubePermSegment {
    int32_t start = 0;            // Inclusive token offset in packed sequence [0..seq_len)
    int32_t stop = 0;             // Exclusive token offset in packed sequence (0..seq_len]
    int32_t t_tok = 0;            // Patched temporal tokens (T / pt) for CondVideo / Video
    int32_t h_tok = 0;            // Patched height tokens (H / ph) for CondVideo / Video
    int32_t w_tok = 0;            // Patched width tokens (W / pw) for CondVideo / Video
    bool is_visual = false;       // true for CondVideo and target Video; false for Text/RefAudio/Audio
    bool is_target_video = false; // true for target Video segment
};

// W4-MODULES: Build phase-aligned 4x4x4 (=64) 3D spatiotemporal cube permutation table on host.
// Produces an exact bijection perm_idx[0..T*H*W-1] (gather: perm_pos -> linear_pos) such that
// interior 4x4x4 cubes align to 64-token Spark Attention block boundaries given seg_offset.
// Boundary shells (T%4, H%4, W%4) are partitioned along the 3 orthogonal boundary slabs/faces
// into compact local bricks (never flattened into screen-spanning strips) and fill the leading
// phase prefix (64 - seg_offset % 64) % 64 and trailing tail.
// Works for Cond/Uncond with independent seg_offset and RV2V multi-frame CondVideo segments.
void build_phase_aligned_4x4x4_cube_permutation(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    int32_t base_linear_index,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr);

// Convenience overload with base_linear_index = 0 (local [0..T*H*W-1] permutation).
inline void build_phase_aligned_4x4x4_cube_permutation(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr)
{
    build_phase_aligned_4x4x4_cube_permutation(
        t_tok, h_tok, w_tok, seg_offset, /*base_linear_index=*/0, out_perm_idx, out_inv_perm_idx);
}

// Backwards-compatible alias for build_phase_aligned_4x4x4_cube_permutation.
void build_cube4x4x4_perm_table_host(
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t seg_offset,
    int32_t base_linear_index,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr);

// W4-MODULES: Build full-sequence permutation table over [0..seq_len-1].
// Keeps non-visual segments (Text, RefAudio, Audio) at identity [start..stop), and applies
// phase-aligned 4x4x4 cube permutation to every CondVideo (with T*H*W >= 64) and target Video
// segment (supporting RV2V multi-frame CondVideo). Returns exact bijection out_perm_idx[S]
// (gather: perm_pos -> linear_pos) and optional out_inv_perm_idx[S] (scatter: linear_pos -> perm_pos).
void build_full_sequence_cube_permutation(
    int32_t seq_len,
    const std::vector<H3CubePermSegment>& segments,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr);

// v0.6.0 Wave 3: Full-sequence Cube-Sparse 2.0 permutation + [NQ * 2] (prev_qb, next_qb) temporal halo table
// and causal t_lat=0 anchor query block range [out_anchor_qb_start, out_anchor_qb_end).
void build_full_sequence_cube_permutation_v2(
    int32_t seq_len,
    const std::vector<H3CubePermSegment>& segments,
    const H3CubePermV2Config& cfg,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx = nullptr,
    std::vector<int32_t>* out_temporal_halo_prev_next = nullptr,
    int32_t* out_anchor_qb_start = nullptr,
    int32_t* out_anchor_qb_end = nullptr);

// W4-MODULES: 128-bit vectorized forward token permutation (out_perm[p] = in_linear[perm_idx[p] - index_bias]).
// Out-of-place (in_linear_bf16 != out_perm_bf16). Supports optional indirect linear d_ctrl_embed
// residual addition: if d_ctrl_embed_linear_bf16 != nullptr and lin < ctrl_tokens, adds
// ctrl_scale * d_ctrl_embed_linear_bf16[lin]. Supports sub-range permutation (num_tokens <= src_tokens).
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
    int32_t index_bias = 0);

// 7-arg convenience overload (no fused ControlNet residual).
inline void launch_permute_tokens_bf16(
    const __hip_bfloat16* in_linear_bf16,
    __hip_bfloat16* out_perm_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t src_tokens,
    int32_t hidden,
    hipStream_t stream,
    int32_t index_bias = 0)
{
    launch_permute_tokens_bf16(
        in_linear_bf16, out_perm_bf16, perm_idx, num_tokens, src_tokens, hidden,
        nullptr, 0, 0.0f, stream, index_bias);
}

// W4-MODULES: 128-bit vectorized inverse token permutation (out_linear[perm_idx[p] - index_bias] = in_perm[p]).
// Out-of-place (in_perm_bf16 != out_linear_bf16). Supports optional linear d_ctrl_embed
// residual addition at dst = perm_idx[p] - index_bias.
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
    int32_t index_bias = 0);

// 7-arg convenience overload (no fused ControlNet residual).
inline void launch_unpermute_tokens_bf16(
    const __hip_bfloat16* in_perm_bf16,
    __hip_bfloat16* out_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t dst_tokens,
    int32_t hidden,
    hipStream_t stream,
    int32_t index_bias = 0)
{
    launch_unpermute_tokens_bf16(
        in_perm_bf16, out_linear_bf16, perm_idx, num_tokens, dst_tokens, hidden,
        nullptr, 0, 0.0f, stream, index_bias);
}

// W4-MODULES: 128-bit vectorized in-place indirect linear ControlNet residual addition on permuted tokens:
// x_perm_bf16[p] += ctrl_scale * d_ctrl_embed_linear_bf16[perm_idx[p] - index_bias]
// (skips if lin < 0 or lin >= ctrl_tokens). Works with per-branch Cond/Uncond perm_idx.
void launch_add_ctrl_embed_permuted_bf16(
    __hip_bfloat16* x_perm_bf16,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t ctrl_tokens,
    int32_t hidden,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias = 0);

// Backwards-compatible alias for launch_add_ctrl_embed_permuted_bf16.
void launch_add_indexed_residual_bf16(
    __hip_bfloat16* x_perm_bf16,
    const __hip_bfloat16* d_ctrl_embed_linear_bf16,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t ctrl_tokens,
    int32_t hidden,
    float ctrl_scale,
    hipStream_t stream,
    int32_t index_bias = 0);

// W4-MODULES: 128-bit vectorized forward permutation for F32 per-token rows (e.g. RoPE cos/sin [S, 48]).
// out_perm_f32[p, :] = in_linear_f32[perm_idx[p] - index_bias, :]. Out-of-place.
void launch_permute_rows_f32(
    const float* in_linear_f32,
    float* out_perm_f32,
    const int32_t* perm_idx,
    int32_t num_tokens,
    int32_t src_tokens,
    int32_t row_dim,
    hipStream_t stream,
    int32_t index_bias = 0);

// W4-MODULES: 128-bit vectorized BF16 token-segment copy:
// dst_bf16[(dst_row_offset + r) * hidden ..] = src_bf16[(src_row_offset + r) * hidden ..]
void launch_copy_segment_bf16(
    const __hip_bfloat16* src_bf16,
    __hip_bfloat16* dst_bf16,
    int32_t src_row_offset,
    int32_t dst_row_offset,
    int32_t num_rows,
    int32_t hidden,
    hipStream_t stream);

// W4-MODULES: Single-launch two-segment static BF16 restore for decoupled
// [Text | RefAudio | Audio | CondVideo | Video] layout:
// Span 1: dst[0 .. span1_rows) = src[0 .. span1_rows)
// Span 2: dst[span2_dst_offset .. span2_dst_offset + span2_rows) = src[span2_src_offset .. span2_src_offset + span2_rows)
void launch_restore_static_segments_bf16(
    const __hip_bfloat16* src_static_bf16,
    __hip_bfloat16* dst_work_bf16,
    int32_t span1_rows,
    int32_t span2_src_offset,
    int32_t span2_dst_offset,
    int32_t span2_rows,
    int32_t hidden,
    hipStream_t stream);

// v0.6.0 Wave 0: GPU-side PDD multi-head blend kernel over resident device [w_hi, w_lo, bias] bank.
void launch_blend_pdd_video_head_f32_and_bf16split(
    const float* w_bank_f32,
    const float* b_bank_f32,
    const float* block_weights_dev,
    float* out_w_f32,
    float* out_b_f32,
    __hip_bfloat16* out_w_hi_bf16,
    __hip_bfloat16* out_w_lo_bf16,
    int32_t pdd_steps,
    int32_t out_dim,
    int32_t in_dim,
    hipStream_t stream);

class H3NonBlockModules {
public:
    // Chunk size for F32 patch projection / FinalLayer modulation to bound proj_f32 VRAM (~336 MiB max)
    static constexpr int32_t kMaxProjChunkTokens = 16384;

    H3NonBlockModules() = default;

    // Dynamically probe all 35 non-block weights from safetensors and copy into weight_arena.
    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        StaticArena& weight_arena,
        hipStream_t stream,
        std::string* err = nullptr,
        PinnedStagingBuffer* h2d_stage = nullptr,
        PipelinedWeightStreamer* streamer = nullptr);

    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_m,
        int32_t max_l_txt,
        int32_t max_video_tokens,
        int32_t max_audio_tokens,
        H3ModulesWorkspace& out_ws,
        std::string* err = nullptr,
        bool alloc_legacy_proj_scratch = true) const;

    const H3NonBlockDims& dims() const { return dims_; }
    int32_t loaded_tensor_count() const { return loaded_tensors_; }
    const std::vector<H3RefinerLayerWeights>& refiner_layers() const { return refiner_layers_; }

    // 1. TimeEmbedder: t_f32 [M] -> out_t_emb_bf16 [M, 2688] (and optional out_t_emb_f32 [M, 2688])
    bool forward_time_embedder(
        const kernels::BlasLtContext& blas,
        const float* t_dev_f32,
        int32_t M,
        __hip_bfloat16* out_t_emb_bf16,
        float* out_t_emb_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 2. TokenRefiner: text_in_bf16 [L_txt, 5120] -> out_text_bf16 [L_txt, 5376]
    bool forward_token_refiner(
        const kernels::BlasLtContext& blas,
        const __hip_bfloat16* text_in_bf16,
        int32_t L_txt,
        __hip_bfloat16* out_text_bf16,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 3a. Video PatchEmbed: video_ncthw_f32 [1, 24, T, H, W] -> out_tokens_bf16 [T*(H_pad/2)*(W_pad/2), 5376]
    bool forward_video_patch_embed(
        const kernels::BlasLtContext& blas,
        const float* video_ncthw_f32,
        int32_t T,
        int32_t H,
        int32_t W,
        __hip_bfloat16* out_tokens_bf16,
        float* out_patches_f32_opt,
        float* out_proj_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 3b. Audio PatchEmbed: audio_f32 [1, 32, 2, Ta] -> out_tokens_bf16 [2*Ta, 5376]
    bool forward_audio_patch_embed(
        const kernels::BlasLtContext& blas,
        const float* audio_f32,
        int32_t Ta,
        __hip_bfloat16* out_tokens_bf16,
        float* out_packed_f32_opt,
        float* out_proj_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 4. 3-axis RoPE cos/sin [S, 48] directly matching launch_qk_rmsnorm_rope_split_half_inplace
    bool forward_rope_from_f64(
        const double* pos_f64_dev,
        int32_t S,
        float* out_cos_f32,
        float* out_sin_f32,
        hipStream_t stream) const;

    bool forward_rope_from_f32(
        const float* pos_f32_dev,
        int32_t S,
        float* out_cos_f32,
        float* out_sin_f32,
        hipStream_t stream) const;

    // 5. FinalLayer (FP32 island): modulates video_seg and optional audio_seg, projects to FP32 patch rows
    bool forward_final_layer(
        const kernels::BlasLtContext& blas,
        const __hip_bfloat16* x_bf16,
        const __hip_bfloat16* t_emb_bf16,
        int32_t M,
        ModSegment video_seg,
        float* out_video_rows_f32, // [video_seg.stop - video_seg.start, 96]
        const ModSegment* audio_seg_opt,
        float* out_audio_rows_f32_opt, // [audio_seg.stop - audio_seg.start, 32]
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr,
        const float* t_emb_f32_opt = nullptr) const;

    // 5a. Precompute FinalLayer AdaLN modulation table [M * final_modalities, 2 * hidden] BF16
    bool precompute_final_adaln_table(
        const kernels::BlasLtContext& blas,
        const __hip_bfloat16* t_emb_bf16,
        int32_t M,
        __hip_bfloat16* out_final_adaln_bf16,
        __hip_bfloat16* scratch_tsilu_bf16,
        hipStream_t stream,
        std::string* err = nullptr,
        const float* t_emb_f32_opt = nullptr) const;

    // 3a-fused. Wave32 0-spill fused Video PatchEmbed (zero proj_f32 / patch_buf_f32 scratch)
    bool forward_video_patch_embed_fused_bf16(
        const float* video_ncthw_f32,
        int32_t T,
        int32_t H,
        int32_t W,
        __hip_bfloat16* out_tokens_bf16,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // v0.5.0 2-Term Ozaki Video PatchEmbed with direct fused d_perm_idx scatter.
    bool forward_video_patch_embed_fused_permuted_bf16(
        const float* video_ncthw_f32,
        int32_t T,
        int32_t H,
        int32_t W,
        __hip_bfloat16* out_tokens_bf16,
        const int32_t* d_perm_idx_opt,
        int32_t perm_index_bias,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 3b-fused. Wave32 0-spill fused Audio PatchEmbed (zero proj_f32 / patch_buf_f32 scratch)
    bool forward_audio_patch_embed_fused_bf16(
        const float* audio_f32,
        int32_t Ta,
        __hip_bfloat16* out_tokens_bf16,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 5b-fused. Wave32 0-spill fused FinalLayer v2 (offline pre-split [w_hi, w_lo], BM=64) modulate + linear + unpatchify.
    // Optional GPU mod_row pointers enable zero-recapture full-step HIP Graph capture.
    // Optional audio_stream_opt enables concurrent Video/Audio FinalLayer execution (synchronized via events).
    bool forward_final_layer_fused_unpatchify(
        const __hip_bfloat16* x_bf16,
        const __hip_bfloat16* precomp_final_adaln_bf16,
        ModSegment video_seg,
        int32_t vid_t,
        int32_t vid_h,
        int32_t vid_w,
        int32_t vid_h_pad,
        int32_t vid_w_pad,
        float* out_video_vpred_f32,
        const ModSegment* audio_seg_opt,
        int32_t aud_t,
        float* out_audio_vpred_f32_opt,
        hipStream_t stream,
        std::string* err = nullptr,
        const int32_t* d_vid_mod_row_opt = nullptr,
        const int32_t* d_aud_mod_row_opt = nullptr,
        hipStream_t audio_stream_opt = nullptr) const;

    // v0.6.0 Wave 0 GPU-side PDD 6-head blend kernel over resident device [w_hi, w_lo, bias] bank.
    bool update_pdd_video_head_gpu(
        const float* block_weights_host,
        int32_t num_weights,
        hipStream_t stream,
        std::string* err = nullptr);

    // v0.5.1 PDD 6-head video_out bank dynamic per-step blend (fixed device pointers -> HIP Graph safe).
    // block_weights must have length == dims_.pdd_steps (block_weights[0] == 1.0f; delta weights 1..pdd_steps-1).
    bool update_pdd_video_head(
        const float* block_weights,
        int32_t num_weights,
        hipStream_t stream,
        PinnedStagingBuffer* h2d_stage = nullptr,
        std::string* err = nullptr);

    // v0.5.0 TokenRefiner 2-layer BF16 clean backup (~432 MiB) for <10 ms zero-mmap multi-LoRA switch
    bool snapshot_refiner_clean_backup(hipStream_t stream, std::string* err = nullptr);
    bool restore_refiner_clean_backup(hipStream_t stream, std::string* err = nullptr);
    bool has_refiner_clean_backup() const noexcept { return !refiner_clean_backup_host_.empty(); }
    void release_refiner_clean_backup() noexcept {
        refiner_clean_backup_host_.clear();
        refiner_clean_backup_host_.shrink_to_fit();
    }

private:
    H3NonBlockDims dims_{};
    int32_t loaded_tensors_ = 0;

    // TimeEmbedder (F32) or Curve-form adaln_t_table (F32 [adaln_curve_rows, time_embed_dim])
    const float* te_in_w_ = nullptr;
    const float* te_in_b_ = nullptr;
    const float* te_out_w_ = nullptr;
    const float* te_out_b_ = nullptr;
    const float* adaln_t_table_ = nullptr;

    // ConditionProj & TokenRefiner (BF16)
    const __hip_bfloat16* cond_proj_w_ = nullptr;
    const __hip_bfloat16* cond_proj_b_ = nullptr;
    std::vector<H3RefinerLayerWeights> refiner_layers_;
    const __hip_bfloat16* refiner_final_norm_w_ = nullptr;
    std::vector<uint16_t> refiner_clean_backup_host_;

    // Patch projections (F32 + v0.5.0 offline pre-split BF16 [w_hi, w_lo] for 2-Term Ozaki)
    const float* video_patch_w_ = nullptr;
    const float* video_patch_b_ = nullptr;
    const __hip_bfloat16* video_patch_w_hi_ = nullptr;
    const __hip_bfloat16* video_patch_w_lo_ = nullptr;
    const float* audio_patch_w_ = nullptr;
    const float* audio_patch_b_ = nullptr;

    // RoPE (F32)
    const float* rope_inv_freq_ = nullptr;

    // FinalLayer (BF16 norm/adaln + F32 heads + v0.5.0 offline pre-split BF16 [w_hi, w_lo])
    const __hip_bfloat16* final_norm_w_ = nullptr;
    const __hip_bfloat16* final_adaln_w_ = nullptr;
    const __hip_bfloat16* final_adaln_b_ = nullptr;
    const void* final_adaln_w_raw_ = nullptr;
    DType final_adaln_w_dtype_ = DType::BF16;
    const void* final_adaln_b_raw_ = nullptr;
    DType final_adaln_b_dtype_ = DType::BF16;
    const float* final_video_w_ = nullptr;
    const float* final_video_b_ = nullptr;
    const __hip_bfloat16* final_video_w_hi_ = nullptr;
    const __hip_bfloat16* final_video_w_lo_ = nullptr;
    // Mutable active 1-head device slot & resident GPU PDD multi-head bank (pdd_steps > 1)
    float* final_video_w_mut_ = nullptr;
    float* final_video_b_mut_ = nullptr;
    __hip_bfloat16* final_video_w_hi_mut_ = nullptr;
    __hip_bfloat16* final_video_w_lo_mut_ = nullptr;
    const float* pdd_video_w_bank_dev_ = nullptr;
    const float* pdd_video_b_bank_dev_ = nullptr;
    const __hip_bfloat16* pdd_video_w_hi_bank_dev_ = nullptr;
    const __hip_bfloat16* pdd_video_w_lo_bank_dev_ = nullptr;
    float* pdd_block_weights_dev_ = nullptr;
    std::vector<float> pdd_video_w_bank_host_;
    std::vector<float> pdd_video_b_bank_host_;
    const float* final_audio_w_ = nullptr;
    const float* final_audio_b_ = nullptr;
    const __hip_bfloat16* final_audio_w_hi_ = nullptr;
    const __hip_bfloat16* final_audio_w_lo_ = nullptr;
};

} // namespace r9700::models::h3

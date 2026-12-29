#pragma once

#include "h3/latent_relay_spec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::models::h3 {

// In-memory representation of a single video+audio latent segment for multi-segment stitching.
struct LatentSegmentTensor {
    std::vector<float> video_f32;
    std::array<int32_t, 4> vid_shape{0, 0, 0, 0}; // [C_v, T_lat, H_lat, W_lat]
    std::vector<float> audio_f32;
    std::array<int32_t, 3> aud_shape{0, 0, 0};    // [C_a, audio_stereo_ch, T_aud]
    int32_t overlap_k_lat = 0;                     // Overlap with predecessor segment (0 for seg 0)
    int32_t overlap_aud_lat = 0;                   // Audio overlap (0 => derive from overlap_k_lat)
    uint32_t fps = 24;
    uint32_t aud_hz = 40;
};

// ============================================================================
// 1. Streaming pread/pwrite .latent v2 Container I/O (zero whole-file mmap)
// ============================================================================

// Write a Route B .latent v2 container (128B XUANLAT2 header + UTF-8 JSON metadata
// + 64B-aligned video & audio payloads + CRC32C covering metadata+video+audio).
// Uses POSIX open/pwrite/close in bounded chunks.
bool write_latent_container_v2(
    const std::string& path,
    const float* video_f32,
    const std::array<int32_t, 4>& vid_shape,
    const float* audio_f32,
    const std::array<int32_t, 3>& aud_shape,
    const H3LatentV2Metadata& meta,
    LatentPayloadDType vid_dtype = LatentPayloadDType::BF16,
    LatentPayloadDType aud_dtype = LatentPayloadDType::F32,
    std::string* err = nullptr);

// Streaming SHA-256 over a file using POSIX pread (returns 64-char lowercase hex, or empty on error).
std::string compute_file_sha256_streaming(
    const std::string& path,
    std::string* err = nullptr);

// Probe a .latent v2 (XUANLAT2) or legacy v0.5.0 .latent.safetensors file using streaming pread.
bool probe_latent_segment(
    const std::string& path,
    H3LatentSegmentInfo& out_info,
    std::string* err = nullptr);

// Read full video+audio latent tensors from v2 (verifying CRC32C) or legacy safetensors using pread.
bool read_latent_segment_streaming(
    const std::string& path,
    std::vector<float>& out_video_f32,
    std::vector<float>& out_audio_f32,
    H3LatentSegmentInfo& out_info,
    std::string* err = nullptr);

// Read only the requested temporal slice (:tail / :head / :at=idx) via streaming pread.
// For v2 files, verifies CRC32C over metadata+video+audio using a bounded scratch buffer.
bool read_latent_slice_streaming(
    const std::string& path,
    const ExtendSliceSpec& slice_spec,
    std::vector<float>& out_vid_prefix_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_aud_prefix_f32,
    std::array<int32_t, 3>& out_aud_shape,
    H3LatentSegmentInfo& out_info,
    std::string* err = nullptr);

// ============================================================================
// 2. --extend Syntax Parsing & Compatibility Guard
// ============================================================================

// Parse <seg.latent[:K_lat][:at=idx][:tail|:head]> safely (right-to-left, colon-safe paths).
// Non-phase-locked K_lat (< 4 or (K_lat - 1) % 3 != 0) is auto-aligned upward with warning_msg.
bool parse_extend_slice_spec(
    std::string_view raw_spec,
    ExtendSliceSpec& out_spec,
    std::string* err = nullptr);

// Validate predecessor segment compatibility against target generation parameters.
// Returns false with explicit error message on mismatch (CLI exits with kLatentCompatMismatchExitCode = 2).
bool validate_extend_compatibility(
    const H3LatentSegmentInfo& prev_info,
    int32_t target_vid_c,
    int32_t target_vid_h,
    int32_t target_vid_w,
    int32_t target_aud_c,
    uint32_t target_fps,
    std::string* err = nullptr);

// ============================================================================
// 3. Three-in-One Anti-Burn Stabilizer & Audio-Video Phase-Locked Stitcher
// ============================================================================

// Deterministic standard normal N(0, 1) noise generator (platform-independent SplitMix64 + Box-Muller).
void generate_deterministic_prefix_noise(
    int64_t seed,
    int64_t offset,
    size_t numel,
    float* out_eps);

void generate_deterministic_prefix_noise(
    int64_t seed,
    int64_t offset,
    size_t numel,
    std::vector<float>& out_eps);

// PrefixStream soft noise anchor step:
//   sigma_pre = clamp(cfg.sigma_prefix, 0.035f, 0.050f)
//   tau_t     = min(max(t_sigma, 0.0f), sigma_pre)
//   z_pre     = (1 - tau_t) * z_anchor + tau_t * eps_fixed
// Applied to the prefix frames [0, k_lat) of z_latent_f32 [channels, total_t, spatial_elems].
bool apply_prefix_soft_anchor_step(
    float* z_latent_f32,
    const float* z_anchor_f32,
    const float* eps_fixed_f32,
    int32_t channels,
    int32_t total_t,
    int32_t k_lat,
    int32_t spatial_elems,
    float t_sigma,
    const AntiBurnConfig& cfg = AntiBurnConfig{},
    std::string* err = nullptr);

// Cosine-squared cross-fade weights: w(i) = sin^2(pi * (i + 0.5) / (2 * k_len)), i in [0, k_len).
std::vector<float> compute_cosine_sq_blend_weights(int32_t k_len);

// Multi-segment video [C_v, T, H, W] + audio [C_a, stereo_ch, T_a] phase-locked cosine-squared stitcher.
bool stitch_latent_segments_f32(
    const std::vector<LatentSegmentTensor>& segments,
    std::vector<float>& out_video_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_audio_f32,
    std::array<int32_t, 3>& out_aud_shape,
    int32_t& out_total_px_frames,
    std::string* err = nullptr,
    bool enable_cosine_sq_crossfade = true);

// Segment-local temporal RoPE time indices: always [0, 1, ..., t_seg - 1] (no cross-segment drift).
std::vector<int32_t> build_segment_local_rope_time_indices(int32_t t_seg);

// Utility: compute audio-minus-video duration drift in milliseconds.
// Returns 0.0 for exact integer phase-locked video/audio spans.
double compute_av_phase_drift_ms(
    int32_t total_vid_t,
    int32_t total_aud_t,
    uint32_t fps = 24,
    uint32_t aud_hz = 40) noexcept;

} // namespace r9700::models::h3

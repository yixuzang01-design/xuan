#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::models::h3 {

// ==========================================================================
// Route B Lossless .latent Container v2 & Audio-Video Phase-Lock Contract
// ==========================================================================

inline constexpr char kLatentContainerV2Magic[8] = {'X', 'U', 'A', 'N', 'L', 'A', 'T', '2'};
inline constexpr uint32_t kLatentContainerV2Version = 2;
inline constexpr size_t kLatentContainerAlignBytes = 64;
inline constexpr int kLatentCompatMismatchExitCode = 2;

// Audio-video integer phase-lock quantum at 24 fps / 40 Hz audio latent clock:
//   MiniMax-H3 causal video stride (period 5): frame_per_token = {1, 4, 4, 4, 4} (17 px per 5 latents)
//   Valid H3 video lengths: F_px = 17*k + 5  <->  vt = 5*k + 2
//   Overlap K_lat must satisfy (K_lat - 2) % 5 == 0 (K_lat in {2, 7, 12, 17, ...}, default 7 = 22 px)
//   so t_start = vt0 - K_lat stays divisible by 5 (zero modulo-5 phase drift).
//   Exact integer audio-video quantum: delta_vt = 15 => 51 px = 2.125 s => 85 audio latent steps.
#define H3_RELAY_PHASE_QUANTUM_VID_LAT 5
#define H3_RELAY_PHASE_QUANTUM_PX_FRAMES 17
#define H3_RELAY_AV_EXACT_QUANTUM_VID_LAT 15
#define H3_RELAY_AV_EXACT_QUANTUM_PX_FRAMES 51
#define H3_RELAY_AV_EXACT_QUANTUM_AUD_LAT 85
#define H3_RELAY_MIN_PREFIX_K_LAT 2
#define H3_RELAY_DEFAULT_PREFIX_K_LAT 7

#define H3_RELAY_PIXEL_FRAMES_H3(T_LAT) \
    ((T_LAT) <= 0 ? 0 : (17 * ((T_LAT) / 5) + (((T_LAT) % 5) == 0 ? 0 : (1 + 4 * (((T_LAT) % 5) - 1)))))
#define H3_RELAY_PIXEL_FRAMES_4X(T_LAT) H3_RELAY_PIXEL_FRAMES_H3(T_LAT)
#define H3_RELAY_IS_PHASE_LOCKED_K(K_LAT) ((K_LAT) >= 2 && (((K_LAT) - 2) % H3_RELAY_PHASE_QUANTUM_VID_LAT == 0))

enum class LatentPayloadDType : uint32_t {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
};

enum class LatentRopeMode : uint32_t {
    SEGMENT_LOCAL = 0,
    GLOBAL_CONTINUOUS = 1,
};

enum class ExtendAnchorMode : uint8_t {
    Tail = 0,
    Head = 1,
    AtIndex = 2,
};

// Fixed 128-byte (64B-aligned) binary header for H3LatentContainerV2.
// File layout:
//   [0 .. 127]                                 H3LatentV2Header (little-endian)
//   [128 .. 128 + meta_json_bytes)             UTF-8 JSON metadata
//   [video_data_offset .. +video_data_bytes)   64B-aligned video tensor [C_v, T_lat, H_lat, W_lat]
//   [audio_data_offset .. +audio_data_bytes)   64B-aligned audio tensor [C_a, audio_channels, T_aud]
struct alignas(64) H3LatentV2Header {
    char magic[8] = {'X', 'U', 'A', 'N', 'L', 'A', 'T', '2'};
    uint32_t version = kLatentContainerV2Version;
    uint32_t flags = 0;
    uint32_t fps = 24;
    uint32_t aud_hz = 40;

    // Video latent shape [C_v, T_lat, H_lat, W_lat]
    int32_t vid_c = 24;
    int32_t vid_t = 0;
    int32_t vid_h = 0;
    int32_t vid_w = 0;

    // Audio latent shape [C_a, audio_stereo_ch, T_aud] (C_a=32, audio_stereo_ch=2)
    int32_t aud_c = 32;
    int32_t aud_stereo_ch = 2;
    int32_t aud_t = 0;
    int32_t pixel_frames = 0;

    uint32_t vid_dtype = static_cast<uint32_t>(LatentPayloadDType::BF16);
    uint32_t aud_dtype = static_cast<uint32_t>(LatentPayloadDType::F32);
    uint32_t rope_mode = static_cast<uint32_t>(LatentRopeMode::SEGMENT_LOCAL);
    uint32_t segment_index = 0;

    float sigma_floor = 0.0f;
    uint32_t crc32c = 0;

    uint64_t meta_json_offset = 128;
    uint64_t meta_json_bytes = 0;
    uint64_t video_data_offset = 0;
    uint64_t video_data_bytes = 0;
    uint64_t audio_data_offset = 0;
    uint64_t audio_data_bytes = 0;
};
static_assert(sizeof(H3LatentV2Header) == 128, "H3LatentV2Header must be exactly 128 bytes");

struct H3LatentV2Metadata {
    uint32_t version = kLatentContainerV2Version;
    uint32_t fps = 24;
    uint32_t aud_hz = 40;
    int32_t pixel_frames = 0;
    int32_t overlap_k_lat = 0;         // Overlap K_lat with predecessor segment (0 for segment 0)
    int32_t overlap_aud_lat = 0;       // Overlap audio latent steps with predecessor
    uint32_t segment_index = 0;
    float sigma_floor = 0.0f;
    LatentRopeMode rope_mode = LatentRopeMode::SEGMENT_LOCAL;
    std::string parent_sha256;
    std::string prompt_hash;
    int64_t seed = 0;
    std::string stage = "base";
};

struct H3LatentSegmentInfo {
    std::string path;
    bool is_legacy_safetensors = false;
    H3LatentV2Header header{};
    H3LatentV2Metadata meta{};
};

// Parsed representation of --extend <seg.latent[:K_lat][:at=idx][:tail|:head]>
struct ExtendSliceSpec {
    std::string path;
    int32_t requested_k_lat = H3_RELAY_DEFAULT_PREFIX_K_LAT;
    int32_t aligned_k_lat = H3_RELAY_DEFAULT_PREFIX_K_LAT;
    int32_t at_index = -1; // >= 0 when anchor_mode == AtIndex
    ExtendAnchorMode anchor_mode = ExtendAnchorMode::Tail;
    bool was_auto_aligned = false;
    std::string warning_msg;
};

// Three-in-one anti-burn / drift suppression controls for Route B multi-segment continuation.
struct AntiBurnConfig {
    // PrefixStream soft noise anchor: sigma_pre in [0.035, 0.050]
    float sigma_prefix = 0.042f;
    static constexpr float kMinSigmaPrefix = 0.035f;
    static constexpr float kMaxSigmaPrefix = 0.050f;

    // Cosine-squared cross-fade over overlapping K_lat video / K_aud audio steps
    bool enable_cosine_sq_crossfade = true;

    // Reset temporal RoPE to [0, T_seg) per segment to prevent position-ID drift
    bool reset_segment_local_rope = true;

    // Deterministic seed offset for fixed prefix anchor noise epsilon_fixed
    int64_t prefix_noise_seed_offset = 10007LL;
};

// Pure inline helpers for H3 causal {1,4,4,4,4} temporal grid & audio-video phase-locking.
inline constexpr int32_t relay_pixel_frames_h3(int32_t t_lat) noexcept {
    return H3_RELAY_PIXEL_FRAMES_H3(t_lat);
}

inline constexpr int32_t relay_pixel_frames_4x(int32_t t_lat) noexcept {
    return relay_pixel_frames_h3(t_lat);
}

inline constexpr bool relay_is_phase_locked_k_lat(int32_t k_lat) noexcept {
    return H3_RELAY_IS_PHASE_LOCKED_K(k_lat);
}

// Round K_lat upward to the nearest phase-locked value >= 2 satisfying (K_lat - 2) % 5 == 0 (2, 7, 12, 17, ...).
inline constexpr int32_t relay_snap_phase_locked_k_lat(int32_t k_lat) noexcept {
    if (k_lat <= H3_RELAY_MIN_PREFIX_K_LAT) {
        return H3_RELAY_MIN_PREFIX_K_LAT;
    }
    const int32_t rem = (k_lat - 2) % H3_RELAY_PHASE_QUANTUM_VID_LAT;
    return (rem == 0) ? k_lat : (k_lat + (H3_RELAY_PHASE_QUANTUM_VID_LAT - rem));
}

// Exact 40 Hz audio latent steps corresponding to H3 video latent span at fps=24:
//   T_aud = round(aud_hz * pixel_frames(t_lat) / fps)  (exact integer for delta_vt=15 -> 51px -> 85 aud).
inline constexpr int32_t relay_audio_latents_for_video_span(
    int32_t t_lat,
    uint32_t fps = 24,
    uint32_t aud_hz = 40) noexcept
{
    if (t_lat <= 0 || fps == 0) {
        return 0;
    }
    const int64_t px = static_cast<int64_t>(relay_pixel_frames_h3(t_lat));
    const int64_t num = static_cast<int64_t>(aud_hz) * px;
    return static_cast<int32_t>((num + static_cast<int64_t>(fps) / 2) / static_cast<int64_t>(fps));
}

} // namespace r9700::models::h3

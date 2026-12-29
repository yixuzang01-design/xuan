#pragma once

#include "h3/latent_relay_spec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::app {

// Hard upper bound on video latent frames per temporal decode chunk to keep
// VideoVAE + StreamingMp4Muxer VRAM strictly < 15.0 GiB on 32 GiB R9700.
inline constexpr int32_t kMultiDecodeMaxTemporalChunkLatents = 17;

struct MultiDecodeRequest {
    std::vector<std::string> segment_paths;
    std::string output_mp4_path;
    std::string models_dir;
    std::string video_vae_path;
    std::string audio_vae_path;
    uint32_t fps_override = 0;  // 0 => inherit fps from segment headers (default 24)
    int32_t temporal_chunk_latents = kMultiDecodeMaxTemporalChunkLatents;
    std::string video_vae_mode = "int8";
    bool verify_crc32c = true;
    // Maximum allowed audio-video duration drift in ms (0.5 ms nominal; < 0 disables check).
    double max_av_drift_ms = 0.5;
};

struct MultiDecodeResult {
    int exit_code = 0;  // 0=OK, kLatentCompatMismatchExitCode(2)=compat/CRC mismatch, 1=IO/decode error
    int32_t total_vid_latents = 0;
    int32_t total_aud_latents = 0;
    int32_t total_pixel_frames = 0;
    double av_drift_ms = 0.0;
    uint64_t peak_vram_mib = 0;
    uint64_t vmm_post_free_mib = 0;
    double elapsed_ms = 0.0;
    std::string error;

    int32_t segments_merged = 0;
    int32_t chunks_decoded = 0;
};

struct MultiDecodeVideoChunk {
    const float* video_cthw_f32 = nullptr;  // Contiguous [channels, chunk_t, height, width]
    int32_t channels = 0;
    int32_t chunk_t = 0;                    // Strictly <= kMultiDecodeMaxTemporalChunkLatents (17)
    int32_t height = 0;
    int32_t width = 0;
    int32_t global_t_start = 0;             // Start index in stitched latent timeline
    int32_t emit_pixel_start = 0;           // 0-based start pixel frame to emit
    int32_t emit_pixel_count = 0;           // Number of new pixel frames emitted by this chunk
    bool is_first_chunk = false;
    bool is_last_chunk = false;
};

struct MultiDecodeAudioInput {
    const float* audio_cst_f32 = nullptr;   // Contiguous [channels, stereo_ch, total_aud_t]
    int32_t channels = 0;
    int32_t stereo_ch = 0;
    int32_t total_aud_t = 0;
    uint32_t aud_hz = 40;
    int32_t target_pixel_frames = 0;
    uint32_t fps = 24;
};

struct MultiDecodeAudioPcm {
    std::vector<float> planar_stereo_f32;
    int32_t stereo_channels = 2;
    int32_t samples_per_channel = 0;
    int32_t sample_rate = 32000;
};

using AudioDecodeFn = std::function<bool(
    const MultiDecodeAudioInput& audio_in,
    MultiDecodeAudioPcm& out_pcm,
    std::string* err)>;
using VideoChunkDecodeFn = std::function<bool(
    const MultiDecodeVideoChunk& chunk,
    std::string* err)>;
using MuxMp4Fn = std::function<bool(std::string* err)>;

// Decoupled GPU/Audio/Mux callbacks so h3_multi_decode works both with live R9700
// VideoVAE Causal Temporal Tiling + AudioVAE + StreamingMp4Muxer and pure-CPU unit tests.
struct MultiDecodeHooks {
    // Optional AudioVAE decode hook (invoked once before begin_session if stitched audio exists).
    AudioDecodeFn decode_audio_vae;

    // Optional VideoVAE + StreamingMp4Muxer session open hook.
    std::function<bool(
        const MultiDecodeRequest& req,
        int32_t vid_c,
        int32_t vid_h,
        int32_t vid_w,
        int32_t total_vid_t,
        int32_t total_pixel_frames,
        uint32_t fps,
        int32_t max_chunk_latents,
        const MultiDecodeAudioPcm* audio_pcm,
        std::string* err)> begin_session;

    // Required chunk decode callback (always called with chunk.chunk_t <= 17).
    VideoChunkDecodeFn decode_video_chunk;

    // Optional session finalize hook (e.g., StreamingMp4Muxer::finish + VMM release).
    MuxMp4Fn finish_session;

    // Optional abort cleanup hook called on any mid-stream error.
    std::function<void()> abort_session;

    // Optional telemetry hooks for peak VRAM and post-free leak reporting.
    std::function<uint64_t()> query_peak_vram_mib;
    std::function<uint64_t()> query_vmm_post_free_mib;
};

// Self-contained CRC32C (Castagnoli, reflected 0x82F63B78) streaming helpers.
uint32_t multi_decode_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept;
uint32_t multi_decode_crc32c_finalize(uint32_t crc) noexcept;
uint32_t multi_decode_crc32c(const void* data, size_t len) noexcept;

// Cosine-squared crossfade weights: w(i) = sin^2(pi * (i + 0.5) / (2 * k_len)) in (0, 1).
std::vector<float> multi_decode_cosine_sq_weights(int32_t k_len);

// Streaming pread probe supporting both XUANLAT2 v2 and legacy v0.5.0 .latent.safetensors.
bool probe_latent_segment_pread(
    const std::string& path,
    r9700::models::h3::H3LatentSegmentInfo& out_info,
    bool verify_crc32c,
    int* out_exit_code = nullptr,
    std::string* err = nullptr);

// Validates cross-segment resolution/channel/FPS/overlap compatibility and stitches
// all segments in-place via streaming pread with cosine-squared overlap blending.
bool stitch_latent_segments_pread(
    const std::vector<std::string>& segment_paths,
    bool verify_crc32c,
    std::vector<float>& out_video_cthw_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_audio_cst_f32,
    std::array<int32_t, 3>& out_aud_shape,
    uint32_t& out_fps,
    uint32_t& out_aud_hz,
    int* out_exit_code = nullptr,
    std::string* err = nullptr);

// Full multi-segment streaming decode orchestrator:
//  1) Streaming pread probe + CRC32C + compatibility validation (exit_code=2 on mismatch)
//  2) In-place cosine-squared overlap stitching (video + audio)
//  3) Audio-video drift accounting + optional AudioVAE decode
//  4) Causal temporal chunked video decode (strictly <= 17 latent frames per chunk)
int execute_multi_segment_decode(
    const MultiDecodeRequest& req,
    const MultiDecodeHooks& hooks,
    MultiDecodeResult* out_result = nullptr);

// Object-oriented facade over the Route B multi-segment streaming decoder.
class H3MultiSegmentDecoder {
public:
    H3MultiSegmentDecoder() = default;
    explicit H3MultiSegmentDecoder(MultiDecodeHooks hooks) : hooks_(std::move(hooks)) {}

    void set_hooks(MultiDecodeHooks hooks) { hooks_ = std::move(hooks); }
    const MultiDecodeHooks& hooks() const noexcept { return hooks_; }

    static bool probe_segment(
        const std::string& path,
        r9700::models::h3::H3LatentSegmentInfo& out_info,
        bool verify_crc32c = true,
        int* out_exit_code = nullptr,
        std::string* err = nullptr)
    {
        return probe_latent_segment_pread(path, out_info, verify_crc32c, out_exit_code, err);
    }

    static bool stitch_segments(
        const std::vector<std::string>& segment_paths,
        bool verify_crc32c,
        std::vector<float>& out_video_cthw_f32,
        std::array<int32_t, 4>& out_vid_shape,
        std::vector<float>& out_audio_cst_f32,
        std::array<int32_t, 3>& out_aud_shape,
        uint32_t& out_fps,
        uint32_t& out_aud_hz,
        int* out_exit_code = nullptr,
        std::string* err = nullptr)
    {
        return stitch_latent_segments_pread(
            segment_paths, verify_crc32c, out_video_cthw_f32, out_vid_shape,
            out_audio_cst_f32, out_aud_shape, out_fps, out_aud_hz, out_exit_code, err);
    }

    int decode(
        const MultiDecodeRequest& req,
        MultiDecodeResult* out_result = nullptr) const
    {
        return execute_multi_segment_decode(req, hooks_, out_result);
    }

    static int decode(
        const MultiDecodeRequest& req,
        const MultiDecodeHooks& hooks,
        MultiDecodeResult* out_result = nullptr)
    {
        return execute_multi_segment_decode(req, hooks, out_result);
    }

private:
    MultiDecodeHooks hooks_{};
};

} // namespace r9700::app

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>

namespace r9700::video_vae {

void convert_rgb_f32_to_u8(const float* src_f32, uint8_t* dst_u8, size_t numel);

bool write_rgb24_png_ffmpeg(
    const uint8_t* rgb24,
    int32_t width,
    int32_t height,
    const std::string& out_png_path,
    std::string* err = nullptr);

// v0.6.0 Wave 0: 12-thread parallel zlib lossless RGB24 PNG writer (520ms -> ~45ms at 2K, 100% standard PNG).
bool write_rgb24_png_zlib_mt(
    const uint8_t* rgb24,
    int32_t width,
    int32_t height,
    const std::string& out_png_path,
    std::string* err = nullptr,
    int32_t num_threads = 12,
    int32_t compression_level = 3);

bool write_stage_d_keyframe_pngs(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    const std::vector<int32_t>& indices_1based,
    const std::string& out_dir,
    std::string* err = nullptr);

bool mux_rgb24_and_planar_f32_audio_mp4(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t fps,
    const float* planar_stereo_f32,
    int32_t stereo_channels,
    int32_t audio_samples_per_ch,
    int32_t audio_sample_rate,
    const std::string& out_mp4_path,
    std::string* err = nullptr);

using StreamingChunkHostCallback = std::function<
    void(const uint8_t* rgb24_chunk, int32_t frame_start_0based, int32_t chunk_frames, int32_t height, int32_t width)>;

enum class MuxPixelFormat : uint8_t {
    Yuv420pBt709 = 0, // v0.5.0 default: GPU BT.709 TV-range left-chroma yuv420p direct to libx264
    Rgb24        = 1, // Legacy / --mux-rgb24 bit-exact RGB24 pipe
};

// Double-buffered async GPU-u8 -> pinned-host -> ffmpeg (pipe2+fork+execv) MP4 muxer.
// Keeps exact BT.709 VUI tags + libx264 -preset medium -crf 16 -threads 12 + optional AAC audio.
class StreamingMp4Muxer {
public:
    StreamingMp4Muxer();   // defined out-of-line for pimpl
    ~StreamingMp4Muxer();

    StreamingMp4Muxer(const StreamingMp4Muxer&) = delete;
    StreamingMp4Muxer& operator=(const StreamingMp4Muxer&) = delete;

    bool open(
        int32_t total_frames,
        int32_t height,
        int32_t width,
        int32_t fps,
        const float* planar_stereo_f32,
        int32_t stereo_channels,
        int32_t audio_samples_per_ch,
        int32_t audio_sample_rate,
        const std::string& out_mp4_path,
        int32_t max_chunk_frames = 20,
        hipStream_t d2h_stream = nullptr,
        StreamingChunkHostCallback on_host_chunk = nullptr,
        std::string* err = nullptr,
        MuxPixelFormat pix_fmt = MuxPixelFormat::Yuv420pBt709,
        std::vector<int32_t> qa_sample_frames = {});

    MuxPixelFormat pixel_format() const;

    // Active double-buffer slot index (0 or 1) that the next submit_gpu_chunk_u8 will use.
    int current_slot() const;

    // Enqueues a non-blocking GPU stream wait on compute_stream so the device buffer for
    // current_slot() is not overwritten before its prior D2H transfer has completed.
    bool wait_slot_d2h_on_stream(hipStream_t compute_stream, std::string* err = nullptr);

    // Schedules async D2H of [chunk_frames, H, W, 3] u8 RGB into the active pinned slot and
    // hands it to the background ffmpeg pipe writer thread.
    bool submit_gpu_chunk_u8(
        const uint8_t* d_chunk_u8,
        int32_t chunk_frames,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Waits on the host until all in-flight GPU->host D2H transfers have completed
    // (safe to release GPU device buffers / VmmPool immediately afterward while
    // the background thread finishes piping pinned host bytes to ffmpeg).
    bool wait_all_d2h(std::string* err = nullptr);

    // Flushes all queued chunks, closes stdin pipe, waits for ffmpeg + faststart, cleans temp PCM.
    bool finish(std::string* err = nullptr);

    // Aborts background writer + ffmpeg child and releases all HIP/host resources.
    void abort() noexcept;

    bool is_open() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace r9700::video_vae

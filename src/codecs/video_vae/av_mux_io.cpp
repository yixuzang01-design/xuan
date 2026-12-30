#include "codecs/video_vae/av_mux_io.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <poll.h>
#include <pthread.h>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace r9700::video_vae {
namespace {

constexpr const char* kFfmpegBin = "/usr/bin/ffmpeg";

inline uint8_t f32_unit_to_u8(float v) {
    if (!(v >= 0.0f)) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

bool ensure_parent_dir(const std::string& file_path, std::string* err) {
    if (file_path.empty() || file_path.find('\0') != std::string::npos) {
        if (err) *err = "invalid empty or NUL-containing output path";
        return false;
    }
    std::error_code ec;
    std::filesystem::path p(file_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            if (err) *err = "create_directories failed for " + p.parent_path().string() + ": " + ec.message();
            return false;
        }
    }
    return true;
}

// Thread-local SIGPIPE blocker so broken-pipe writes return EPIPE instead of
// terminating multi-threaded daemon processes (e.g. h3_server).
class ThreadSigpipeGuard {
public:
    ThreadSigpipeGuard() {
        sigemptyset(&pipe_set_);
        sigaddset(&pipe_set_, SIGPIPE);
        sigemptyset(&old_set_);
        if (pthread_sigmask(SIG_BLOCK, &pipe_set_, &old_set_) == 0) {
            active_ = true;
            was_blocked_ = (sigismember(&old_set_, SIGPIPE) == 1);
        }
    }

    ~ThreadSigpipeGuard() {
        if (!active_ || was_blocked_) return;
        timespec zero_ts{0, 0};
        while (sigtimedwait(&pipe_set_, nullptr, &zero_ts) < 0 && errno == EINTR) {
        }
        (void)pthread_sigmask(SIG_SETMASK, &old_set_, nullptr);
    }

    ThreadSigpipeGuard(const ThreadSigpipeGuard&) = delete;
    ThreadSigpipeGuard& operator=(const ThreadSigpipeGuard&) = delete;

private:
    sigset_t pipe_set_{};
    sigset_t old_set_{};
    bool active_ = false;
    bool was_blocked_ = false;
};

void set_nonblocking(int fd) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

// Safe fork + execv subprocess runner streaming raw bytes into stdin and capturing stderr.
// Zero shell invocation, zero fixed command buffer truncation, clean EPIPE handling.
bool run_ffmpeg_with_stdin(
    const std::vector<std::string>& args,
    const uint8_t* stdin_bytes,
    size_t stdin_len,
    std::string* err,
    const std::string& context_desc)
{
    if (args.empty()) {
        if (err) *err = "empty argv in run_ffmpeg_with_stdin";
        return false;
    }
    for (const auto& a : args) {
        if (a.find('\0') != std::string::npos) {
            if (err) *err = "NUL byte in ffmpeg argument for " + context_desc;
            return false;
        }
    }

    int in_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (pipe2(in_pipe, O_CLOEXEC) != 0) {
        if (err) *err = std::string("pipe2(stdin) failed: ") + std::strerror(errno);
        return false;
    }
    if (pipe2(err_pipe, O_CLOEXEC) != 0) {
        close(in_pipe[0]);
        close(in_pipe[1]);
        if (err) *err = std::string("pipe2(stderr) failed: ") + std::strerror(errno);
        return false;
    }

    const pid_t pid = fork();
    if (pid < 0) {
        const int saved_err = errno;
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        if (err) *err = std::string("fork() failed: ") + std::strerror(saved_err);
        return false;
    }

    if (pid == 0) {
        // Reset SIGPIPE to default in child before execv.
        sigset_t empty_mask;
        sigemptyset(&empty_mask);
        (void)pthread_sigmask(SIG_SETMASK, &empty_mask, nullptr);
        (void)std::signal(SIGPIPE, SIG_DFL);

        if (dup2(in_pipe[0], STDIN_FILENO) < 0) _exit(126);
        if (const int dn = open("/dev/null", O_WRONLY | O_CLOEXEC); dn >= 0) {
            (void)dup2(dn, STDOUT_FILENO);
            close(dn);
        }
        if (dup2(err_pipe[1], STDERR_FILENO) < 0) _exit(126);

        close(in_pipe[0]);
        close(in_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);

        std::vector<std::string> mut_args = args;
        std::vector<char*> argv;
        argv.reserve(mut_args.size() + 1);
        for (auto& s : mut_args) argv.push_back(s.data());
        argv.push_back(nullptr);

        execv(kFfmpegBin, argv.data());
        _exit(127);
    }

    close(in_pipe[0]);
    close(err_pipe[1]);
    set_nonblocking(in_pipe[1]);
    set_nonblocking(err_pipe[0]);

    ThreadSigpipeGuard sigpipe_guard;

    size_t written = 0;
    bool in_open = true;
    bool err_open = true;
    bool write_ok = true;
    int write_errno = 0;
    std::string stderr_msg;
    std::array<char, 8192> ebuf{};

    if (stdin_len == 0) {
        close(in_pipe[1]);
        in_open = false;
    }

    while (in_open || err_open) {
        std::array<pollfd, 2> pfds{{{
            in_open ? in_pipe[1] : -1,
            POLLOUT,
            0
        }, {
            err_open ? err_pipe[0] : -1,
            POLLIN,
            0
        }}};

        if (poll(pfds.data(), pfds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            write_ok = false;
            write_errno = errno;
            break;
        }

        if (err_open && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                const ssize_t nr = ::read(err_pipe[0], ebuf.data(), ebuf.size());
                if (nr > 0) {
                    if (stderr_msg.size() < 8192) {
                        const size_t keep = std::min<size_t>(static_cast<size_t>(nr), 8192 - stderr_msg.size());
                        stderr_msg.append(ebuf.data(), keep);
                    }
                } else if (nr == 0) {
                    close(err_pipe[0]);
                    err_open = false;
                    break;
                } else {
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close(err_pipe[0]);
                    err_open = false;
                    break;
                }
            }
        }

        if (in_open && (pfds[0].revents & (POLLOUT | POLLERR | POLLHUP))) {
            while (written < stdin_len) {
                const size_t chunk = std::min<size_t>(stdin_len - written, 1ULL << 20);
                const ssize_t nw = ::write(in_pipe[1], stdin_bytes + written, chunk);
                if (nw > 0) {
                    written += static_cast<size_t>(nw);
                } else if (nw < 0 && errno == EINTR) {
                    continue;
                } else if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;
                } else {
                    // EPIPE or other write failure: close pipe cleanly without crashing and reap child.
                    write_ok = false;
                    write_errno = (nw < 0) ? errno : EIO;
                    close(in_pipe[1]);
                    in_open = false;
                    break;
                }
            }
            if (in_open && written >= stdin_len) {
                close(in_pipe[1]);
                in_open = false;
            }
        }
    }

    if (in_open) close(in_pipe[1]);
    if (err_open) close(err_pipe[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            if (err) *err = std::string("waitpid() failed for ") + context_desc + ": " + std::strerror(errno);
            return false;
        }
    }

    while (!stderr_msg.empty() && (stderr_msg.back() == '\n' || stderr_msg.back() == '\r')) {
        stderr_msg.pop_back();
    }

    const int rc = WIFEXITED(status) ? WEXITSTATUS(status)
                 : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
    if (!write_ok || rc != 0) {
        if (err) {
            std::string msg = context_desc + " failed (rc=" + std::to_string(rc);
            if (!write_ok && write_errno != 0) {
                msg += std::string(", write_err=") + std::strerror(write_errno);
            }
            msg += ")";
            if (!stderr_msg.empty()) {
                msg += ": " + stderr_msg;
            }
            *err = std::move(msg);
        }
        return false;
    }
    return true;
}

} // namespace

void convert_rgb_f32_to_u8(const float* src_f32, uint8_t* dst_u8, size_t numel) {
    for (size_t i = 0; i < numel; ++i) {
        dst_u8[i] = f32_unit_to_u8(src_f32[i]);
    }
}

bool write_rgb24_png_ffmpeg(
    const uint8_t* rgb24,
    int32_t width,
    int32_t height,
    const std::string& out_png_path,
    std::string* err)
{
    if (!rgb24 || width <= 0 || height <= 0) {
        if (err) *err = "invalid arguments to write_rgb24_png_ffmpeg";
        return false;
    }
    if (!ensure_parent_dir(out_png_path, err)) return false;

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string out_file_arg = "file:" + out_png_path;
    const std::vector<std::string> args = {
        kFfmpegBin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", size_arg,
        "-i", "pipe:0",
        "-frames:v", "1",
        "-c:v", "png",
        "-compression_level", "6",
        "-f", "image2",
        out_file_arg
    };

    const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    return run_ffmpeg_with_stdin(
        args, rgb24, frame_bytes, err, "ffmpeg PNG encode for " + out_png_path);
}

bool write_stage_d_keyframe_pngs(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    const std::vector<int32_t>& indices_1based,
    const std::string& out_dir,
    std::string* err)
{
    if (!frames_rgb24 || num_frames <= 0 || height <= 0 || width <= 0) {
        if (err) *err = "invalid frame buffer for write_stage_d_keyframe_pngs";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        if (err) *err = "create_directories failed for " + out_dir + ": " + ec.message();
        return false;
    }

    const size_t frame_stride = static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL;
    for (int32_t idx1 : indices_1based) {
        if (idx1 < 1 || idx1 > num_frames) {
            if (err) *err = "keyframe 1-based index out of range: " + std::to_string(idx1);
            return false;
        }
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "f_%03d.png", idx1);
        const std::string png_path = (std::filesystem::path(out_dir) / name_buf).string();
        const uint8_t* frame_ptr = frames_rgb24 + static_cast<size_t>(idx1 - 1) * frame_stride;
        if (!write_rgb24_png_ffmpeg(frame_ptr, width, height, png_path, err)) {
            return false;
        }
    }
    return true;
}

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
    std::string* err)
{
    if (!frames_rgb24 || num_frames <= 0 || height <= 0 || width <= 0 || fps <= 0) {
        if (err) *err = "invalid video parameters for mux_rgb24_and_planar_f32_audio_mp4";
        return false;
    }
    if (!planar_stereo_f32 || stereo_channels != 2 || audio_samples_per_ch <= 0 || audio_sample_rate <= 0) {
        if (err) *err = "invalid audio parameters for mux_rgb24_and_planar_f32_audio_mp4";
        return false;
    }
    if (!ensure_parent_dir(out_mp4_path, err)) return false;

    const int32_t target_samples = std::max<int32_t>(
        1,
        static_cast<int32_t>(
            std::llround(static_cast<double>(num_frames) * static_cast<double>(audio_sample_rate) /
                         static_cast<double>(fps))));
    const int32_t copy_samples = std::min(audio_samples_per_ch, target_samples);

    // Zero-pad short audio up to target_samples and trim excess so audio duration matches video.
    std::vector<float> interleaved(static_cast<size_t>(target_samples) * 2ULL, 0.0f);
    const float* ch0 = planar_stereo_f32;
    const float* ch1 = planar_stereo_f32 + audio_samples_per_ch;
    for (int32_t s = 0; s < copy_samples; ++s) {
        interleaved[static_cast<size_t>(s) * 2ULL + 0ULL] = std::clamp(ch0[s], -1.0f, 1.0f);
        interleaved[static_cast<size_t>(s) * 2ULL + 1ULL] = std::clamp(ch1[s], -1.0f, 1.0f);
    }

    const std::string tmp_pcm_path =
        out_mp4_path + ".tmp_audio_" + std::to_string(::getpid()) + "_32k_s2.f32le";
    {
        const int pcm_fd = ::open(tmp_pcm_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (pcm_fd < 0) {
            if (err) *err = "failed to open temp PCM file: " + tmp_pcm_path;
            return false;
        }
        const auto* pcm_bytes = reinterpret_cast<const uint8_t*>(interleaved.data());
        const size_t total_pcm_bytes = interleaved.size() * sizeof(float);
        size_t off = 0;
        bool pcm_ok = true;
        while (off < total_pcm_bytes) {
            const ssize_t nw = ::write(pcm_fd, pcm_bytes + off, total_pcm_bytes - off);
            if (nw > 0) {
                off += static_cast<size_t>(nw);
            } else if (nw < 0 && errno == EINTR) {
                continue;
            } else {
                pcm_ok = false;
                break;
            }
        }
        ::close(pcm_fd);
        if (!pcm_ok) {
            std::error_code ec;
            std::filesystem::remove(tmp_pcm_path, ec);
            if (err) *err = "short write on temp PCM file: " + tmp_pcm_path;
            return false;
        }
    }

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string fps_arg = std::to_string(fps);
    const std::string ar_arg = std::to_string(audio_sample_rate);
    const std::string frames_arg = std::to_string(num_frames);
    const std::string in_pcm_arg = "file:" + tmp_pcm_path;
    const std::string out_file_arg = "file:" + out_mp4_path;

    const std::vector<std::string> args = {
        kFfmpegBin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", size_arg,
        "-r", fps_arg,
        "-i", "pipe:0",
        "-f", "f32le",
        "-ar", ar_arg,
        "-ac", "2",
        "-i", in_pcm_arg,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-chroma_sample_location", "left",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:chromaloc=0",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", ar_arg,
        "-ac", "2",
        "-frames:v", frames_arg,
        "-f", "mp4",
        "-movflags", "+faststart",
        out_file_arg
    };

    const size_t total_video_bytes =
        static_cast<size_t>(num_frames) * static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    const bool mux_ok = run_ffmpeg_with_stdin(
        args, frames_rgb24, total_video_bytes, err, "ffmpeg MP4 mux for " + out_mp4_path);

    {
        std::error_code ec;
        std::filesystem::remove(tmp_pcm_path, ec);
    }
    return mux_ok;
}

namespace {

// Exact BT.709 TV-range yuv420p (chroma_sample_location=left) -> RGB24 inverse for host QA callbacks.
void convert_yuv420p_bt709_chunk_to_rgb24(
    const uint8_t* yuv_chunk,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<uint8_t>& out_rgb24)
{
    const size_t y_bytes = static_cast<size_t>(height) * static_cast<size_t>(width);
    const int32_t cw = width >> 1;
    const int32_t ch = height >> 1;
    const size_t c_bytes = static_cast<size_t>(ch) * static_cast<size_t>(cw);
    const size_t yuv_frame_bytes = y_bytes + 2ULL * c_bytes;
    const size_t rgb_frame_bytes = y_bytes * 3ULL;
    out_rgb24.resize(static_cast<size_t>(num_frames) * rgb_frame_bytes);

    constexpr float kInv219 = 1.0f / 219.0f;
    constexpr float kInv224 = 1.0f / 224.0f;
    constexpr float kCrToR  = 1.5748f;
    constexpr float kCbToG  = 0.1873242729f;
    constexpr float kCrToG  = 0.4681242729f;
    constexpr float kCbToB  = 1.8556f;

    for (int32_t f = 0; f < num_frames; ++f) {
        const uint8_t* y_plane = yuv_chunk + static_cast<size_t>(f) * yuv_frame_bytes;
        const uint8_t* u_plane = y_plane + y_bytes;
        const uint8_t* v_plane = u_plane + c_bytes;
        uint8_t* rgb_frame = out_rgb24.data() + static_cast<size_t>(f) * rgb_frame_bytes;
        for (int32_t y = 0; y < height; ++y) {
            const int32_t cy = std::min(y >> 1, ch - 1);
            const uint8_t* y_row = y_plane + static_cast<size_t>(y) * width;
            const uint8_t* u_row = u_plane + static_cast<size_t>(cy) * cw;
            const uint8_t* v_row = v_plane + static_cast<size_t>(cy) * cw;
            uint8_t* dst = rgb_frame + static_cast<size_t>(y) * width * 3ULL;
            for (int32_t x = 0; x < width; ++x) {
                const int32_t cx = x >> 1;
                float u_val, v_val;
                if ((x & 1) == 0 || cx + 1 >= cw) {
                    const int32_t cx_c = std::min(cx, cw - 1);
                    u_val = static_cast<float>(u_row[cx_c]);
                    v_val = static_cast<float>(v_row[cx_c]);
                } else {
                    u_val = 0.5f * (static_cast<float>(u_row[cx]) + static_cast<float>(u_row[cx + 1]));
                    v_val = 0.5f * (static_cast<float>(v_row[cx]) + static_cast<float>(v_row[cx + 1]));
                }
                const float yp = (static_cast<float>(y_row[x]) - 16.0f) * kInv219;
                const float pb = (u_val - 128.0f) * kInv224;
                const float pr = (v_val - 128.0f) * kInv224;
                const float r = yp + kCrToR * pr;
                const float g = yp - kCbToG * pb - kCrToG * pr;
                const float b = yp + kCbToB * pb;
                dst[static_cast<size_t>(x) * 3ULL + 0ULL] = f32_unit_to_u8(r);
                dst[static_cast<size_t>(x) * 3ULL + 1ULL] = f32_unit_to_u8(g);
                dst[static_cast<size_t>(x) * 3ULL + 2ULL] = f32_unit_to_u8(b);
            }
        }
    }
}

// Reusable 2-slot pinned host buffer pool (capped <= 256 MiB total, freed cleanly via atexit).
struct PinnedMuxSlotPool {
    static constexpr size_t kMaxSlotBytes = 128ULL << 20; // 2 * 128 MiB = 256 MiB cap
    std::mutex mu;
    uint8_t* ptr[2] = {nullptr, nullptr};
    size_t cap[2] = {0, 0};
    bool in_use = false;
    bool atexit_registered = false;

    static PinnedMuxSlotPool& instance() {
        static PinnedMuxSlotPool pool;
        return pool;
    }

    static void cleanup_at_exit() {
        auto& p = instance();
        std::lock_guard<std::mutex> lk(p.mu);
        for (int i = 0; i < 2; ++i) {
            if (p.ptr[i]) {
                (void)hipHostFree(p.ptr[i]);
                p.ptr[i] = nullptr;
                p.cap[i] = 0;
            }
        }
        p.in_use = false;
    }

    bool acquire(size_t need_bytes, uint8_t* out_ptr[2], bool out_pooled[2]) {
        out_ptr[0] = out_ptr[1] = nullptr;
        out_pooled[0] = out_pooled[1] = false;
        if (need_bytes <= kMaxSlotBytes) {
            std::lock_guard<std::mutex> lk(mu);
            if (!atexit_registered) {
                std::atexit(cleanup_at_exit);
                atexit_registered = true;
            }
            if (!in_use) {
                for (int i = 0; i < 2; ++i) {
                    if (ptr[i] && cap[i] < need_bytes) {
                        (void)hipHostFree(ptr[i]);
                        ptr[i] = nullptr;
                        cap[i] = 0;
                    }
                    if (!ptr[i]) {
                        if (hipHostMalloc(reinterpret_cast<void**>(&ptr[i]), need_bytes, hipHostMallocDefault) != hipSuccess || !ptr[i]) {
                            ptr[i] = nullptr;
                            cap[i] = 0;
                            return false;
                        }
                        cap[i] = need_bytes;
                    }
                }
                in_use = true;
                out_ptr[0] = ptr[0]; out_pooled[0] = true;
                out_ptr[1] = ptr[1]; out_pooled[1] = true;
                return true;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (hipHostMalloc(reinterpret_cast<void**>(&out_ptr[i]), need_bytes, hipHostMallocDefault) != hipSuccess || !out_ptr[i]) {
                for (int j = 0; j < i; ++j) {
                    if (out_ptr[j]) { (void)hipHostFree(out_ptr[j]); out_ptr[j] = nullptr; }
                }
                out_ptr[i] = nullptr;
                return false;
            }
            out_pooled[i] = false;
        }
        return true;
    }

    void release(uint8_t* ptrs[2], bool pooled[2]) noexcept {
        bool any_pooled = (pooled[0] || pooled[1]);
        if (any_pooled) {
            std::lock_guard<std::mutex> lk(mu);
            in_use = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (!pooled[i] && ptrs[i]) {
                (void)hipHostFree(ptrs[i]);
            }
            ptrs[i] = nullptr;
            pooled[i] = false;
        }
    }
};

} // namespace

struct StreamingMp4Muxer::Impl {
    enum class SlotState { Free = 0, Queued = 1 };

    bool open_ = false;
    bool has_audio_ = false;
    MuxPixelFormat pix_fmt_ = MuxPixelFormat::Yuv420pBt709;
    int32_t total_frames_ = 0;
    int32_t submitted_frames_ = 0;
    int32_t height_ = 0;
    int32_t width_ = 0;
    size_t frame_bytes_ = 0;
    size_t slot_cap_bytes_ = 0;
    int next_slot_ = 0;

    std::string out_mp4_path_;
    std::string tmp_pcm_path_;
    StreamingChunkHostCallback on_host_chunk_;
    std::vector<uint8_t> qa_rgb24_scratch_;

    hipStream_t d2h_stream_ = nullptr;
    hipStream_t owned_d2h_stream_ = nullptr;
    uint8_t* pinned_[2] = {nullptr, nullptr};
    bool pinned_pooled_[2] = {false, false};
    hipEvent_t compute_ready_ev_[2] = {nullptr, nullptr};
    hipEvent_t d2h_done_ev_[2] = {nullptr, nullptr};
    bool d2h_recorded_[2] = {false, false};

    pid_t child_pid_ = -1;
    int in_fd_ = -1;
    int err_fd_ = -1;

    std::mutex mu_;
    std::condition_variable cv_;
    SlotState slot_state_[2] = {SlotState::Free, SlotState::Free};
    int32_t slot_frame_start_[2] = {0, 0};
    int32_t slot_frames_[2] = {0, 0};
    size_t slot_nbytes_[2] = {0, 0};
    std::deque<int> work_queue_;
    bool eof_requested_ = false;
    bool abort_requested_ = false;
    bool worker_failed_ = false;
    std::string worker_err_;
    std::string stderr_msg_;
    std::thread worker_;

    void drain_stderr_nonblocking(int& err_fd, bool& err_open) {
        if (!err_open || err_fd < 0) return;
        std::array<char, 8192> ebuf{};
        for (;;) {
            const ssize_t nr = ::read(err_fd, ebuf.data(), ebuf.size());
            if (nr > 0) {
                if (stderr_msg_.size() < 65536) {
                    stderr_msg_.append(ebuf.data(), static_cast<size_t>(nr));
                }
            } else if (nr == 0) {
                ::close(err_fd);
                err_fd = -1;
                err_open = false;
                break;
            } else if (errno == EINTR) {
                continue;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            } else {
                ::close(err_fd);
                err_fd = -1;
                err_open = false;
                break;
            }
        }
    }

    void worker_loop() {
        ThreadSigpipeGuard sigpipe_guard;
        int in_fd = in_fd_;
        int err_fd = err_fd_;
        in_fd_ = -1;
        err_fd_ = -1;
        bool in_open = (in_fd >= 0);
        bool err_open = (err_fd >= 0);

        auto set_failure = [&](const std::string& msg) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!worker_failed_) {
                worker_failed_ = true;
                worker_err_ = msg;
            }
            cv_.notify_all();
        };

        for (;;) {
            int slot = -1;
            int32_t f_start = 0;
            int32_t f_cnt = 0;
            size_t nbytes = 0;
            bool do_eof = false;
            bool do_abort = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return !work_queue_.empty() || eof_requested_ || abort_requested_;
                });
                if (abort_requested_) {
                    do_abort = true;
                } else if (!work_queue_.empty()) {
                    slot = work_queue_.front();
                    work_queue_.pop_front();
                    f_start = slot_frame_start_[slot];
                    f_cnt = slot_frames_[slot];
                    nbytes = slot_nbytes_[slot];
                } else if (eof_requested_) {
                    do_eof = true;
                }
            }

            if (do_abort) {
                break;
            }
            if (do_eof) {
                if (in_open) {
                    ::close(in_fd);
                    in_fd = -1;
                    in_open = false;
                }
                while (err_open) {
                    pollfd pfd{};
                    pfd.fd = err_fd;
                    pfd.events = POLLIN;
                    const int pr = ::poll(&pfd, 1, 50);
                    if (pr < 0 && errno == EINTR) continue;
                    if (pr > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR))) {
                        drain_stderr_nonblocking(err_fd, err_open);
                    }
                    bool ab = false;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        ab = abort_requested_;
                    }
                    if (ab) break;
                }
                break;
            }

            // Wait for async D2H into pinned_[slot] before reading host bytes.
            const hipError_t st = hipEventSynchronize(d2h_done_ev_[slot]);
            if (st != hipSuccess) {
                const char* hs = hipGetErrorString(st);
                set_failure(std::string("StreamingMp4Muxer D2H event sync failed: ") + (hs ? hs : "hipError"));
                std::lock_guard<std::mutex> lk(mu_);
                slot_state_[slot] = SlotState::Free;
                cv_.notify_all();
                break;
            }

            if (on_host_chunk_) {
                if (pix_fmt_ == MuxPixelFormat::Yuv420pBt709) {
                    convert_yuv420p_bt709_chunk_to_rgb24(pinned_[slot], f_cnt, height_, width_, qa_rgb24_scratch_);
                    on_host_chunk_(qa_rgb24_scratch_.data(), f_start, f_cnt, height_, width_);
                } else {
                    on_host_chunk_(pinned_[slot], f_start, f_cnt, height_, width_);
                }
            }

            size_t written = 0;
            bool chunk_ok = in_open;
            int write_errno = in_open ? 0 : EPIPE;
            const uint8_t* src = pinned_[slot];
            while (chunk_ok && written < nbytes) {
                std::array<pollfd, 2> pfds{{{
                    in_open ? in_fd : -1,
                    static_cast<short>(in_open ? POLLOUT : 0),
                    0
                }, {
                    err_open ? err_fd : -1,
                    static_cast<short>(err_open ? POLLIN : 0),
                    0
                }}};
                const int pr = ::poll(pfds.data(), pfds.size(), 50);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    chunk_ok = false;
                    write_errno = errno;
                    break;
                }
                if (err_open && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
                    drain_stderr_nonblocking(err_fd, err_open);
                }
                if (in_open && (pfds[0].revents & (POLLOUT | POLLERR | POLLHUP))) {
                    for (;;) {
                        const size_t rem = nbytes - written;
                        if (rem == 0) break;
                        const size_t step = std::min<size_t>(rem, 1ULL << 20);
                        const ssize_t nw = ::write(in_fd, src + written, step);
                        if (nw > 0) {
                            written += static_cast<size_t>(nw);
                        } else if (nw < 0 && errno == EINTR) {
                            continue;
                        } else if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                            break;
                        } else {
                            chunk_ok = false;
                            write_errno = (nw < 0) ? errno : EIO;
                            ::close(in_fd);
                            in_fd = -1;
                            in_open = false;
                            break;
                        }
                    }
                }
                bool ab = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ab = abort_requested_;
                }
                if (ab) {
                    chunk_ok = false;
                    break;
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                slot_state_[slot] = SlotState::Free;
                cv_.notify_all();
            }

            if (!chunk_ok) {
                set_failure(std::string("StreamingMp4Muxer pipe write failed: ") + std::strerror(write_errno));
                // Drain remaining stderr if child wrote an error message.
                if (in_open) {
                    ::close(in_fd);
                    in_fd = -1;
                    in_open = false;
                }
                while (err_open) {
                    pollfd pfd{err_fd, POLLIN, 0};
                    const int pr = ::poll(&pfd, 1, 50);
                    if (pr <= 0) break;
                    drain_stderr_nonblocking(err_fd, err_open);
                }
                break;
            }
        }

        if (in_open) ::close(in_fd);
        if (err_open) ::close(err_fd);
    }

    void release_hip_and_files() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (d2h_done_ev_[i]) { (void)hipEventDestroy(d2h_done_ev_[i]); d2h_done_ev_[i] = nullptr; }
            if (compute_ready_ev_[i]) { (void)hipEventDestroy(compute_ready_ev_[i]); compute_ready_ev_[i] = nullptr; }
            d2h_recorded_[i] = false;
            slot_state_[i] = SlotState::Free;
        }
        PinnedMuxSlotPool::instance().release(pinned_, pinned_pooled_);
        if (owned_d2h_stream_) {
            (void)hipStreamDestroy(owned_d2h_stream_);
            owned_d2h_stream_ = nullptr;
        }
        d2h_stream_ = nullptr;
        if (!tmp_pcm_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_pcm_path_, ec);
            tmp_pcm_path_.clear();
        }
        open_ = false;
    }
};

StreamingMp4Muxer::StreamingMp4Muxer() : impl_(std::make_unique<Impl>()) {}

StreamingMp4Muxer::~StreamingMp4Muxer() { abort(); }

bool StreamingMp4Muxer::is_open() const { return impl_ && impl_->open_; }

int StreamingMp4Muxer::current_slot() const { return impl_ ? impl_->next_slot_ : 0; }

MuxPixelFormat StreamingMp4Muxer::pixel_format() const {
    return impl_ ? impl_->pix_fmt_ : MuxPixelFormat::Yuv420pBt709;
}

bool StreamingMp4Muxer::open(
    int32_t total_frames,
    int32_t height,
    int32_t width,
    int32_t fps,
    const float* planar_stereo_f32,
    int32_t stereo_channels,
    int32_t audio_samples_per_ch,
    int32_t audio_sample_rate,
    const std::string& out_mp4_path,
    int32_t max_chunk_frames,
    hipStream_t d2h_stream,
    StreamingChunkHostCallback on_host_chunk,
    std::string* err,
    MuxPixelFormat pix_fmt)
{
    abort();
    if (total_frames <= 0 || height <= 0 || width <= 0 || fps <= 0 || max_chunk_frames <= 0) {
        if (err) *err = "invalid video parameters for StreamingMp4Muxer::open";
        return false;
    }
    const bool has_audio = (planar_stereo_f32 != nullptr && stereo_channels > 0 && audio_samples_per_ch > 0);
    if (has_audio && (stereo_channels != 2 || audio_sample_rate <= 0)) {
        if (err) *err = "invalid stereo audio parameters for StreamingMp4Muxer::open";
        return false;
    }
    if (!ensure_parent_dir(out_mp4_path, err)) return false;

    if (const char* env_rgb24 = std::getenv("XUAN_MUX_RGB24");
        env_rgb24 != nullptr && env_rgb24[0] != '\0' && std::strcmp(env_rgb24, "0") != 0) {
        pix_fmt = MuxPixelFormat::Rgb24;
    }
    if (pix_fmt == MuxPixelFormat::Yuv420pBt709 && ((height & 1) != 0 || (width & 1) != 0)) {
        pix_fmt = MuxPixelFormat::Rgb24;
    }

    auto& st = *impl_;
    st.pix_fmt_ = pix_fmt;
    st.total_frames_ = total_frames;
    st.submitted_frames_ = 0;
    st.height_ = height;
    st.width_ = width;
    st.frame_bytes_ = (pix_fmt == MuxPixelFormat::Yuv420pBt709)
        ? ((static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL) / 2ULL)
        : (static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL);
    const size_t max_chunk_bytes = static_cast<size_t>(max_chunk_frames) * st.frame_bytes_;
    const size_t min_slot_bytes = (pix_fmt == MuxPixelFormat::Yuv420pBt709) ? (64ULL << 20) : (120ULL << 20);
    st.slot_cap_bytes_ = std::max<size_t>(min_slot_bytes, max_chunk_bytes);
    st.next_slot_ = 0;
    st.has_audio_ = has_audio;
    st.out_mp4_path_ = out_mp4_path;
    st.on_host_chunk_ = std::move(on_host_chunk);
    st.work_queue_.clear();
    st.eof_requested_ = false;
    st.abort_requested_ = false;
    st.worker_failed_ = false;
    st.worker_err_.clear();
    st.stderr_msg_.clear();

    if (has_audio) {
        const int32_t target_samples = std::max<int32_t>(
            1,
            static_cast<int32_t>(
                std::llround(static_cast<double>(total_frames) * static_cast<double>(audio_sample_rate) /
                             static_cast<double>(fps))));
        const int32_t copy_samples = std::min(audio_samples_per_ch, target_samples);
        std::vector<float> interleaved(static_cast<size_t>(target_samples) * 2ULL, 0.0f);
        const float* ch0 = planar_stereo_f32;
        const float* ch1 = planar_stereo_f32 + audio_samples_per_ch;
        for (int32_t s = 0; s < copy_samples; ++s) {
            interleaved[static_cast<size_t>(s) * 2ULL + 0ULL] = std::clamp(ch0[s], -1.0f, 1.0f);
            interleaved[static_cast<size_t>(s) * 2ULL + 1ULL] = std::clamp(ch1[s], -1.0f, 1.0f);
        }
        st.tmp_pcm_path_ =
            out_mp4_path + ".tmp_audio_" + std::to_string(::getpid()) + "_stream_s2.f32le";
        const int pcm_fd = ::open(st.tmp_pcm_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (pcm_fd < 0) {
            st.tmp_pcm_path_.clear();
            if (err) *err = "failed to open temp PCM file for StreamingMp4Muxer";
            return false;
        }
        const auto* pcm_bytes = reinterpret_cast<const uint8_t*>(interleaved.data());
        const size_t total_pcm_bytes = interleaved.size() * sizeof(float);
        size_t off = 0;
        bool pcm_ok = true;
        while (off < total_pcm_bytes) {
            const ssize_t nw = ::write(pcm_fd, pcm_bytes + off, total_pcm_bytes - off);
            if (nw > 0) {
                off += static_cast<size_t>(nw);
            } else if (nw < 0 && errno == EINTR) {
                continue;
            } else {
                pcm_ok = false;
                break;
            }
        }
        ::close(pcm_fd);
        if (!pcm_ok) {
            st.release_hip_and_files();
            if (err) *err = "short write on temp PCM file for StreamingMp4Muxer";
            return false;
        }
    }

    if (d2h_stream != nullptr) {
        st.d2h_stream_ = d2h_stream;
    } else {
        if (hipStreamCreateWithFlags(&st.owned_d2h_stream_, hipStreamNonBlocking) != hipSuccess || !st.owned_d2h_stream_) {
            st.release_hip_and_files();
            if (err) *err = "StreamingMp4Muxer failed to create D2H hipStream";
            return false;
        }
        st.d2h_stream_ = st.owned_d2h_stream_;
    }

    if (!PinnedMuxSlotPool::instance().acquire(st.slot_cap_bytes_, st.pinned_, st.pinned_pooled_)) {
        st.release_hip_and_files();
        if (err) *err = "StreamingMp4Muxer failed to allocate 2x pinned ring";
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (hipEventCreateWithFlags(&st.compute_ready_ev_[i], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&st.d2h_done_ev_[i], hipEventDisableTiming) != hipSuccess) {
            st.release_hip_and_files();
            if (err) *err = "StreamingMp4Muxer failed to allocate HIP events";
            return false;
        }
        st.d2h_recorded_[i] = false;
        st.slot_state_[i] = Impl::SlotState::Free;
    }

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string fps_arg = std::to_string(fps);
    const std::string frames_arg = std::to_string(total_frames);
    const std::string out_file_arg = "file:" + out_mp4_path;

    std::vector<std::string> args = {
        kFfmpegBin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo"
    };
    if (st.pix_fmt_ == MuxPixelFormat::Yuv420pBt709) {
        args.insert(args.end(), {
            "-pix_fmt", "yuv420p",
            "-s", size_arg,
            "-r", fps_arg,
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-chroma_sample_location", "left",
            "-i", "pipe:0"
        });
    } else {
        args.insert(args.end(), {
            "-pix_fmt", "rgb24",
            "-s", size_arg,
            "-r", fps_arg,
            "-i", "pipe:0"
        });
    }
    if (has_audio) {
        const std::string ar_arg = std::to_string(audio_sample_rate);
        const std::string in_pcm_arg = "file:" + st.tmp_pcm_path_;
        args.insert(args.end(), {
            "-f", "f32le",
            "-ar", ar_arg,
            "-ac", "2",
            "-i", in_pcm_arg,
            "-map", "0:v:0",
            "-map", "1:a:0"
        });
    } else {
        args.insert(args.end(), {"-map", "0:v:0"});
    }
    if (st.pix_fmt_ == MuxPixelFormat::Yuv420pBt709) {
        args.insert(args.end(), {
            "-threads", "12",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-chroma_sample_location", "left",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:chromaloc=0"
        });
    } else {
        args.insert(args.end(), {
            "-threads", "12",
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-chroma_sample_location", "left",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:chromaloc=0"
        });
    }
    if (has_audio) {
        const std::string ar_arg = std::to_string(audio_sample_rate);
        args.insert(args.end(), {
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", ar_arg,
            "-ac", "2"
        });
    }
    args.insert(args.end(), {
        "-frames:v", frames_arg,
        "-f", "mp4",
        "-movflags", "+faststart",
        out_file_arg
    });

    for (const auto& a : args) {
        if (a.find('\0') != std::string::npos) {
            st.release_hip_and_files();
            if (err) *err = "NUL byte in StreamingMp4Muxer ffmpeg argument";
            return false;
        }
    }

    int in_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (pipe2(in_pipe, O_CLOEXEC) != 0) {
        st.release_hip_and_files();
        if (err) *err = std::string("pipe2(stdin) failed in StreamingMp4Muxer: ") + std::strerror(errno);
        return false;
    }
    if (pipe2(err_pipe, O_CLOEXEC) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        st.release_hip_and_files();
        if (err) *err = std::string("pipe2(stderr) failed in StreamingMp4Muxer: ") + std::strerror(errno);
        return false;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        const int saved_err = errno;
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        st.release_hip_and_files();
        if (err) *err = std::string("fork() failed in StreamingMp4Muxer: ") + std::strerror(saved_err);
        return false;
    }

    if (pid == 0) {
        sigset_t empty_mask;
        sigemptyset(&empty_mask);
        (void)pthread_sigmask(SIG_SETMASK, &empty_mask, nullptr);
        (void)std::signal(SIGPIPE, SIG_DFL);

        if (::dup2(in_pipe[0], STDIN_FILENO) < 0) _exit(126);
        if (const int dn = ::open("/dev/null", O_WRONLY | O_CLOEXEC); dn >= 0) {
            (void)::dup2(dn, STDOUT_FILENO);
            ::close(dn);
        }
        if (::dup2(err_pipe[1], STDERR_FILENO) < 0) _exit(126);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& s : args) argv.push_back(s.data());
        argv.push_back(nullptr);
        ::execv(kFfmpegBin, argv.data());
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(err_pipe[1]);
    set_nonblocking(in_pipe[1]);
    set_nonblocking(err_pipe[0]);

    st.child_pid_ = pid;
    st.in_fd_ = in_pipe[1];
    st.err_fd_ = err_pipe[0];
    st.open_ = true;
    st.worker_ = std::thread(&Impl::worker_loop, impl_.get());
    return true;
}

bool StreamingMp4Muxer::wait_slot_d2h_on_stream(hipStream_t compute_stream, std::string* err) {
    if (!impl_ || !impl_->open_) {
        if (err) *err = "StreamingMp4Muxer::wait_slot_d2h_on_stream called when closed";
        return false;
    }
    auto& st = *impl_;
    const int slot = st.next_slot_;
    if (st.d2h_recorded_[slot]) {
        const hipError_t hst = hipStreamWaitEvent(compute_stream, st.d2h_done_ev_[slot], 0);
        if (hst != hipSuccess) {
            const char* hs = hipGetErrorString(hst);
            if (err) *err = std::string("StreamingMp4Muxer hipStreamWaitEvent failed: ") + (hs ? hs : "hipError");
            return false;
        }
    }
    return true;
}

bool StreamingMp4Muxer::submit_gpu_chunk_u8(
    const uint8_t* d_chunk_u8,
    int32_t chunk_frames,
    hipStream_t compute_stream,
    std::string* err)
{
    if (!impl_ || !impl_->open_) {
        if (err) *err = "StreamingMp4Muxer::submit_gpu_chunk_u8 called when closed";
        return false;
    }
    if (!d_chunk_u8 || chunk_frames <= 0) {
        if (err) *err = "invalid chunk args in StreamingMp4Muxer::submit_gpu_chunk_u8";
        return false;
    }
    auto& st = *impl_;
    const size_t nbytes = static_cast<size_t>(chunk_frames) * st.frame_bytes_;
    if (nbytes > st.slot_cap_bytes_) {
        if (err) *err = "StreamingMp4Muxer chunk exceeds pinned slot capacity";
        return false;
    }

    const int slot = st.next_slot_;
    {
        std::unique_lock<std::mutex> lk(st.mu_);
        st.cv_.wait(lk, [&]() {
            return st.slot_state_[slot] == Impl::SlotState::Free || st.worker_failed_ || st.abort_requested_;
        });
        if (st.worker_failed_) {
            if (err) *err = st.worker_err_;
            return false;
        }
        if (st.abort_requested_) {
            if (err) *err = "StreamingMp4Muxer aborted";
            return false;
        }
    }

    if (hipEventRecord(st.compute_ready_ev_[slot], compute_stream) != hipSuccess ||
        hipStreamWaitEvent(st.d2h_stream_, st.compute_ready_ev_[slot], 0) != hipSuccess ||
        hipMemcpyAsync(st.pinned_[slot], d_chunk_u8, nbytes, hipMemcpyDeviceToHost, st.d2h_stream_) != hipSuccess ||
        hipEventRecord(st.d2h_done_ev_[slot], st.d2h_stream_) != hipSuccess) {
        if (err) *err = "StreamingMp4Muxer async D2H enqueue failed";
        return false;
    }
    st.d2h_recorded_[slot] = true;

    {
        std::lock_guard<std::mutex> lk(st.mu_);
        st.slot_frame_start_[slot] = st.submitted_frames_;
        st.slot_frames_[slot] = chunk_frames;
        st.slot_nbytes_[slot] = nbytes;
        st.slot_state_[slot] = Impl::SlotState::Queued;
        st.work_queue_.push_back(slot);
        st.submitted_frames_ += chunk_frames;
        st.next_slot_ = slot ^ 1;
    }
    st.cv_.notify_one();
    return true;
}

bool StreamingMp4Muxer::wait_all_d2h(std::string* err) {
    if (!impl_ || !impl_->open_) return true;
    auto& st = *impl_;
    for (int i = 0; i < 2; ++i) {
        if (st.d2h_recorded_[i] && st.d2h_done_ev_[i]) {
            const hipError_t hst = hipEventSynchronize(st.d2h_done_ev_[i]);
            if (hst != hipSuccess) {
                const char* hs = hipGetErrorString(hst);
                if (err) *err = std::string("StreamingMp4Muxer wait_all_d2h failed: ") + (hs ? hs : "hipError");
                return false;
            }
        }
    }
    return true;
}

bool StreamingMp4Muxer::finish(std::string* err) {
    if (!impl_ || !impl_->open_) {
        if (err) *err = "StreamingMp4Muxer::finish called when not open";
        return false;
    }
    auto& st = *impl_;
    {
        std::lock_guard<std::mutex> lk(st.mu_);
        st.eof_requested_ = true;
    }
    st.cv_.notify_all();
    if (st.worker_.joinable()) {
        st.worker_.join();
    }

    int status = 0;
    bool wait_ok = true;
    int wait_errno = 0;
    if (st.child_pid_ > 0) {
        while (::waitpid(st.child_pid_, &status, 0) < 0) {
            if (errno != EINTR) {
                wait_ok = false;
                wait_errno = errno;
                break;
            }
        }
        st.child_pid_ = -1;
    }

    std::string stderr_msg = st.stderr_msg_;
    while (!stderr_msg.empty() && (stderr_msg.back() == '\n' || stderr_msg.back() == '\r')) {
        stderr_msg.pop_back();
    }
    const bool worker_failed = st.worker_failed_;
    const std::string worker_err = st.worker_err_;
    const std::string out_path = st.out_mp4_path_;

    st.release_hip_and_files();

    if (!wait_ok) {
        if (err) *err = std::string("waitpid() failed for StreamingMp4Muxer: ") + std::strerror(wait_errno);
        return false;
    }
    const int rc = WIFEXITED(status) ? WEXITSTATUS(status)
                 : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
    if (worker_failed || rc != 0) {
        if (err) {
            std::string msg = "StreamingMp4Muxer ffmpeg failed for " + out_path + " (rc=" + std::to_string(rc) + ")";
            if (worker_failed && !worker_err.empty()) msg += ": " + worker_err;
            if (!stderr_msg.empty()) msg += ": " + stderr_msg;
            *err = std::move(msg);
        }
        return false;
    }
    return true;
}

void StreamingMp4Muxer::abort() noexcept {
    if (!impl_) return;
    auto& st = *impl_;
    if (st.open_ || st.worker_.joinable() || st.child_pid_ > 0) {
        {
            std::lock_guard<std::mutex> lk(st.mu_);
            st.abort_requested_ = true;
        }
        st.cv_.notify_all();
        if (st.worker_.joinable()) {
            st.worker_.join();
        }
        if (st.in_fd_ >= 0) { ::close(st.in_fd_); st.in_fd_ = -1; }
        if (st.err_fd_ >= 0) { ::close(st.err_fd_); st.err_fd_ = -1; }
        if (st.child_pid_ > 0) {
            (void)::kill(st.child_pid_, SIGTERM);
            int status = 0;
            while (::waitpid(st.child_pid_, &status, 0) < 0 && errno == EINTR) {}
            st.child_pid_ = -1;
        }
    }
    st.release_hip_and_files();
}

} // namespace r9700::video_vae

#include "models/h3/h3_controlnet_prep.hpp"

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

int32_t round_half_to_even(double v) noexcept {
    const double f = std::floor(v);
    const double frac = v - f;
    if (frac > 0.5) return static_cast<int32_t>(f + 1.0);
    if (frac < 0.5) return static_cast<int32_t>(f);
    const int64_t fi = static_cast<int64_t>(f);
    return static_cast<int32_t>((fi & 1LL) ? (fi + 1LL) : fi);
}

std::string find_executable_in_path(const char* preferred_abs, const char* bare_name) {
    if (preferred_abs && preferred_abs[0] != '\0' && ::access(preferred_abs, X_OK) == 0) {
        return std::string(preferred_abs);
    }
    const char* path_env = std::getenv("PATH");
    if (path_env != nullptr) {
        std::string_view pv(path_env);
        size_t start = 0;
        while (start <= pv.size()) {
            const size_t colon = pv.find(':', start);
            const std::string_view dir = (colon == std::string_view::npos)
                ? pv.substr(start)
                : pv.substr(start, colon - start);
            if (!dir.empty()) {
                std::string cand(dir);
                if (cand.back() != '/') cand.push_back('/');
                cand += bare_name;
                if (::access(cand.c_str(), X_OK) == 0) return cand;
            }
            if (colon == std::string_view::npos) break;
            start = colon + 1;
        }
    }
    return {};
}

bool exec_capture_stdout_bytes(
    const std::string& exe_path,
    const std::vector<std::string>& args,
    std::vector<uint8_t>& out_bytes,
    int& out_exit_code,
    std::string* err) {
    out_bytes.clear();
    out_exit_code = -1;

    int pfd[2] = {-1, -1};
    if (::pipe2(pfd, O_CLOEXEC) != 0) {
        set_err(err, std::string("pipe2 failed: ") + std::strerror(errno));
        return false;
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(exe_path.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        ::close(pfd[0]);
        ::close(pfd[1]);
        set_err(err, std::string("fork failed: ") + std::strerror(e));
        return false;
    }
    if (pid == 0) {
        ::close(pfd[0]);
        ::setenv("HIP_VISIBLE_DEVICES", "", 1);
        ::setenv("ROCR_VISIBLE_DEVICES", "", 1);
        ::setenv("CUDA_VISIBLE_DEVICES", "", 1);
        while (::dup2(pfd[1], STDOUT_FILENO) < 0 && errno == EINTR) {}
        ::close(pfd[1]);
        const int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            while (::dup2(devnull, STDIN_FILENO) < 0 && errno == EINTR) {}
            while (::dup2(devnull, STDERR_FILENO) < 0 && errno == EINTR) {}
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        ::execv(exe_path.c_str(), argv.data());
        ::_exit(127);
    }

    ::close(pfd[1]);
    uint8_t chunk[65536];
    for (;;) {
        const ssize_t n = ::read(pfd[0], chunk, sizeof(chunk));
        if (n > 0) {
            out_bytes.insert(out_bytes.end(), chunk, chunk + n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            const int e = errno;
            ::close(pfd[0]);
            int status = 0;
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            set_err(err, std::string("read from child pipe failed: ") + std::strerror(e));
            return false;
        }
    }
    ::close(pfd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            set_err(err, std::string("waitpid failed: ") + std::strerror(errno));
            return false;
        }
    }
    if (WIFEXITED(status)) {
        out_exit_code = WEXITSTATUS(status);
        return true;
    }
    set_err(err, "child process terminated abnormally: " + exe_path);
    return false;
}

struct AxisInterp {
    int32_t i0 = 0;
    int32_t i1 = 0;
    float w1 = 0.0f;
    float w0 = 1.0f;
};

std::vector<AxisInterp> build_align_corners_false_table(int32_t in_len, int32_t out_len) {
    std::vector<AxisInterp> tbl(static_cast<size_t>(out_len));
    const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
    const double max_coord = static_cast<double>(in_len - 1);
    for (int32_t o = 0; o < out_len; ++o) {
        double src = (static_cast<double>(o) + 0.5) * scale - 0.5;
        if (src < 0.0) src = 0.0;
        if (src > max_coord) src = max_coord;
        const int32_t i0 = static_cast<int32_t>(std::floor(src));
        const int32_t i1 = std::min(i0 + 1, in_len - 1);
        const float w1 = static_cast<float>(src - static_cast<double>(i0));
        tbl[static_cast<size_t>(o)] = {i0, i1, w1, 1.0f - w1};
    }
    return tbl;
}

} // namespace

int32_t compute_controlnet_frame_count(int32_t video_latent_t) noexcept {
    const int32_t blocks = (video_latent_t >= 2) ? ((video_latent_t - 2) / 5) : 0;
    return std::max<int32_t>(blocks, 0) * 17 + 5;
}

ControlCropBox compute_center_crop_box(
    int32_t src_w,
    int32_t src_h,
    int32_t target_w,
    int32_t target_h) noexcept {
    ControlCropBox box{};
    if (src_w <= 0 || src_h <= 0) {
        return box;
    }
    if (target_w <= 0 || target_h <= 0) {
        box.x0 = 0;
        box.y0 = 0;
        box.w  = src_w;
        box.h  = src_h;
        return box;
    }
    const double old_aspect = static_cast<double>(src_w) / static_cast<double>(src_h);
    const double new_aspect = static_cast<double>(target_w) / static_cast<double>(target_h);
    int32_t crop_x = 0;
    int32_t crop_y = 0;
    if (old_aspect > new_aspect) {
        crop_x = round_half_to_even((static_cast<double>(src_w) - static_cast<double>(src_w) * (new_aspect / old_aspect)) / 2.0);
    } else if (old_aspect < new_aspect) {
        crop_y = round_half_to_even((static_cast<double>(src_h) - static_cast<double>(src_h) * (old_aspect / new_aspect)) / 2.0);
    }
    crop_x = std::clamp<int32_t>(crop_x, 0, (src_w - 1) / 2);
    crop_y = std::clamp<int32_t>(crop_y, 0, (src_h - 1) / 2);
    box.x0 = crop_x;
    box.y0 = crop_y;
    box.w  = src_w - 2 * crop_x;
    box.h  = src_h - 2 * crop_y;
    return box;
}

bool load_control_media_frames_rgb_u8(
    const std::string& path,
    int32_t max_frames_needed,
    std::vector<uint8_t>& out_frames_thwc_u8,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err) {
    out_frames_thwc_u8.clear();
    out_t = 0;
    out_h = 0;
    out_w = 0;

    if (path.empty()) {
        set_err(err, "control media path is empty");
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        set_err(err, "control media file does not exist or is not a regular file: " + path);
        return false;
    }

    const std::string ffprobe_exe = find_executable_in_path("/usr/bin/ffprobe", "ffprobe");
    const std::string ffmpeg_exe = find_executable_in_path("/usr/bin/ffmpeg", "ffmpeg");
    if (ffprobe_exe.empty() || ffmpeg_exe.empty()) {
        set_err(err, "ffprobe/ffmpeg executables not found");
        return false;
    }

    std::vector<uint8_t> probe_bytes;
    int probe_rc = -1;
    const std::vector<std::string> probe_args = {
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        path
    };
    if (!exec_capture_stdout_bytes(ffprobe_exe, probe_args, probe_bytes, probe_rc, err) || probe_rc != 0) {
        if (err && err->empty()) set_err(err, "ffprobe failed on control media: " + path);
        return false;
    }

    std::string probe_str(reinterpret_cast<const char*>(probe_bytes.data()), probe_bytes.size());
    int32_t w = 0;
    int32_t h = 0;
    {
        size_t pos = 0;
        while (pos < probe_str.size() && std::isspace(static_cast<unsigned char>(probe_str[pos]))) ++pos;
        const size_t x_pos = probe_str.find('x', pos);
        if (x_pos == std::string::npos) {
            set_err(err, "ffprobe did not return WxH for control media: " + path);
            return false;
        }
        char* ep1 = nullptr;
        char* ep2 = nullptr;
        const long lw = std::strtol(probe_str.c_str() + pos, &ep1, 10);
        const long lh = std::strtol(probe_str.c_str() + x_pos + 1, &ep2, 10);
        if (ep1 == probe_str.c_str() + pos || ep2 == probe_str.c_str() + x_pos + 1 || lw <= 0 || lh <= 0) {
            set_err(err, "invalid dimensions from ffprobe for control media: " + path);
            return false;
        }
        w = static_cast<int32_t>(lw);
        h = static_cast<int32_t>(lh);
    }

    std::vector<std::string> ff_args = {
        "-v", "error",
        "-nostdin",
        "-i", path
    };
    if (max_frames_needed > 0) {
        ff_args.push_back("-frames:v");
        ff_args.push_back(std::to_string(max_frames_needed));
    }
    ff_args.push_back("-f");
    ff_args.push_back("rawvideo");
    ff_args.push_back("-pix_fmt");
    ff_args.push_back("rgb24");
    ff_args.push_back("-");

    std::vector<uint8_t> raw_rgb;
    int ff_rc = -1;
    if (!exec_capture_stdout_bytes(ffmpeg_exe, ff_args, raw_rgb, ff_rc, err) || ff_rc != 0) {
        if (err && err->empty()) set_err(err, "ffmpeg decode failed on control media: " + path);
        return false;
    }

    const size_t frame_bytes = static_cast<size_t>(h) * static_cast<size_t>(w) * 3;
    if (frame_bytes == 0 || raw_rgb.size() < frame_bytes) {
        set_err(err, "ffmpeg produced fewer than 1 full RGB24 frame for: " + path);
        return false;
    }
    size_t n_frames = raw_rgb.size() / frame_bytes;
    if (max_frames_needed > 0 && n_frames > static_cast<size_t>(max_frames_needed)) {
        n_frames = static_cast<size_t>(max_frames_needed);
    }
    raw_rgb.resize(n_frames * frame_bytes);
    out_frames_thwc_u8 = std::move(raw_rgb);
    out_t = static_cast<int32_t>(n_frames);
    out_h = h;
    out_w = w;
    return true;
}

bool load_control_media_frames_rgb_f32(
    const std::string& path,
    int32_t max_frames_needed,
    std::vector<float>& out_frames_thwc,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err) {
    out_frames_thwc.clear();
    out_t = 0;
    out_h = 0;
    out_w = 0;

    std::vector<uint8_t> raw_rgb;
    if (!load_control_media_frames_rgb_u8(path, max_frames_needed, raw_rgb, out_t, out_h, out_w, err)) {
        return false;
    }
    const size_t total_elems = raw_rgb.size();
    out_frames_thwc.resize(total_elems);
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < total_elems; ++i) {
        out_frames_thwc[i] = static_cast<float>(raw_rgb[i]) * kInv255;
    }
    return true;
}

bool fit_and_upscale_control_frames(
    const float* src_thwc,
    int32_t src_t,
    int32_t src_h,
    int32_t src_w,
    int32_t src_c,
    int32_t target_frames,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_thwc,
    std::string* err,
    int32_t crop_ref_w,
    int32_t crop_ref_h) {
    if (src_thwc == nullptr || src_t <= 0 || src_h <= 0 || src_w <= 0 || src_c <= 0 ||
        target_frames <= 0 || dst_w <= 0 || dst_h <= 0) {
        set_err(err, "fit_and_upscale_control_frames: invalid input dimensions");
        return false;
    }

    const int32_t ref_w = (crop_ref_w > 0 && crop_ref_h > 0) ? crop_ref_w : dst_w;
    const int32_t ref_h = (crop_ref_w > 0 && crop_ref_h > 0) ? crop_ref_h : dst_h;
    const ControlCropBox box = compute_center_crop_box(src_w, src_h, ref_w, ref_h);
    const int32_t crop_x = box.x0;
    const int32_t crop_y = box.y0;
    const int32_t crop_w = box.w;
    const int32_t crop_h = box.h;

    const auto y_tbl = build_align_corners_false_table(crop_h, dst_h);
    const auto x_tbl = build_align_corners_false_table(crop_w, dst_w);

    const size_t src_frame_stride = static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * static_cast<size_t>(src_c);
    const size_t dst_frame_stride = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * static_cast<size_t>(src_c);
    out_thwc.resize(static_cast<size_t>(target_frames) * dst_frame_stride);

    int32_t prev_sf = -1;
    for (int32_t f = 0; f < target_frames; ++f) {
        const int32_t sf = std::min(f, src_t - 1);
        float* dst_frame = out_thwc.data() + static_cast<size_t>(f) * dst_frame_stride;
        if (f > 0 && sf == prev_sf) {
            const float* prev_dst = out_thwc.data() + static_cast<size_t>(f - 1) * dst_frame_stride;
            std::memcpy(dst_frame, prev_dst, dst_frame_stride * sizeof(float));
            continue;
        }
        prev_sf = sf;
        const float* src_frame = src_thwc + static_cast<size_t>(sf) * src_frame_stride;
        for (int32_t dy = 0; dy < dst_h; ++dy) {
            const AxisInterp& yt = y_tbl[static_cast<size_t>(dy)];
            const size_t row0_off = static_cast<size_t>(crop_y + yt.i0) * static_cast<size_t>(src_w);
            const size_t row1_off = static_cast<size_t>(crop_y + yt.i1) * static_cast<size_t>(src_w);
            float* dst_row = dst_frame + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * static_cast<size_t>(src_c);
            for (int32_t dx = 0; dx < dst_w; ++dx) {
                const AxisInterp& xt = x_tbl[static_cast<size_t>(dx)];
                const float* p00 = src_frame + (row0_off + static_cast<size_t>(crop_x + xt.i0)) * static_cast<size_t>(src_c);
                const float* p01 = src_frame + (row0_off + static_cast<size_t>(crop_x + xt.i1)) * static_cast<size_t>(src_c);
                const float* p10 = src_frame + (row1_off + static_cast<size_t>(crop_x + xt.i0)) * static_cast<size_t>(src_c);
                const float* p11 = src_frame + (row1_off + static_cast<size_t>(crop_x + xt.i1)) * static_cast<size_t>(src_c);
                const float w00 = yt.w0 * xt.w0;
                const float w01 = yt.w0 * xt.w1;
                const float w10 = yt.w1 * xt.w0;
                const float w11 = yt.w1 * xt.w1;
                float* dst_px = dst_row + static_cast<size_t>(dx) * static_cast<size_t>(src_c);
                for (int32_t c = 0; c < src_c; ++c) {
                    dst_px[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                }
            }
        }
    }
    return true;
}

void pack_control_thwc01_to_vae_ncthw_neg1_1(
    const float* thwc,
    int32_t T,
    int32_t H,
    int32_t W,
    std::vector<float>& out_ncthw) {
    if (thwc == nullptr || T <= 0 || H <= 0 || W <= 0) {
        out_ncthw.clear();
        return;
    }
    const size_t plane = static_cast<size_t>(T) * static_cast<size_t>(H) * static_cast<size_t>(W);
    out_ncthw.resize(3 * plane);
    float* c0 = out_ncthw.data();
    float* c1 = c0 + plane;
    float* c2 = c1 + plane;
    for (size_t i = 0; i < plane; ++i) {
        const size_t base = i * 3;
        c0[i] = thwc[base + 0] * 2.0f - 1.0f;
        c1[i] = thwc[base + 1] * 2.0f - 1.0f;
        c2[i] = thwc[base + 2] * 2.0f - 1.0f;
    }
}

bool prepare_inpaint_masked_rgb_and_visibility(
    const float* src_thwc_opt,
    const float* mask_thwc,
    int32_t src_t,
    int32_t src_h,
    int32_t src_w,
    int32_t mask_t,
    int32_t mask_h,
    int32_t mask_w,
    int32_t mask_c,
    int32_t target_frames,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_masked_vae_ncthw,
    std::vector<float>& out_visibility_1thw,
    std::string* err) {
    if (mask_thwc == nullptr || mask_t <= 0 || mask_h <= 0 || mask_w <= 0 || mask_c <= 0 ||
        target_frames <= 0 || dst_w <= 0 || dst_h <= 0) {
        set_err(err, "prepare_inpaint_masked_rgb_and_visibility: invalid mask or target dimensions");
        return false;
    }

    const size_t raw_mask_pixels = static_cast<size_t>(mask_t) * static_cast<size_t>(mask_h) * static_cast<size_t>(mask_w);
    std::vector<float> bin_mask_1ch(raw_mask_pixels, 0.0f);
    const float inv_c = 1.0f / static_cast<float>(mask_c);
    for (size_t i = 0; i < raw_mask_pixels; ++i) {
        float sum = 0.0f;
        const size_t base = i * static_cast<size_t>(mask_c);
        for (int32_t c = 0; c < mask_c; ++c) sum += mask_thwc[base + static_cast<size_t>(c)];
        bin_mask_1ch[i] = (sum * inv_c > 0.5f) ? 1.0f : 0.0f;
    }

    std::vector<float> upscaled_mask;
    if (!fit_and_upscale_control_frames(
            bin_mask_1ch.data(), mask_t, mask_h, mask_w, 1,
            target_frames, dst_w, dst_h, upscaled_mask, err)) {
        return false;
    }

    const size_t plane = static_cast<size_t>(target_frames) * static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    out_visibility_1thw.resize(plane);
    for (size_t i = 0; i < plane; ++i) {
        out_visibility_1thw[i] = 1.0f - (upscaled_mask[i] > 0.5f ? 1.0f : 0.0f);
    }

    std::vector<float> fitted_src;
    if (src_thwc_opt != nullptr) {
        if (src_t <= 0 || src_h <= 0 || src_w <= 0) {
            set_err(err, "prepare_inpaint_masked_rgb_and_visibility: invalid source dimensions");
            return false;
        }
        if (!fit_and_upscale_control_frames(
                src_thwc_opt, src_t, src_h, src_w, 3,
                target_frames, dst_w, dst_h, fitted_src, err)) {
            return false;
        }
    } else {
        fitted_src.assign(plane * 3, 0.0f);
    }

    out_masked_vae_ncthw.resize(3 * plane);
    float* c0 = out_masked_vae_ncthw.data();
    float* c1 = c0 + plane;
    float* c2 = c1 + plane;
    for (size_t i = 0; i < plane; ++i) {
        const float vis = out_visibility_1thw[i];
        const float hole = 1.0f - vis;
        const size_t base = i * 3;
        const float m0 = fitted_src[base + 0] * vis + hole * H3_CONTROLNET_IMAGENET_MEAN[0];
        const float m1 = fitted_src[base + 1] * vis + hole * H3_CONTROLNET_IMAGENET_MEAN[1];
        const float m2 = fitted_src[base + 2] * vis + hole * H3_CONTROLNET_IMAGENET_MEAN[2];
        c0[i] = m0 * 2.0f - 1.0f;
        c1[i] = m1 * 2.0f - 1.0f;
        c2[i] = m2 * 2.0f - 1.0f;
    }
    return true;
}

bool interpolate_visibility_trilinear_f32(
    const float* vis_1thw,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    std::vector<float>& out_vis_latent,
    std::string* err) {
    if (vis_1thw == nullptr || in_t <= 0 || in_h <= 0 || in_w <= 0 ||
        t_lat <= 0 || h_lat <= 0 || w_lat <= 0) {
        set_err(err, "interpolate_visibility_trilinear_f32: invalid dimensions");
        return false;
    }
    const auto t_tbl = build_align_corners_false_table(in_t, t_lat);
    const auto y_tbl = build_align_corners_false_table(in_h, h_lat);
    const auto x_tbl = build_align_corners_false_table(in_w, w_lat);

    const size_t in_hw = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    out_vis_latent.resize(static_cast<size_t>(t_lat) * static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat));

    size_t dst_idx = 0;
    for (int32_t ot = 0; ot < t_lat; ++ot) {
        const AxisInterp& tt = t_tbl[static_cast<size_t>(ot)];
        const float* f0 = vis_1thw + static_cast<size_t>(tt.i0) * in_hw;
        const float* f1 = vis_1thw + static_cast<size_t>(tt.i1) * in_hw;
        for (int32_t oy = 0; oy < h_lat; ++oy) {
            const AxisInterp& yt = y_tbl[static_cast<size_t>(oy)];
            const size_t r0 = static_cast<size_t>(yt.i0) * static_cast<size_t>(in_w);
            const size_t r1 = static_cast<size_t>(yt.i1) * static_cast<size_t>(in_w);
            for (int32_t ox = 0; ox < w_lat; ++ox) {
                const AxisInterp& xt = x_tbl[static_cast<size_t>(ox)];
                const float c000 = f0[r0 + static_cast<size_t>(xt.i0)];
                const float c001 = f0[r0 + static_cast<size_t>(xt.i1)];
                const float c010 = f0[r1 + static_cast<size_t>(xt.i0)];
                const float c011 = f0[r1 + static_cast<size_t>(xt.i1)];
                const float c100 = f1[r0 + static_cast<size_t>(xt.i0)];
                const float c101 = f1[r0 + static_cast<size_t>(xt.i1)];
                const float c110 = f1[r1 + static_cast<size_t>(xt.i0)];
                const float c111 = f1[r1 + static_cast<size_t>(xt.i1)];

                const float c00 = xt.w0 * c000 + xt.w1 * c001;
                const float c01 = xt.w0 * c010 + xt.w1 * c011;
                const float c10 = xt.w0 * c100 + xt.w1 * c101;
                const float c11 = xt.w0 * c110 + xt.w1 * c111;

                const float c0 = yt.w0 * c00 + yt.w1 * c01;
                const float c1 = yt.w0 * c10 + yt.w1 * c11;
                out_vis_latent[dst_idx++] = tt.w0 * c0 + tt.w1 * c1;
            }
        }
    }
    return true;
}

bool concat_inpaint_control_latent_49ch(
    const float* hint_24,
    const float* vis_1,
    const float* masked_24,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    std::vector<float>& out_49,
    std::string* err) {
    if (hint_24 == nullptr || vis_1 == nullptr || masked_24 == nullptr ||
        t_lat <= 0 || h_lat <= 0 || w_lat <= 0) {
        set_err(err, "concat_inpaint_control_latent_49ch: invalid pointer or latent shape");
        return false;
    }
    const size_t plane = static_cast<size_t>(t_lat) * static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
    out_49.resize(49 * plane);
    std::memcpy(out_49.data(), hint_24, 24 * plane * sizeof(float));
    std::memcpy(out_49.data() + 24 * plane, vis_1, plane * sizeof(float));
    std::memcpy(out_49.data() + 25 * plane, masked_24, 24 * plane * sizeof(float));
    return true;
}

} // namespace r9700::models::h3

#include "models/h3/h3_cond_io.hpp"
#include "r9700/safetensors_writer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <unordered_map>

namespace r9700::models::h3 {

namespace {

bool parse_i64_str(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const long long val = std::strtoll(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool parse_i32_str(const std::string& s, int32_t& out) {
    int64_t v = 0;
    if (!parse_i64_str(s, v)) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_f32_str(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const float val = std::strtof(s.c_str(), &endp);
    if (endp == s.c_str() || *endp != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool parse_bool_str(const std::string& s, bool& out) {
    if (s == "1" || s == "true" || s == "True" || s == "TRUE") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "False" || s == "FALSE") {
        out = false;
        return true;
    }
    return false;
}

size_t shape_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) return 0;
        n *= static_cast<size_t>(d);
    }
    return n;
}

std::string format_f64_fixed(double v, int decimals = 3) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return std::string(buf);
}

} // namespace

bool H3CondIO::load_cond_in(
    const std::string& path,
    H3CondPackage& out_pkg,
    std::string* err) {
    out_pkg.reset();
    if (!out_pkg.mmap.open(path, err)) {
        return false;
    }
    const auto& st = out_pkg.mmap;
    const auto& md = st.metadata();

    auto read_opt_i64 = [&](const char* k, int64_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i64_str(it->second, dst)) {
            if (err) *err = std::string("Invalid integer metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_i32 = [&](const char* k, int32_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i32_str(it->second, dst)) {
            if (err) *err = std::string("Invalid int32 metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_f32 = [&](const char* k, float& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_f32_str(it->second, dst)) {
            if (err) *err = std::string("Invalid float metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_bool = [&](const char* k, bool& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_bool_str(it->second, dst)) {
            if (err) *err = std::string("Invalid bool metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };

    if (!read_opt_i64("seed", out_pkg.meta.seed) ||
        !read_opt_i32("steps", out_pkg.meta.steps) ||
        !read_opt_f32("denoise", out_pkg.meta.denoise) ||
        !read_opt_f32("shift_v", out_pkg.meta.shift_v) ||
        !read_opt_f32("shift_a", out_pkg.meta.shift_a) ||
        !read_opt_i32("dense_steps", out_pkg.meta.dense_steps) ||
        !read_opt_f32("spark_topk", out_pkg.meta.spark_topk) ||
        !read_opt_bool("lock_audio", out_pkg.meta.lock_audio) ||
        !read_opt_i32("orig_t", out_pkg.meta.orig_t) ||
        !read_opt_i32("orig_h", out_pkg.meta.orig_h) ||
        !read_opt_i32("orig_w", out_pkg.meta.orig_w)) {
        return false;
    }
    if (auto it = md.find("stage"); it != md.end()) {
        out_pkg.meta.stage = it->second;
    }

    const bool has_num_cond_md = (md.find("num_cond_videos") != md.end());
    if (has_num_cond_md && !read_opt_i32("num_cond_videos", out_pkg.meta.num_cond_videos)) {
        return false;
    }
    const bool has_num_cond_aud_md = (md.find("num_cond_audios") != md.end());
    if (has_num_cond_aud_md && !read_opt_i32("num_cond_audios", out_pkg.meta.num_cond_audios)) {
        return false;
    }
    if (out_pkg.meta.steps <= 0) {
        if (err) *err = "cond_in metadata 'steps' must be > 0";
        return false;
    }
    if (out_pkg.meta.denoise <= 0.0f || out_pkg.meta.denoise > 1.0001f) {
        if (err) *err = "cond_in metadata 'denoise' out of range (0, 1]";
        return false;
    }
    if (out_pkg.meta.num_cond_videos < 0) {
        if (err) *err = "cond_in metadata 'num_cond_videos' must be >= 0";
        return false;
    }

    // 1. text_embeds: BF16 [L_txt, 5120] (also accept [1, L_txt, D_txt])
    if (!st.has("text_embeds")) {
        if (err) *err = "Missing required tensor 'text_embeds'";
        return false;
    }
    {
        const auto& e = st.at("text_embeds");
        if (e.dtype != DType::BF16) {
            if (err) *err = "'text_embeds' must have dtype BF16";
            return false;
        }
        if (e.shape.size() == 2) {
            out_pkg.text_len = static_cast<int32_t>(e.shape[0]);
            out_pkg.text_dim = static_cast<int32_t>(e.shape[1]);
        } else if (e.shape.size() == 3 && e.shape[0] == 1) {
            out_pkg.text_len = static_cast<int32_t>(e.shape[1]);
            out_pkg.text_dim = static_cast<int32_t>(e.shape[2]);
        } else {
            if (err) *err = "'text_embeds' must have shape [L_txt, D_txt] or [1, L_txt, D_txt]";
            return false;
        }
        if (out_pkg.text_len <= 0 || (out_pkg.text_dim != 5120 && out_pkg.text_dim != 5376)) {
            if (err) *err = "'text_embeds' has invalid dimensions (expected D_txt=5120 or 5376, L_txt>0)";
            return false;
        }
        out_pkg.text_embeds = static_cast<const __hip_bfloat16*>(e.host_ptr);
    }

    if (st.has("text_token_tags")) {
        const auto& e = st.at("text_token_tags");
        if (e.dtype != DType::I32) {
            if (err) *err = "'text_token_tags' must have dtype I32";
            return false;
        }
        const int64_t len = (e.shape.size() == 1) ? e.shape[0]
            : ((e.shape.size() == 2 && e.shape[0] == 1) ? e.shape[1] : -1);
        if (len != out_pkg.text_len) {
            if (err) *err = "'text_token_tags' length does not match text_embeds L_txt";
            return false;
        }
        out_pkg.text_token_tags = static_cast<const int32_t*>(e.host_ptr);
    }

    // 2. video_noise: F32 [1, 24, T, H, W]
    if (!st.has("video_noise")) {
        if (err) *err = "Missing required tensor 'video_noise'";
        return false;
    }
    {
        const auto& e = st.at("video_noise");
        if (e.dtype != DType::F32 || e.shape.size() != 5 || e.shape[0] != 1 || e.shape[1] != 24 ||
            e.shape[2] <= 0 || e.shape[3] <= 0 || e.shape[4] <= 0) {
            if (err) *err = "'video_noise' must be F32 with shape [1, 24, T, H, W] and T,H,W > 0";
            return false;
        }
        for (size_t i = 0; i < 5; ++i) out_pkg.video_shape[i] = e.shape[i];
        out_pkg.video_numel = shape_numel(e.shape);
        out_pkg.video_noise = static_cast<const float*>(e.host_ptr);
        if (out_pkg.meta.orig_t == 0) out_pkg.meta.orig_t = static_cast<int32_t>(e.shape[2]);
        if (out_pkg.meta.orig_h == 0) out_pkg.meta.orig_h = static_cast<int32_t>(e.shape[3]);
        if (out_pkg.meta.orig_w == 0) out_pkg.meta.orig_w = static_cast<int32_t>(e.shape[4]);
    }

    // 3. audio_noise: F32 [1, 32, 2, Ta]
    if (!st.has("audio_noise")) {
        if (err) *err = "Missing required tensor 'audio_noise'";
        return false;
    }
    {
        const auto& e = st.at("audio_noise");
        if (e.dtype != DType::F32 || e.shape.size() != 4 || e.shape[0] != 1 || e.shape[1] != 32 ||
            e.shape[2] != 2 || e.shape[3] <= 0) {
            if (err) *err = "'audio_noise' must be F32 with shape [1, 32, 2, Ta] and Ta > 0";
            return false;
        }
        for (size_t i = 0; i < 4; ++i) out_pkg.audio_shape[i] = e.shape[i];
        out_pkg.audio_numel = shape_numel(e.shape);
        out_pkg.audio_noise = static_cast<const float*>(e.host_ptr);
    }

    // 4. video_init / audio_init
    const bool require_video_init = (out_pkg.meta.denoise < 0.9999f);
    const bool require_audio_init = (out_pkg.meta.denoise < 0.9999f) || out_pkg.meta.lock_audio;
    if (st.has("video_init")) {
        const auto& e = st.at("video_init");
        if (e.dtype != DType::F32 || e.shape.size() != 5 ||
            e.shape[0] != out_pkg.video_shape[0] || e.shape[1] != out_pkg.video_shape[1] ||
            e.shape[2] != out_pkg.video_shape[2] || e.shape[3] != out_pkg.video_shape[3] ||
            e.shape[4] != out_pkg.video_shape[4]) {
            if (err) *err = "'video_init' must be F32 matching 'video_noise' shape";
            return false;
        }
        out_pkg.video_init = static_cast<const float*>(e.host_ptr);
    } else if (require_video_init) {
        if (err) *err = "Missing 'video_init' required when denoise < 1.0";
        return false;
    }

    if (st.has("audio_init")) {
        const auto& e = st.at("audio_init");
        if (e.dtype != DType::F32 || e.shape.size() != 4 ||
            e.shape[0] != out_pkg.audio_shape[0] || e.shape[1] != out_pkg.audio_shape[1] ||
            e.shape[2] != out_pkg.audio_shape[2] || e.shape[3] != out_pkg.audio_shape[3]) {
            if (err) *err = "'audio_init' must be F32 matching 'audio_noise' shape";
            return false;
        }
        out_pkg.audio_init = static_cast<const float*>(e.host_ptr);
    } else if (require_audio_init) {
        if (err) *err = "Missing 'audio_init' required when denoise < 1.0 or lock_audio=1";
        return false;
    }

    // 5. cond_video_0 .. cond_video_{K-1}
    if (!has_num_cond_md) {
        int32_t k = 0;
        while (st.has("cond_video_" + std::to_string(k))) {
            ++k;
        }
        out_pkg.meta.num_cond_videos = k;
    }
    out_pkg.cond_videos.reserve(static_cast<size_t>(out_pkg.meta.num_cond_videos));
    for (int32_t k = 0; k < out_pkg.meta.num_cond_videos; ++k) {
        const std::string key = "cond_video_" + std::to_string(k);
        if (!st.has(key)) {
            if (err) *err = "Missing condition video tensor '" + key + "' declared by num_cond_videos";
            return false;
        }
        const auto& e = st.at(key);
        if (e.dtype != DType::F32 || e.shape.size() != 5 || e.shape[0] != 1 || e.shape[1] != 24 ||
            e.shape[2] <= 0 || e.shape[3] <= 0 || e.shape[4] <= 0) {
            if (err) *err = "'" + key + "' must be F32 with shape [1, 24, Tc, Hc, Wc]";
            return false;
        }
        H3CondVideoView view;
        view.key = key;
        for (size_t i = 0; i < 5; ++i) view.shape[i] = e.shape[i];
        view.data = static_cast<const float*>(e.host_ptr);
        view.numel = shape_numel(e.shape);
        out_pkg.cond_videos.push_back(std::move(view));
    }

    // 5b. cond_audio_0 .. cond_audio_{Ka-1}
    if (!has_num_cond_aud_md) {
        int32_t ka = 0;
        while (st.has("cond_audio_" + std::to_string(ka))) {
            ++ka;
        }
        out_pkg.meta.num_cond_audios = ka;
    }
    out_pkg.cond_audios.reserve(static_cast<size_t>(out_pkg.meta.num_cond_audios));
    for (int32_t ka = 0; ka < out_pkg.meta.num_cond_audios; ++ka) {
        const std::string key = "cond_audio_" + std::to_string(ka);
        if (!st.has(key)) {
            if (err) *err = "Missing condition audio tensor '" + key + "' declared by num_cond_audios";
            return false;
        }
        const auto& e = st.at(key);
        if (e.dtype != DType::F32 || e.shape.size() != 4 || e.shape[0] != 1 || e.shape[1] != 32 ||
            e.shape[2] != 2 || e.shape[3] <= 0) {
            if (err) *err = "'" + key + "' must be F32 with shape [1, 32, 2, La]";
            return false;
        }
        H3CondAudioView view;
        view.key = key;
        for (size_t i = 0; i < 4; ++i) view.shape[i] = e.shape[i];
        view.data = static_cast<const float*>(e.host_ptr);
        view.numel = shape_numel(e.shape);
        out_pkg.cond_audios.push_back(std::move(view));
    }

    // 6. position_ids: F64 [S, 3]
    if (!st.has("position_ids")) {
        if (err) *err = "Missing required tensor 'position_ids'";
        return false;
    }
    {
        const auto& e = st.at("position_ids");
        if (e.dtype != DType::F64 || e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] != 3) {
            if (err) *err = "'position_ids' must be F64 with shape [S, 3] and S > 0";
            return false;
        }
        out_pkg.seq_len = static_cast<int32_t>(e.shape[0]);
        out_pkg.position_ids = static_cast<const double*>(e.host_ptr);
    }

    // 7. segments: I32 [n_seg, 4] ([start, stop, kind_code, sub_index])
    if (!st.has("segments")) {
        if (err) *err = "Missing required tensor 'segments'";
        return false;
    }
    {
        const auto& e = st.at("segments");
        if (e.dtype != DType::I32 || e.shape.size() != 2 || e.shape[0] <= 0 ||
            (e.shape[1] != 4 && e.shape[1] != 3)) {
            if (err) *err = "'segments' must be I32 with shape [n_seg, 4]";
            return false;
        }
        const int32_t n_seg = static_cast<int32_t>(e.shape[0]);
        const int32_t cols = static_cast<int32_t>(e.shape[1]);
        const auto* raw = static_cast<const int32_t*>(e.host_ptr);
        out_pkg.segments.resize(static_cast<size_t>(n_seg));
        for (int32_t i = 0; i < n_seg; ++i) {
            H3SegmentDesc seg;
            seg.start = raw[i * cols + 0];
            seg.stop = raw[i * cols + 1];
            seg.kind_code = raw[i * cols + 2];
            seg.sub_index = (cols == 4) ? raw[i * cols + 3] : 0;
            if (seg.start < 0 || seg.stop < seg.start || seg.stop > out_pkg.seq_len) {
                if (err) *err = "Segment row " + std::to_string(i) + " has out-of-range [start, stop) vs position_ids S";
                return false;
            }
            if (seg.kind_code < 0 || seg.kind_code > 4) {
                if (err) *err = "Segment row " + std::to_string(i) + " has invalid kind_code (expected 0..4)";
                return false;
            }
            out_pkg.segments[static_cast<size_t>(i)] = seg;
        }
    }

    // 8. sigmas: F32 [steps + 1]
    if (!st.has("sigmas")) {
        if (err) *err = "Missing required tensor 'sigmas'";
        return false;
    }
    {
        const auto& e = st.at("sigmas");
        if (e.dtype != DType::F32 || e.shape.size() != 1 || e.shape[0] < 2) {
            if (err) *err = "'sigmas' must be 1D F32 with length >= 2";
            return false;
        }
        if (has_num_cond_md || md.find("steps") != md.end()) {
            if (md.find("steps") != md.end() && e.shape[0] != static_cast<int64_t>(out_pkg.meta.steps) + 1) {
                if (err) {
                    *err = "'sigmas' length (" + std::to_string(e.shape[0]) +
                           ") does not match metadata steps + 1 (" +
                           std::to_string(out_pkg.meta.steps + 1) + ")";
                }
                return false;
            }
        }
        out_pkg.meta.steps = static_cast<int32_t>(e.shape[0] - 1);
        const auto* raw = static_cast<const float*>(e.host_ptr);
        out_pkg.sigmas.assign(raw, raw + e.shape[0]);
    }

    return true;
}

bool H3CondIO::save_latent_out(
    const std::string& path,
    const float* video_latent,
    const std::array<int64_t, 5>& video_shape,
    const float* audio_latent,
    const std::array<int64_t, 4>& audio_shape,
    const H3LatentOutMetadata& meta,
    std::string* err) {
    if (video_shape[0] != 1 || video_shape[1] != 24 ||
        video_shape[2] <= 0 || video_shape[3] <= 0 || video_shape[4] <= 0) {
        if (err) *err = "save_latent_out: invalid video_latent shape (expected [1, 24, T, H, W])";
        return false;
    }
    if (audio_shape[0] != 1 || audio_shape[1] != 32 ||
        audio_shape[2] != 2 || audio_shape[3] <= 0) {
        if (err) *err = "save_latent_out: invalid audio_latent shape (expected [1, 32, 2, Ta])";
        return false;
    }

    SafetensorsWriter writer;
    writer.add_metadata("dit_wall_ms", format_f64_fixed(meta.dit_wall_ms, 3));
    writer.add_metadata("adaln_precomp_ms", format_f64_fixed(meta.adaln_precomp_ms, 3));
    writer.add_metadata("lora_fold_ms", format_f64_fixed(meta.lora_fold_ms, 3));
    writer.add_metadata("peak_vram_mib", format_f64_fixed(meta.peak_vram_mib, 2));
    writer.add_metadata("steps", std::to_string(meta.steps));
    writer.add_metadata("reuse_kv", meta.reuse_kv ? "1" : "0");

    const std::vector<int64_t> v_shape(video_shape.begin(), video_shape.end());
    const std::vector<int64_t> a_shape(audio_shape.begin(), audio_shape.end());

    if (!writer.add_tensor("video_latent", DType::F32, v_shape, video_latent, false, err)) {
        return false;
    }
    if (!writer.add_tensor("audio_latent", DType::F32, a_shape, audio_latent, false, err)) {
        return false;
    }
    return writer.write_to_file(path, err);
}

namespace {

std::string format_f32_exact(float v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    return std::string(buf);
}

std::string format_f64_exact(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

bool parse_f64_str(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const double val = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str() || *endp != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool parse_u64_str(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    char* endp = nullptr;
    const unsigned long long val = std::strtoull(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

template <size_t N>
std::string format_shape_csv(const std::array<int64_t, N>& sh) {
    std::ostringstream os;
    for (size_t i = 0; i < N; ++i) {
        if (i) os << ',';
        os << sh[i];
    }
    return os.str();
}

template <size_t N>
bool parse_shape_csv(const std::string& s, std::array<int64_t, N>& out) {
    std::stringstream ss(s);
    std::string tok;
    size_t idx = 0;
    while (std::getline(ss, tok, ',')) {
        if (idx >= N) return false;
        int64_t v = 0;
        if (!parse_i64_str(tok, v)) return false;
        out[idx++] = v;
    }
    return idx == N;
}

bool parse_twopass_meta_from_mmap(
    const SafetensorsMmap& st,
    H3TwoPassLatentMetadata& out_meta,
    std::string* err) {
    out_meta = H3TwoPassLatentMetadata{};
    const auto& md = st.metadata();

    auto get_str = [&](const std::string& k, std::string& dst) {
        auto it = md.find(k);
        if (it != md.end()) dst = it->second;
    };
    auto get_i32 = [&](const std::string& k, int32_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i32_str(it->second, dst)) {
            if (err) *err = "Invalid int32 metadata '" + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto get_i64 = [&](const std::string& k, int64_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i64_str(it->second, dst)) {
            if (err) *err = "Invalid int64 metadata '" + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto get_u64 = [&](const std::string& k, uint64_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_u64_str(it->second, dst)) {
            if (err) *err = "Invalid uint64 metadata '" + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto get_f32 = [&](const std::string& k, float& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_f32_str(it->second, dst)) {
            if (err) *err = "Invalid float metadata '" + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto get_bool = [&](const std::string& k, bool& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_bool_str(it->second, dst)) {
            if (err) *err = "Invalid bool metadata '" + k + "': " + it->second;
            return false;
        }
        return true;
    };

    auto fv_it = md.find("format_version");
    if (fv_it == md.end() ||
        (fv_it->second != "h3_twopass_latent_v1" &&
         fv_it->second != "h3_cond_v1" &&
         fv_it->second != "h3_b1_delta_v1")) {
        if (err) *err = "Unsupported or missing twopass latent bundle format_version";
        return false;
    }
    out_meta.format_version = fv_it->second;
    get_str("mode", out_meta.mode);
    get_str("cond_ref_path", out_meta.cond_ref_path);
    if (!get_i32("width", out_meta.width) ||
        !get_i32("height", out_meta.height) ||
        !get_i32("frames", out_meta.frames) ||
        !get_i64("seed", out_meta.seed) ||
        !get_i32("steps", out_meta.steps) ||
        !get_i32("dense_steps", out_meta.dense_steps) ||
        !get_f32("denoise", out_meta.denoise) ||
        !get_f32("cfg", out_meta.cfg) ||
        !get_f32("shift_v", out_meta.shift_v) ||
        !get_f32("shift_a", out_meta.shift_a) ||
        !get_f32("spark_topk", out_meta.spark_topk) ||
        !get_bool("lock_audio", out_meta.lock_audio) ||
        !get_i32("text_tokens", out_meta.text_tokens) ||
        !get_i32("text_dim", out_meta.text_dim) ||
        !get_i32("neg_text_tokens", out_meta.neg_text_tokens) ||
        !get_i32("neg_text_dim", out_meta.neg_text_dim)) {
        return false;
    }
    get_str("prompt", out_meta.prompt);
    get_str("negative_prompt", out_meta.negative_prompt);
    get_str("prompt_cache_key", out_meta.prompt_cache_key);
    get_str("neg_prompt_cache_key", out_meta.neg_prompt_cache_key);
    get_str("mm_canonical_tag_prefix", out_meta.mm_canonical_tag_prefix);

    if (auto it = md.find("b1_video_shape"); it != md.end()) {
        if (!parse_shape_csv(it->second, out_meta.b1_video_shape)) {
            if (err) *err = "Invalid b1_video_shape metadata";
            return false;
        }
    } else if (st.has("b1_video_latent")) {
        const auto& e = st.at("b1_video_latent");
        if (e.shape.size() == 5) {
            for (size_t i = 0; i < 5; ++i) out_meta.b1_video_shape[i] = e.shape[i];
        }
    }
    if (auto it = md.find("b1_audio_shape"); it != md.end()) {
        if (!parse_shape_csv(it->second, out_meta.b1_audio_shape)) {
            if (err) *err = "Invalid b1_audio_shape metadata";
            return false;
        }
    } else if (st.has("b1_audio_latent")) {
        const auto& e = st.at("b1_audio_latent");
        if (e.shape.size() == 4) {
            for (size_t i = 0; i < 4; ++i) out_meta.b1_audio_shape[i] = e.shape[i];
        }
    }

    int32_t mm_v_count = 0, mm_a_count = 0, mm_o_count = 0;
    if (!get_i32("mm_video_count", mm_v_count) ||
        !get_i32("mm_audio_count", mm_a_count) ||
        !get_i32("mm_ordered_count", mm_o_count) ||
        mm_v_count < 0 || mm_a_count < 0 || mm_o_count < 0) {
        if (err && err->empty()) *err = "Invalid mm_bundle count metadata";
        return false;
    }
    out_meta.mm_video_metas.resize(static_cast<size_t>(mm_v_count));
    for (int32_t i = 0; i < mm_v_count; ++i) {
        auto& m = out_meta.mm_video_metas[static_cast<size_t>(i)];
        const std::string p = "mm_v_" + std::to_string(i) + "_";
        get_str(p + "key", m.key);
        get_str(p + "prompt_tag", m.prompt_tag);
        uint64_t off_u = 0, numel_u = 0;
        if (!get_i32(p + "comfy_kind", m.comfy_kind) ||
            !get_i32(p + "segment_kind", m.segment_kind) ||
            !get_u64(p + "offset", off_u) ||
            !get_u64(p + "numel", numel_u) ||
            !get_i32(p + "token_len", m.token_len)) {
            return false;
        }
        m.offset = static_cast<size_t>(off_u);
        m.numel = static_cast<size_t>(numel_u);
        auto sit = md.find(p + "shape");
        if (sit == md.end() || !parse_shape_csv(sit->second, m.shape)) {
            if (err) *err = "Invalid metadata " + p + "shape";
            return false;
        }
    }
    out_meta.mm_audio_metas.resize(static_cast<size_t>(mm_a_count));
    for (int32_t i = 0; i < mm_a_count; ++i) {
        auto& m = out_meta.mm_audio_metas[static_cast<size_t>(i)];
        const std::string p = "mm_a_" + std::to_string(i) + "_";
        get_str(p + "key", m.key);
        get_str(p + "prompt_tag", m.prompt_tag);
        uint64_t off_u = 0, numel_u = 0;
        if (!get_i32(p + "comfy_kind", m.comfy_kind) ||
            !get_i32(p + "segment_kind", m.segment_kind) ||
            !get_u64(p + "offset", off_u) ||
            !get_u64(p + "numel", numel_u) ||
            !get_i32(p + "token_len", m.token_len)) {
            return false;
        }
        m.offset = static_cast<size_t>(off_u);
        m.numel = static_cast<size_t>(numel_u);
        auto sit = md.find(p + "shape");
        if (sit == md.end() || !parse_shape_csv(sit->second, m.shape)) {
            if (err) *err = "Invalid metadata " + p + "shape";
            return false;
        }
    }
    out_meta.mm_ordered_items.resize(static_cast<size_t>(mm_o_count));
    for (int32_t i = 0; i < mm_o_count; ++i) {
        auto& o = out_meta.mm_ordered_items[static_cast<size_t>(i)];
        const std::string p = "mm_o_" + std::to_string(i) + "_";
        get_str(p + "tag", o.tag);
        if (!get_i32(p + "comfy_kind", o.comfy_kind) ||
            !get_i32(p + "segment_kind", o.segment_kind) ||
            !get_i32(p + "cond_video_index", o.cond_video_index) ||
            !get_i32(p + "cond_audio_index", o.cond_audio_index) ||
            !get_i32(p + "token_len", o.token_len)) {
            return false;
        }
    }
    return true;
}

bool add_stage_a_metadata_and_tensors(
    SafetensorsWriter& writer,
    const H3TwoPassLatentBundle& bundle,
    bool include_stage2_control,
    std::string* err) {
    const auto& m = bundle.meta;
    writer.add_metadata("mode", m.mode);
    writer.add_metadata("width", std::to_string(m.width));
    writer.add_metadata("height", std::to_string(m.height));
    writer.add_metadata("frames", std::to_string(m.frames));
    writer.add_metadata("seed", std::to_string(m.seed));
    writer.add_metadata("steps", std::to_string(m.steps));
    writer.add_metadata("dense_steps", std::to_string(m.dense_steps));
    writer.add_metadata("denoise", format_f32_exact(m.denoise));
    writer.add_metadata("cfg", format_f32_exact(m.cfg));
    writer.add_metadata("shift_v", format_f32_exact(m.shift_v));
    writer.add_metadata("shift_a", format_f32_exact(m.shift_a));
    writer.add_metadata("spark_topk", format_f32_exact(m.spark_topk));
    writer.add_metadata("lock_audio", m.lock_audio ? "1" : "0");
    writer.add_metadata("prompt", m.prompt);
    writer.add_metadata("negative_prompt", m.negative_prompt);
    writer.add_metadata("prompt_cache_key", m.prompt_cache_key);
    writer.add_metadata("neg_prompt_cache_key", m.neg_prompt_cache_key);
    writer.add_metadata("text_tokens", std::to_string(m.text_tokens));
    writer.add_metadata("text_dim", std::to_string(m.text_dim));
    writer.add_metadata("neg_text_tokens", std::to_string(m.neg_text_tokens));
    writer.add_metadata("neg_text_dim", std::to_string(m.neg_text_dim));
    writer.add_metadata("b1_video_shape", format_shape_csv(m.b1_video_shape));
    writer.add_metadata("b1_audio_shape", format_shape_csv(m.b1_audio_shape));
    writer.add_metadata("mm_canonical_tag_prefix", m.mm_canonical_tag_prefix);

    writer.add_metadata("mm_video_count", std::to_string(m.mm_video_metas.size()));
    for (size_t i = 0; i < m.mm_video_metas.size(); ++i) {
        const auto& vm = m.mm_video_metas[i];
        const std::string p = "mm_v_" + std::to_string(i) + "_";
        writer.add_metadata(p + "key", vm.key);
        writer.add_metadata(p + "prompt_tag", vm.prompt_tag);
        writer.add_metadata(p + "comfy_kind", std::to_string(vm.comfy_kind));
        writer.add_metadata(p + "segment_kind", std::to_string(vm.segment_kind));
        writer.add_metadata(p + "shape", format_shape_csv(vm.shape));
        writer.add_metadata(p + "offset", std::to_string(vm.offset));
        writer.add_metadata(p + "numel", std::to_string(vm.numel));
        writer.add_metadata(p + "token_len", std::to_string(vm.token_len));
    }
    writer.add_metadata("mm_audio_count", std::to_string(m.mm_audio_metas.size()));
    for (size_t i = 0; i < m.mm_audio_metas.size(); ++i) {
        const auto& am = m.mm_audio_metas[i];
        const std::string p = "mm_a_" + std::to_string(i) + "_";
        writer.add_metadata(p + "key", am.key);
        writer.add_metadata(p + "prompt_tag", am.prompt_tag);
        writer.add_metadata(p + "comfy_kind", std::to_string(am.comfy_kind));
        writer.add_metadata(p + "segment_kind", std::to_string(am.segment_kind));
        writer.add_metadata(p + "shape", format_shape_csv(am.shape));
        writer.add_metadata(p + "offset", std::to_string(am.offset));
        writer.add_metadata(p + "numel", std::to_string(am.numel));
        writer.add_metadata(p + "token_len", std::to_string(am.token_len));
    }
    writer.add_metadata("mm_ordered_count", std::to_string(m.mm_ordered_items.size()));
    for (size_t i = 0; i < m.mm_ordered_items.size(); ++i) {
        const auto& oi = m.mm_ordered_items[i];
        const std::string p = "mm_o_" + std::to_string(i) + "_";
        writer.add_metadata(p + "comfy_kind", std::to_string(oi.comfy_kind));
        writer.add_metadata(p + "segment_kind", std::to_string(oi.segment_kind));
        writer.add_metadata(p + "cond_video_index", std::to_string(oi.cond_video_index));
        writer.add_metadata(p + "cond_audio_index", std::to_string(oi.cond_audio_index));
        writer.add_metadata(p + "token_len", std::to_string(oi.token_len));
        writer.add_metadata(p + "tag", oi.tag);
    }

    writer.add_metadata("locked_ref_audio_shape", format_shape_csv(bundle.locked_ref_audio_shape));
    writer.add_metadata("video_guide_count", std::to_string(bundle.resolved_video_guides.size()));
    for (size_t i = 0; i < bundle.resolved_video_guides.size(); ++i) {
        const auto& g = bundle.resolved_video_guides[i];
        const std::string p = "vg_" + std::to_string(i) + "_";
        writer.add_metadata(p + "frame_idx", std::to_string(g.frame_idx));
        writer.add_metadata(p + "num_frames", std::to_string(g.num_frames));
        writer.add_metadata(p + "strength", format_f32_exact(g.strength));
    }
    writer.add_metadata("audio_guide_count", std::to_string(bundle.resolved_audio_guides.size()));
    for (size_t i = 0; i < bundle.resolved_audio_guides.size(); ++i) {
        const auto& g = bundle.resolved_audio_guides[i];
        const std::string p = "ag_" + std::to_string(i) + "_";
        writer.add_metadata(p + "start_frame", std::to_string(g.start_frame));
        writer.add_metadata(p + "num_frames", std::to_string(g.num_frames));
        writer.add_metadata(p + "strength", format_f32_exact(g.strength));
    }
    writer.add_metadata("keyframe_count", std::to_string(bundle.encoded_keyframes.size()));
    for (size_t i = 0; i < bundle.encoded_keyframes.size(); ++i) {
        const auto& kf = bundle.encoded_keyframes[i];
        const std::string p = "kf_" + std::to_string(i) + "_";
        writer.add_metadata(p + "raw_frame_idx", std::to_string(kf.raw_frame_idx));
        writer.add_metadata(p + "resolved_frame_index", std::to_string(kf.resolved_frame_index));
        writer.add_metadata(p + "timeline_offset_t", format_f64_exact(kf.timeline_offset_t));
        writer.add_metadata(p + "crop_mode", std::to_string(static_cast<int32_t>(kf.crop_mode)));
        writer.add_metadata(p + "has_video", kf.has_video ? "1" : "0");
        writer.add_metadata(p + "guide_pixel_frames", std::to_string(kf.guide_pixel_frames));
        writer.add_metadata(p + "video_latent_t", std::to_string(kf.video_latent_t));
        writer.add_metadata(p + "video_latent_h", std::to_string(kf.video_latent_h));
        writer.add_metadata(p + "video_latent_w", std::to_string(kf.video_latent_w));
        writer.add_metadata(p + "has_audio", kf.has_audio ? "1" : "0");
        writer.add_metadata(p + "max_audio_latent_t", std::to_string(kf.max_audio_latent_t));
        writer.add_metadata(p + "cropped_audio_latent_t", std::to_string(kf.cropped_audio_latent_t));
    }
    writer.add_metadata("has_control_latent", bundle.has_control_latent ? "1" : "0");
    if (bundle.has_control_latent) {
        writer.add_metadata("control_latent_shape", format_shape_csv(bundle.control_latent_shape));
    }
    if (include_stage2_control) {
        writer.add_metadata("has_stage2_control_latent", bundle.has_stage2_control_latent ? "1" : "0");
        if (bundle.has_stage2_control_latent) {
            writer.add_metadata("stage2_control_latent_shape", format_shape_csv(bundle.stage2_control_latent_shape));
        }
    } else {
        writer.add_metadata("has_stage2_control_latent", "0");
    }

    if (!bundle.text_embed.empty()) {
        if (!writer.add_tensor("text_embed", DType::F32, {static_cast<int64_t>(bundle.text_embed.size())}, bundle.text_embed.data(), false, err)) return false;
    }
    if (!bundle.neg_text_embed.empty()) {
        if (!writer.add_tensor("neg_text_embed", DType::F32, {static_cast<int64_t>(bundle.neg_text_embed.size())}, bundle.neg_text_embed.data(), false, err)) return false;
    }
    if (!bundle.text_embed_bf16.empty()) {
        std::vector<int64_t> sh;
        if (m.text_tokens > 0 && m.text_dim > 0 && static_cast<size_t>(m.text_tokens) * static_cast<size_t>(m.text_dim) == bundle.text_embed_bf16.size()) {
            sh = {m.text_tokens, m.text_dim};
        } else {
            sh = {static_cast<int64_t>(bundle.text_embed_bf16.size())};
        }
        if (!writer.add_tensor("text_embed_bf16", DType::BF16, sh, bundle.text_embed_bf16.data(), false, err)) return false;
    }
    if (!bundle.text_token_tags.empty()) {
        if (!writer.add_tensor("text_token_tags", DType::I32, {static_cast<int64_t>(bundle.text_token_tags.size())}, bundle.text_token_tags.data(), false, err)) return false;
    }
    if (!bundle.neg_text_embed_bf16.empty()) {
        std::vector<int64_t> sh;
        if (m.neg_text_tokens > 0 && m.neg_text_dim > 0 && static_cast<size_t>(m.neg_text_tokens) * static_cast<size_t>(m.neg_text_dim) == bundle.neg_text_embed_bf16.size()) {
            sh = {m.neg_text_tokens, m.neg_text_dim};
        } else {
            sh = {static_cast<int64_t>(bundle.neg_text_embed_bf16.size())};
        }
        if (!writer.add_tensor("neg_text_embed_bf16", DType::BF16, sh, bundle.neg_text_embed_bf16.data(), false, err)) return false;
    }
    if (!bundle.neg_text_token_tags.empty()) {
        if (!writer.add_tensor("neg_text_token_tags", DType::I32, {static_cast<int64_t>(bundle.neg_text_token_tags.size())}, bundle.neg_text_token_tags.data(), false, err)) return false;
    }
    if (!bundle.mm_cond_videos_flat.empty()) {
        if (!writer.add_tensor("mm_cond_videos_flat", DType::F32, {static_cast<int64_t>(bundle.mm_cond_videos_flat.size())}, bundle.mm_cond_videos_flat.data(), false, err)) return false;
    }
    if (!bundle.mm_cond_audios_flat.empty()) {
        if (!writer.add_tensor("mm_cond_audios_flat", DType::F32, {static_cast<int64_t>(bundle.mm_cond_audios_flat.size())}, bundle.mm_cond_audios_flat.data(), false, err)) return false;
    }
    if (!bundle.locked_ref_audio_latent.empty()) {
        const std::vector<int64_t> lsh(bundle.locked_ref_audio_shape.begin(), bundle.locked_ref_audio_shape.end());
        const size_t lnum = shape_numel(lsh);
        const std::vector<int64_t> use_sh = (lnum == bundle.locked_ref_audio_latent.size())
            ? lsh
            : std::vector<int64_t>{static_cast<int64_t>(bundle.locked_ref_audio_latent.size())};
        if (!writer.add_tensor("locked_ref_audio_latent", DType::F32, use_sh, bundle.locked_ref_audio_latent.data(), false, err)) return false;
    }
    for (size_t i = 0; i < bundle.resolved_video_guides.size(); ++i) {
        const auto& g = bundle.resolved_video_guides[i];
        if (!g.clean_latent.empty()) {
            if (!writer.add_tensor("video_guide_" + std::to_string(i) + "_clean_latent", DType::F32,
                                   {static_cast<int64_t>(g.clean_latent.size())}, g.clean_latent.data(), false, err)) return false;
        }
    }
    for (size_t i = 0; i < bundle.resolved_audio_guides.size(); ++i) {
        const auto& g = bundle.resolved_audio_guides[i];
        if (!g.clean_latent.empty()) {
            if (!writer.add_tensor("audio_guide_" + std::to_string(i) + "_clean_latent", DType::F32,
                                   {static_cast<int64_t>(g.clean_latent.size())}, g.clean_latent.data(), false, err)) return false;
        }
    }
    for (size_t i = 0; i < bundle.encoded_keyframes.size(); ++i) {
        const auto& kf = bundle.encoded_keyframes[i];
        if (!kf.video_latent.empty()) {
            if (!writer.add_tensor("keyframe_" + std::to_string(i) + "_video_latent", DType::F32,
                                   {static_cast<int64_t>(kf.video_latent.size())}, kf.video_latent.data(), false, err)) return false;
        }
        if (!kf.audio_latent.empty()) {
            if (!writer.add_tensor("keyframe_" + std::to_string(i) + "_audio_latent", DType::F32,
                                   {static_cast<int64_t>(kf.audio_latent.size())}, kf.audio_latent.data(), false, err)) return false;
        }
    }
    if (bundle.has_control_latent && !bundle.control_latent.empty()) {
        const std::vector<int64_t> csh(bundle.control_latent_shape.begin(), bundle.control_latent_shape.end());
        const size_t cnum = shape_numel(csh);
        const std::vector<int64_t> use_sh = (cnum == bundle.control_latent.size())
            ? csh
            : std::vector<int64_t>{static_cast<int64_t>(bundle.control_latent.size())};
        if (!writer.add_tensor("control_latent", DType::F32, use_sh, bundle.control_latent.data(), false, err)) return false;
    }
    if (include_stage2_control && bundle.has_stage2_control_latent && !bundle.stage2_control_latent.empty()) {
        const std::vector<int64_t> csh(bundle.stage2_control_latent_shape.begin(), bundle.stage2_control_latent_shape.end());
        const size_t cnum = shape_numel(csh);
        const std::vector<int64_t> use_sh = (cnum == bundle.stage2_control_latent.size())
            ? csh
            : std::vector<int64_t>{static_cast<int64_t>(bundle.stage2_control_latent.size())};
        if (!writer.add_tensor("stage2_control_latent", DType::F32, use_sh, bundle.stage2_control_latent.data(), false, err)) return false;
    }
    return true;
}

bool write_safetensors_atomic(
    const SafetensorsWriter& writer,
    const std::string& path,
    size_t salt,
    std::string* err) {
    std::error_code ec;
    const std::filesystem::path dst(path);
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(
        static_cast<unsigned long long>(std::hash<std::string>{}(path) ^ salt));
    if (!writer.write_to_file(tmp_path, err)) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    std::filesystem::rename(tmp_path, dst, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        if (err) *err = "Failed to atomically rename safetensors artifact to " + path;
        return false;
    }
    return true;
}

bool load_stage_a_payload_from_mmap(
    const SafetensorsMmap& st,
    H3TwoPassLatentBundle& out_bundle,
    bool load_stage2_control,
    std::string* err) {
    const auto& md = st.metadata();
    auto copy_f32 = [&](const std::string& name, std::vector<float>& dst, bool required) -> bool {
        if (!st.has(name)) {
            if (required && err) *err = "Missing required F32 tensor '" + name + "'";
            return !required;
        }
        const auto& e = st.at(name);
        if (e.dtype != DType::F32) {
            if (err) *err = "Tensor '" + name + "' must be F32";
            return false;
        }
        const size_t n = shape_numel(e.shape);
        if (n * sizeof(float) != e.nbytes()) {
            if (err) *err = "Tensor '" + name + "' byte size mismatch";
            return false;
        }
        dst.resize(n);
        if (n > 0) std::memcpy(dst.data(), e.host_ptr, e.nbytes());
        return true;
    };
    auto copy_bf16 = [&](const std::string& name, std::vector<uint16_t>& dst) -> bool {
        if (!st.has(name)) return true;
        const auto& e = st.at(name);
        if (e.dtype != DType::BF16) {
            if (err) *err = "Tensor '" + name + "' must be BF16";
            return false;
        }
        const size_t n = shape_numel(e.shape);
        if (n * sizeof(uint16_t) != e.nbytes()) {
            if (err) *err = "Tensor '" + name + "' byte size mismatch";
            return false;
        }
        dst.resize(n);
        if (n > 0) std::memcpy(dst.data(), e.host_ptr, e.nbytes());
        return true;
    };
    auto copy_i32 = [&](const std::string& name, std::vector<int32_t>& dst) -> bool {
        if (!st.has(name)) return true;
        const auto& e = st.at(name);
        if (e.dtype != DType::I32) {
            if (err) *err = "Tensor '" + name + "' must be I32";
            return false;
        }
        const size_t n = shape_numel(e.shape);
        if (n * sizeof(int32_t) != e.nbytes()) {
            if (err) *err = "Tensor '" + name + "' byte size mismatch";
            return false;
        }
        dst.resize(n);
        if (n > 0) std::memcpy(dst.data(), e.host_ptr, e.nbytes());
        return true;
    };

    if (!copy_f32("text_embed", out_bundle.text_embed, false)) return false;
    if (!copy_f32("neg_text_embed", out_bundle.neg_text_embed, false)) return false;
    if (!copy_bf16("text_embed_bf16", out_bundle.text_embed_bf16)) return false;
    if (!copy_i32("text_token_tags", out_bundle.text_token_tags)) return false;
    if (!copy_bf16("neg_text_embed_bf16", out_bundle.neg_text_embed_bf16)) return false;
    if (!copy_i32("neg_text_token_tags", out_bundle.neg_text_token_tags)) return false;
    if (!copy_f32("mm_cond_videos_flat", out_bundle.mm_cond_videos_flat, false)) return false;
    if (!copy_f32("mm_cond_audios_flat", out_bundle.mm_cond_audios_flat, false)) return false;
    if (!copy_f32("locked_ref_audio_latent", out_bundle.locked_ref_audio_latent, false)) return false;
    if (auto it = md.find("locked_ref_audio_shape"); it != md.end()) {
        if (!parse_shape_csv(it->second, out_bundle.locked_ref_audio_shape)) {
            if (err) *err = "Invalid locked_ref_audio_shape metadata";
            return false;
        }
    }

    auto get_i32 = [&](const std::string& k, int32_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i32_str(it->second, dst)) {
            if (err) *err = "Invalid int32 metadata '" + k + "'";
            return false;
        }
        return true;
    };
    auto get_f32 = [&](const std::string& k, float& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_f32_str(it->second, dst)) {
            if (err) *err = "Invalid float metadata '" + k + "'";
            return false;
        }
        return true;
    };
    auto get_f64 = [&](const std::string& k, double& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_f64_str(it->second, dst)) {
            if (err) *err = "Invalid double metadata '" + k + "'";
            return false;
        }
        return true;
    };
    auto get_bool = [&](const std::string& k, bool& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_bool_str(it->second, dst)) {
            if (err) *err = "Invalid bool metadata '" + k + "'";
            return false;
        }
        return true;
    };

    int32_t vg_count = 0, ag_count = 0, kf_count = 0;
    if (!get_i32("video_guide_count", vg_count) ||
        !get_i32("audio_guide_count", ag_count) ||
        !get_i32("keyframe_count", kf_count) ||
        vg_count < 0 || ag_count < 0 || kf_count < 0) {
        if (err && err->empty()) *err = "Invalid guide/keyframe count metadata";
        return false;
    }
    out_bundle.resolved_video_guides.resize(static_cast<size_t>(vg_count));
    for (int32_t i = 0; i < vg_count; ++i) {
        auto& g = out_bundle.resolved_video_guides[static_cast<size_t>(i)];
        const std::string p = "vg_" + std::to_string(i) + "_";
        if (!get_i32(p + "frame_idx", g.frame_idx) ||
            !get_i32(p + "num_frames", g.num_frames) ||
            !get_f32(p + "strength", g.strength) ||
            !copy_f32("video_guide_" + std::to_string(i) + "_clean_latent", g.clean_latent, false)) {
            return false;
        }
    }
    out_bundle.resolved_audio_guides.resize(static_cast<size_t>(ag_count));
    for (int32_t i = 0; i < ag_count; ++i) {
        auto& g = out_bundle.resolved_audio_guides[static_cast<size_t>(i)];
        const std::string p = "ag_" + std::to_string(i) + "_";
        if (!get_i32(p + "start_frame", g.start_frame) ||
            !get_i32(p + "num_frames", g.num_frames) ||
            !get_f32(p + "strength", g.strength) ||
            !copy_f32("audio_guide_" + std::to_string(i) + "_clean_latent", g.clean_latent, false)) {
            return false;
        }
    }
    out_bundle.encoded_keyframes.resize(static_cast<size_t>(kf_count));
    for (int32_t i = 0; i < kf_count; ++i) {
        auto& kf = out_bundle.encoded_keyframes[static_cast<size_t>(i)];
        const std::string p = "kf_" + std::to_string(i) + "_";
        int32_t cm = 1;
        if (!get_i32(p + "raw_frame_idx", kf.raw_frame_idx) ||
            !get_i32(p + "resolved_frame_index", kf.resolved_frame_index) ||
            !get_f64(p + "timeline_offset_t", kf.timeline_offset_t) ||
            !get_i32(p + "crop_mode", cm) ||
            !get_bool(p + "has_video", kf.has_video) ||
            !get_i32(p + "guide_pixel_frames", kf.guide_pixel_frames) ||
            !get_i32(p + "video_latent_t", kf.video_latent_t) ||
            !get_i32(p + "video_latent_h", kf.video_latent_h) ||
            !get_i32(p + "video_latent_w", kf.video_latent_w) ||
            !get_bool(p + "has_audio", kf.has_audio) ||
            !get_i32(p + "max_audio_latent_t", kf.max_audio_latent_t) ||
            !get_i32(p + "cropped_audio_latent_t", kf.cropped_audio_latent_t) ||
            !copy_f32("keyframe_" + std::to_string(i) + "_video_latent", kf.video_latent, false) ||
            !copy_f32("keyframe_" + std::to_string(i) + "_audio_latent", kf.audio_latent, false)) {
            return false;
        }
        kf.crop_mode = static_cast<uint8_t>(cm);
    }
    if (!get_bool("has_control_latent", out_bundle.has_control_latent)) return false;
    if (out_bundle.has_control_latent) {
        if (auto it = md.find("control_latent_shape"); it != md.end()) {
            if (!parse_shape_csv(it->second, out_bundle.control_latent_shape)) {
                if (err) *err = "Invalid control_latent_shape metadata";
                return false;
            }
        }
        if (!copy_f32("control_latent", out_bundle.control_latent, true)) return false;
    }
    out_bundle.has_stage2_control_latent = false;
    out_bundle.stage2_control_latent_shape = {1, 0, 0, 0, 0};
    out_bundle.stage2_control_latent.clear();
    if (load_stage2_control) {
        if (auto it_s2 = md.find("has_stage2_control_latent"); it_s2 != md.end()) {
            bool has_s2 = false;
            if (!parse_bool_str(it_s2->second, has_s2)) {
                if (err) *err = "Invalid has_stage2_control_latent metadata";
                return false;
            }
            out_bundle.has_stage2_control_latent = has_s2;
            if (out_bundle.has_stage2_control_latent) {
                if (auto it_sh = md.find("stage2_control_latent_shape"); it_sh != md.end()) {
                    if (!parse_shape_csv(it_sh->second, out_bundle.stage2_control_latent_shape)) {
                        if (err) *err = "Invalid stage2_control_latent_shape metadata";
                        return false;
                    }
                }
                if (!copy_f32("stage2_control_latent", out_bundle.stage2_control_latent, true)) return false;
            }
        }
    }
    return true;
}

bool copy_f32_tensor_from_mmap(
    const SafetensorsMmap& st,
    const std::string& name,
    std::vector<float>& dst,
    bool required,
    std::string* err) {
    if (!st.has(name)) {
        if (required && err) *err = "Missing required F32 tensor '" + name + "'";
        return !required;
    }
    const auto& e = st.at(name);
    if (e.dtype != DType::F32) {
        if (err) *err = "Tensor '" + name + "' must be F32";
        return false;
    }
    const size_t n = shape_numel(e.shape);
    if (n * sizeof(float) != e.nbytes()) {
        if (err) *err = "Tensor '" + name + "' byte size mismatch";
        return false;
    }
    dst.resize(n);
    if (n > 0) std::memcpy(dst.data(), e.host_ptr, e.nbytes());
    return true;
}

std::string resolve_cond_ref_path(const std::string& b1_path, const std::string& cond_ref_path) {
    if (cond_ref_path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path ref_p(cond_ref_path);
    if (ref_p.is_absolute() || std::filesystem::exists(ref_p, ec)) {
        return cond_ref_path;
    }
    const std::filesystem::path b1_p(b1_path);
    if (b1_p.has_parent_path()) {
        const std::filesystem::path rel = b1_p.parent_path() / ref_p;
        if (std::filesystem::exists(rel, ec)) {
            return rel.string();
        }
    }
    return cond_ref_path;
}

} // namespace

bool H3CondIO::save_twopass_latent_bundle(
    const std::string& path,
    const H3TwoPassLatentBundle& bundle,
    std::string* err) {
    if (path.empty()) {
        if (err) *err = "save_twopass_latent_bundle: empty path";
        return false;
    }
    const auto& m = bundle.meta;
    const size_t expected_v = shape_numel(std::vector<int64_t>(m.b1_video_shape.begin(), m.b1_video_shape.end()));
    if (expected_v == 0 || bundle.b1_video_latent.size() != expected_v) {
        if (err) *err = "save_twopass_latent_bundle: b1_video_latent size mismatch vs b1_video_shape";
        return false;
    }
    const size_t expected_a = shape_numel(std::vector<int64_t>(m.b1_audio_shape.begin(), m.b1_audio_shape.end()));
    if (expected_a > 0 && bundle.b1_audio_latent.size() != expected_a) {
        if (err) *err = "save_twopass_latent_bundle: b1_audio_latent size mismatch vs b1_audio_shape";
        return false;
    }

    SafetensorsWriter writer;
    writer.add_metadata("format_version", "h3_twopass_latent_v1");
    const std::vector<int64_t> bv_shape(m.b1_video_shape.begin(), m.b1_video_shape.end());
    if (!writer.add_tensor("b1_video_latent", DType::F32, bv_shape, bundle.b1_video_latent.data(), false, err)) {
        return false;
    }
    if (expected_a > 0) {
        const std::vector<int64_t> ba_shape(m.b1_audio_shape.begin(), m.b1_audio_shape.end());
        if (!writer.add_tensor("b1_audio_latent", DType::F32, ba_shape, bundle.b1_audio_latent.data(), false, err)) {
            return false;
        }
    }
    if (!add_stage_a_metadata_and_tensors(writer, bundle, /*include_stage2_control=*/true, err)) {
        return false;
    }
    return write_safetensors_atomic(writer, path, bundle.b1_video_latent.size(), err);
}

bool H3CondIO::probe_twopass_latent_bundle_meta(
    const std::string& path,
    H3TwoPassLatentMetadata& out_meta,
    std::string* err) {
    SafetensorsMmap st;
    if (!st.open(path, err)) return false;
    return parse_twopass_meta_from_mmap(st, out_meta, err);
}

bool H3CondIO::load_twopass_latent_bundle(
    const std::string& path,
    H3TwoPassLatentBundle& out_bundle,
    std::string* err) {
    out_bundle = H3TwoPassLatentBundle{};
    SafetensorsMmap st;
    if (!st.open(path, err)) return false;
    const auto& md = st.metadata();
    auto kind_it = md.find("bundle_kind");
    auto fv_it = md.find("format_version");
    const bool is_b1_delta =
        (kind_it != md.end() && kind_it->second == "h3_b1_delta_v1") ||
        (fv_it != md.end() && fv_it->second == "h3_b1_delta_v1");
    if (is_b1_delta) {
        return load_b1_latent_delta(path, out_bundle, err);
    }
    const bool is_cond_only =
        (kind_it != md.end() && kind_it->second == "h3_cond_v1") ||
        (fv_it != md.end() && fv_it->second == "h3_cond_v1");
    if (is_cond_only && !st.has("b1_video_latent")) {
        if (err) *err = "load_twopass_latent_bundle: file is Stage A condition artifact (h3_cond_v1) without b1_video_latent";
        return false;
    }

    if (!parse_twopass_meta_from_mmap(st, out_bundle.meta, err)) return false;
    if (!copy_f32_tensor_from_mmap(st, "b1_video_latent", out_bundle.b1_video_latent, true, err)) return false;
    if (!copy_f32_tensor_from_mmap(st, "b1_audio_latent", out_bundle.b1_audio_latent, false, err)) return false;
    return load_stage_a_payload_from_mmap(st, out_bundle, /*load_stage2_control=*/true, err);
}

bool H3CondIO::save_cond_artifact(
    const std::string& cond_path,
    const H3TwoPassLatentBundle& bundle,
    std::string* err) {
    if (cond_path.empty()) {
        if (err) *err = "save_cond_artifact: empty path";
        return false;
    }
    SafetensorsWriter writer;
    writer.add_metadata("format_version", "h3_twopass_latent_v1");
    writer.add_metadata("bundle_kind", "h3_cond_v1");
    if (!add_stage_a_metadata_and_tensors(writer, bundle, /*include_stage2_control=*/false, err)) {
        return false;
    }
    return write_safetensors_atomic(writer, cond_path, bundle.text_embed_bf16.size() ^ bundle.text_embed.size(), err);
}

bool H3CondIO::load_cond_artifact(
    const std::string& cond_path,
    H3TwoPassLatentBundle& out_bundle,
    std::string* err) {
    out_bundle = H3TwoPassLatentBundle{};
    SafetensorsMmap st;
    if (!st.open(cond_path, err)) return false;
    const auto& md = st.metadata();
    if (auto kind_it = md.find("bundle_kind"); kind_it != md.end() && kind_it->second == "h3_b1_delta_v1") {
        if (err) *err = "load_cond_artifact: expected h3_cond_v1 artifact, got h3_b1_delta_v1";
        return false;
    }
    if (auto fv_it = md.find("format_version"); fv_it != md.end() && fv_it->second == "h3_b1_delta_v1") {
        if (err) *err = "load_cond_artifact: expected h3_cond_v1 artifact, got h3_b1_delta_v1";
        return false;
    }
    if (!parse_twopass_meta_from_mmap(st, out_bundle.meta, err)) return false;
    if (!load_stage_a_payload_from_mmap(st, out_bundle, /*load_stage2_control=*/false, err)) return false;
    out_bundle.b1_video_latent.clear();
    out_bundle.b1_audio_latent.clear();
    out_bundle.has_stage2_control_latent = false;
    out_bundle.stage2_control_latent_shape = {1, 0, 0, 0, 0};
    out_bundle.stage2_control_latent.clear();
    return true;
}

bool H3CondIO::save_b1_latent_delta(
    const std::string& b1_path,
    const std::string& cond_ref_path,
    const H3TwoPassLatentBundle& bundle,
    std::string* err) {
    if (b1_path.empty()) {
        if (err) *err = "save_b1_latent_delta: empty b1_path";
        return false;
    }
    if (cond_ref_path.empty()) {
        if (err) *err = "save_b1_latent_delta: empty cond_ref_path";
        return false;
    }
    const auto& m = bundle.meta;
    const size_t expected_v = shape_numel(std::vector<int64_t>(m.b1_video_shape.begin(), m.b1_video_shape.end()));
    if (expected_v == 0 || bundle.b1_video_latent.size() != expected_v) {
        if (err) *err = "save_b1_latent_delta: b1_video_latent size mismatch vs b1_video_shape";
        return false;
    }
    const size_t expected_a = shape_numel(std::vector<int64_t>(m.b1_audio_shape.begin(), m.b1_audio_shape.end()));
    if (expected_a > 0 && bundle.b1_audio_latent.size() != expected_a) {
        if (err) *err = "save_b1_latent_delta: b1_audio_latent size mismatch vs b1_audio_shape";
        return false;
    }

    SafetensorsWriter writer;
    writer.add_metadata("format_version", "h3_twopass_latent_v1");
    writer.add_metadata("bundle_kind", "h3_b1_delta_v1");
    writer.add_metadata("cond_ref_path", cond_ref_path);
    writer.add_metadata("mode", m.mode);
    writer.add_metadata("width", std::to_string(m.width));
    writer.add_metadata("height", std::to_string(m.height));
    writer.add_metadata("frames", std::to_string(m.frames));
    writer.add_metadata("seed", std::to_string(m.seed));
    writer.add_metadata("steps", std::to_string(m.steps));
    writer.add_metadata("dense_steps", std::to_string(m.dense_steps));
    writer.add_metadata("denoise", format_f32_exact(m.denoise));
    writer.add_metadata("cfg", format_f32_exact(m.cfg));
    writer.add_metadata("shift_v", format_f32_exact(m.shift_v));
    writer.add_metadata("shift_a", format_f32_exact(m.shift_a));
    writer.add_metadata("spark_topk", format_f32_exact(m.spark_topk));
    writer.add_metadata("lock_audio", m.lock_audio ? "1" : "0");
    writer.add_metadata("prompt", m.prompt);
    writer.add_metadata("negative_prompt", m.negative_prompt);
    writer.add_metadata("text_tokens", std::to_string(m.text_tokens));
    writer.add_metadata("text_dim", std::to_string(m.text_dim));
    writer.add_metadata("neg_text_tokens", std::to_string(m.neg_text_tokens));
    writer.add_metadata("neg_text_dim", std::to_string(m.neg_text_dim));
    writer.add_metadata("b1_video_shape", format_shape_csv(m.b1_video_shape));
    writer.add_metadata("b1_audio_shape", format_shape_csv(m.b1_audio_shape));

    const std::vector<int64_t> bv_shape(m.b1_video_shape.begin(), m.b1_video_shape.end());
    if (!writer.add_tensor("b1_video_latent", DType::F32, bv_shape, bundle.b1_video_latent.data(), false, err)) {
        return false;
    }
    if (expected_a > 0) {
        const std::vector<int64_t> ba_shape(m.b1_audio_shape.begin(), m.b1_audio_shape.end());
        if (!writer.add_tensor("b1_audio_latent", DType::F32, ba_shape, bundle.b1_audio_latent.data(), false, err)) {
            return false;
        }
    }
    return write_safetensors_atomic(writer, b1_path, bundle.b1_video_latent.size() ^ std::hash<std::string>{}(cond_ref_path), err);
}

bool H3CondIO::load_b1_latent_delta(
    const std::string& b1_path,
    H3TwoPassLatentBundle& out_bundle,
    std::string* err) {
    out_bundle = H3TwoPassLatentBundle{};
    SafetensorsMmap st;
    if (!st.open(b1_path, err)) return false;

    H3TwoPassLatentMetadata b1_meta{};
    if (!parse_twopass_meta_from_mmap(st, b1_meta, err)) return false;
    if (b1_meta.cond_ref_path.empty()) {
        if (err) *err = "load_b1_latent_delta: missing cond_ref_path metadata in " + b1_path;
        return false;
    }

    std::vector<float> b1_video;
    std::vector<float> b1_audio;
    if (!copy_f32_tensor_from_mmap(st, "b1_video_latent", b1_video, true, err)) return false;
    if (!copy_f32_tensor_from_mmap(st, "b1_audio_latent", b1_audio, false, err)) return false;

    const std::string resolved_cond = resolve_cond_ref_path(b1_path, b1_meta.cond_ref_path);
    H3TwoPassLatentBundle cond_bundle{};
    if (!load_cond_artifact(resolved_cond, cond_bundle, err)) {
        if (err) {
            *err = "load_b1_latent_delta: failed loading cond_ref_path '" + resolved_cond + "': " + *err;
        }
        return false;
    }

    out_bundle = std::move(cond_bundle);
    out_bundle.b1_video_latent = std::move(b1_video);
    out_bundle.b1_audio_latent = std::move(b1_audio);
    out_bundle.meta.cond_ref_path = b1_meta.cond_ref_path;
    out_bundle.meta.b1_video_shape = b1_meta.b1_video_shape;
    out_bundle.meta.b1_audio_shape = b1_meta.b1_audio_shape;
    if (!b1_meta.mode.empty()) out_bundle.meta.mode = b1_meta.mode;
    if (b1_meta.width > 0) out_bundle.meta.width = b1_meta.width;
    if (b1_meta.height > 0) out_bundle.meta.height = b1_meta.height;
    if (b1_meta.frames > 0) out_bundle.meta.frames = b1_meta.frames;
    out_bundle.meta.seed = b1_meta.seed;
    out_bundle.meta.steps = b1_meta.steps;
    out_bundle.meta.dense_steps = b1_meta.dense_steps;
    out_bundle.meta.denoise = b1_meta.denoise;
    out_bundle.meta.cfg = b1_meta.cfg;
    out_bundle.meta.shift_v = b1_meta.shift_v;
    out_bundle.meta.shift_a = b1_meta.shift_a;
    out_bundle.meta.spark_topk = b1_meta.spark_topk;
    out_bundle.meta.lock_audio = b1_meta.lock_audio;
    if (!b1_meta.prompt.empty() && out_bundle.meta.prompt.empty()) out_bundle.meta.prompt = b1_meta.prompt;
    if (!b1_meta.negative_prompt.empty() && out_bundle.meta.negative_prompt.empty()) out_bundle.meta.negative_prompt = b1_meta.negative_prompt;
    return true;
}

} // namespace r9700::models::h3

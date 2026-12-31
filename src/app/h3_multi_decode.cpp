#include "app/h3_multi_decode.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#include <variant>

namespace r9700::app {
namespace {

using Clock = std::chrono::steady_clock;
using r9700::models::h3::H3LatentSegmentInfo;
using r9700::models::h3::H3LatentV2Header;
using r9700::models::h3::H3LatentV2Metadata;
using r9700::models::h3::LatentPayloadDType;
using r9700::models::h3::LatentRopeMode;
using r9700::models::h3::kLatentCompatMismatchExitCode;
using r9700::models::h3::kLatentContainerV2Magic;
using r9700::models::h3::kLatentContainerV2Version;
using r9700::models::h3::relay_audio_latents_for_video_span;
using r9700::models::h3::relay_pixel_frames_h3;

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kMaxMetaJsonBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxSafetensorsHeaderBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kStreamIoChunkBytes = 1024ULL * 1024ULL;

struct FdGuard {
    int fd = -1;
    FdGuard() = default;
    explicit FdGuard(int f) noexcept : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

bool set_fail(int code, int* out_code, std::string* err, const std::string& msg) {
    if (out_code) {
        *out_code = code;
    }
    if (err) {
        *err = msg;
    }
    return false;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset, std::string* err) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, ptr + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r == 0) {
            if (err) {
                *err = "unexpected EOF in pread at offset " + std::to_string(offset + done);
            }
            return false;
        } else if (errno == EINTR) {
            continue;
        } else {
            if (err) {
                *err = "pread failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
    }
    return true;
}

const std::array<uint32_t, 256>& crc32c_table() noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> tbl{};
        constexpr uint32_t kPoly = 0x82F63B78u;
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (kPoly ^ (c >> 1)) : (c >> 1);
            }
            tbl[i] = c;
        }
        return tbl;
    }();
    return kTable;
}

size_t payload_dtype_bytes(uint32_t dtype_u32) noexcept {
    switch (static_cast<LatentPayloadDType>(dtype_u32)) {
        case LatentPayloadDType::F32:  return 4;
        case LatentPayloadDType::BF16: return 2;
        case LatentPayloadDType::F16:  return 2;
    }
    return 0;
}

float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

void decode_raw_elements_to_f32(
    const uint8_t* src,
    size_t count,
    uint32_t dtype_u32,
    float* dst) noexcept
{
    const auto dt = static_cast<LatentPayloadDType>(dtype_u32);
    if (dt == LatentPayloadDType::F32) {
        std::memcpy(dst, src, count * sizeof(float));
        return;
    }
    if (dt == LatentPayloadDType::BF16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, sizeof(bits));
            dst[i] = bf16_to_f32(bits);
        }
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, src + i * 2, sizeof(bits));
        dst[i] = f16_to_f32(bits);
    }
}

bool pread_region_crc32c(
    int fd,
    uint64_t offset,
    uint64_t nbytes,
    uint32_t& crc,
    std::vector<uint8_t>& scratch,
    std::string* err)
{
    uint64_t remaining = nbytes;
    uint64_t cur = offset;
    while (remaining > 0) {
        const size_t step = static_cast<size_t>(std::min<uint64_t>(remaining, scratch.size()));
        if (!pread_exact(fd, scratch.data(), step, cur, err)) {
            return false;
        }
        crc = multi_decode_crc32c_update(crc, scratch.data(), step);
        cur += step;
        remaining -= step;
    }
    return true;
}

// Minimal self-contained JSON parser for XUANLAT2 metadata and legacy safetensors headers.
struct JsonVal {
    using Array = std::vector<JsonVal>;
    using Object = std::map<std::string, JsonVal>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v{nullptr};

    bool is_object() const noexcept { return std::holds_alternative<Object>(v); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(v); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_number() const noexcept { return std::holds_alternative<double>(v); }
    const Object& as_object() const { return std::get<Object>(v); }
    const Array& as_array() const { return std::get<Array>(v); }
    const std::string& as_string() const { return std::get<std::string>(v); }
    double as_number() const { return std::get<double>(v); }

    const JsonVal* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = as_object();
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool parse_val(JsonVal& out, int depth) {
        if (depth > 32) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_obj(out, depth + 1);
        if (c == '[') return parse_arr(out, depth + 1);
        if (c == '"') {
            std::string str;
            if (!parse_str(str)) return false;
            out.v = std::move(str);
            return true;
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.v = true;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.v = false;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.v = nullptr;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_num(out);
        }
        return false;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': case '\\': case '/': out.push_back(esc); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (code < 0x80u) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(JsonVal& out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string token(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        const double val = std::strtod(token.c_str(), &endp);
        if (!endp || *endp != '\0') return false;
        out.v = val;
        return true;
    }

    bool parse_arr(JsonVal& out, int depth) {
        ++pos_; // '['
        JsonVal::Array arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out.v = std::move(arr);
            return true;
        }
        for (;;) {
            JsonVal elem;
            if (!parse_val(elem, depth)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                out.v = std::move(arr);
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    bool parse_obj(JsonVal& out, int depth) {
        ++pos_; // '{'
        JsonVal::Object obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out.v = std::move(obj);
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonVal val;
            if (!parse_val(val, depth)) return false;
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                out.v = std::move(obj);
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    std::string_view s_;
    size_t pos_ = 0;
};

bool json_as_i64(const JsonVal* v, int64_t& out) {
    if (!v) return false;
    if (v->is_number()) {
        out = static_cast<int64_t>(std::llround(v->as_number()));
        return true;
    }
    if (v->is_string() && !v->as_string().empty()) {
        char* endp = nullptr;
        const long long parsed = std::strtoll(v->as_string().c_str(), &endp, 10);
        if (endp && *endp == '\0') {
            out = static_cast<int64_t>(parsed);
            return true;
        }
    }
    return false;
}

bool json_as_f64(const JsonVal* v, double& out) {
    if (!v) return false;
    if (v->is_number()) {
        out = v->as_number();
        return true;
    }
    if (v->is_string() && !v->as_string().empty()) {
        char* endp = nullptr;
        const double parsed = std::strtod(v->as_string().c_str(), &endp);
        if (endp && *endp == '\0') {
            out = parsed;
            return true;
        }
    }
    return false;
}

void parse_metadata_fields_from_json(const JsonVal& obj, H3LatentV2Metadata& meta) {
    if (!obj.is_object()) return;
    int64_t iv = 0;
    double dv = 0.0;
    if (json_as_i64(obj.find("version"), iv) && iv > 0) meta.version = static_cast<uint32_t>(iv);
    if (json_as_i64(obj.find("fps"), iv) && iv > 0) meta.fps = static_cast<uint32_t>(iv);
    if (json_as_i64(obj.find("aud_hz"), iv) && iv > 0) meta.aud_hz = static_cast<uint32_t>(iv);
    if (json_as_i64(obj.find("pixel_frames"), iv) && iv >= 0) meta.pixel_frames = static_cast<int32_t>(iv);
    if (json_as_i64(obj.find("overlap_k_lat"), iv) && iv >= 0) meta.overlap_k_lat = static_cast<int32_t>(iv);
    if (json_as_i64(obj.find("overlap_aud_lat"), iv) && iv >= 0) meta.overlap_aud_lat = static_cast<int32_t>(iv);
    if (json_as_i64(obj.find("segment_index"), iv) && iv >= 0) meta.segment_index = static_cast<uint32_t>(iv);
    if (json_as_f64(obj.find("sigma_floor"), dv)) meta.sigma_floor = static_cast<float>(dv);
    if (json_as_i64(obj.find("seed"), iv)) meta.seed = iv;
    if (const JsonVal* rm = obj.find("rope_mode")) {
        if (rm->is_string()) {
            meta.rope_mode = (rm->as_string() == "GLOBAL_CONTINUOUS" || rm->as_string() == "global_continuous")
                ? LatentRopeMode::GLOBAL_CONTINUOUS
                : LatentRopeMode::SEGMENT_LOCAL;
        } else if (json_as_i64(rm, iv)) {
            meta.rope_mode = (iv == 1) ? LatentRopeMode::GLOBAL_CONTINUOUS : LatentRopeMode::SEGMENT_LOCAL;
        }
    }
    if (const JsonVal* ps = obj.find("parent_sha256"); ps && ps->is_string()) meta.parent_sha256 = ps->as_string();
    if (const JsonVal* ph = obj.find("prompt_hash"); ph && ph->is_string()) meta.prompt_hash = ph->as_string();
    if (const JsonVal* st = obj.find("stage"); st && st->is_string()) meta.stage = st->as_string();
}

bool parse_safetensors_dtype(const std::string& dt, uint32_t& out_dtype) {
    if (dt == "F32") {
        out_dtype = static_cast<uint32_t>(LatentPayloadDType::F32);
        return true;
    }
    if (dt == "BF16") {
        out_dtype = static_cast<uint32_t>(LatentPayloadDType::BF16);
        return true;
    }
    if (dt == "F16") {
        out_dtype = static_cast<uint32_t>(LatentPayloadDType::F16);
        return true;
    }
    return false;
}

struct ParsedSafetensorDesc {
    uint32_t dtype = 0;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

bool extract_safetensor_desc(const JsonVal& root, const std::string& key, ParsedSafetensorDesc& out) {
    const JsonVal* entry = root.find(key);
    if (!entry || !entry->is_object()) return false;
    const JsonVal* dt = entry->find("dtype");
    const JsonVal* sh = entry->find("shape");
    const JsonVal* off = entry->find("data_offsets");
    if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->as_array().size() != 2) {
        return false;
    }
    if (!parse_safetensors_dtype(dt->as_string(), out.dtype)) return false;
    out.shape.clear();
    for (const auto& dim : sh->as_array()) {
        int64_t d = 0;
        if (!json_as_i64(&dim, d) || d < 0) return false;
        out.shape.push_back(d);
    }
    int64_t b = 0, e = 0;
    if (!json_as_i64(&off->as_array()[0], b) || !json_as_i64(&off->as_array()[1], e) || b < 0 || e < b) {
        return false;
    }
    out.begin = static_cast<uint64_t>(b);
    out.end = static_cast<uint64_t>(e);
    return true;
}

bool probe_v2_header(
    int fd,
    uint64_t file_size,
    const std::string& path,
    bool verify_crc32c,
    H3LatentSegmentInfo& out_info,
    int* out_exit_code,
    std::string* err)
{
    if (file_size < sizeof(H3LatentV2Header)) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "XUANLAT2 file truncated (< 128B): " + path);
    }
    H3LatentV2Header hdr{};
    std::string io_err;
    if (!pread_exact(fd, &hdr, sizeof(hdr), 0, &io_err)) {
        return set_fail(1, out_exit_code, err, "failed to read XUANLAT2 header from " + path + ": " + io_err);
    }
    if (std::memcmp(hdr.magic, kLatentContainerV2Magic, 8) != 0) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, "invalid XUANLAT2 magic: " + path);
    }
    if (hdr.version != kLatentContainerV2Version) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "unsupported XUANLAT2 version " + std::to_string(hdr.version) + " in " + path);
    }
    if (hdr.vid_c <= 0 || hdr.vid_t <= 0 || hdr.vid_h <= 0 || hdr.vid_w <= 0 || hdr.fps == 0) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "invalid video shape/fps in XUANLAT2 header: " + path);
    }
    const size_t vid_eb = payload_dtype_bytes(hdr.vid_dtype);
    const size_t aud_eb = payload_dtype_bytes(hdr.aud_dtype);
    if (vid_eb == 0 || aud_eb == 0) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "unsupported payload dtype in XUANLAT2 header: " + path);
    }

    uint64_t vid_elems = 0;
    uint64_t exp_vid_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(hdr.vid_c), static_cast<uint64_t>(hdr.vid_t), vid_elems) ||
        !checked_mul_u64(vid_elems, static_cast<uint64_t>(hdr.vid_h), vid_elems) ||
        !checked_mul_u64(vid_elems, static_cast<uint64_t>(hdr.vid_w), vid_elems) ||
        !checked_mul_u64(vid_elems, static_cast<uint64_t>(vid_eb), exp_vid_bytes) ||
        exp_vid_bytes != hdr.video_data_bytes)
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "video_data_bytes mismatch in XUANLAT2 header: " + path);
    }

    uint64_t exp_aud_bytes = 0;
    if (hdr.aud_t > 0) {
        if (hdr.aud_c <= 0 || hdr.aud_stereo_ch <= 0 || hdr.aud_hz == 0) {
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                            "invalid audio shape/aud_hz in XUANLAT2 header: " + path);
        }
        uint64_t aud_elems = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(hdr.aud_c), static_cast<uint64_t>(hdr.aud_stereo_ch), aud_elems) ||
            !checked_mul_u64(aud_elems, static_cast<uint64_t>(hdr.aud_t), aud_elems) ||
            !checked_mul_u64(aud_elems, static_cast<uint64_t>(aud_eb), exp_aud_bytes) ||
            exp_aud_bytes != hdr.audio_data_bytes)
        {
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                            "audio_data_bytes mismatch in XUANLAT2 header: " + path);
        }
    } else if (hdr.audio_data_bytes != 0) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "non-zero audio_data_bytes with aud_t == 0 in XUANLAT2 header: " + path);
    }

    uint64_t meta_end = 0, vid_end = 0, aud_end = 0;
    if (hdr.meta_json_bytes > kMaxMetaJsonBytes ||
        (hdr.meta_json_bytes > 0 && hdr.meta_json_offset < sizeof(H3LatentV2Header)) ||
        !checked_add_u64(hdr.meta_json_offset, hdr.meta_json_bytes, meta_end) || meta_end > file_size ||
        !checked_add_u64(hdr.video_data_offset, hdr.video_data_bytes, vid_end) || vid_end > file_size ||
        (hdr.audio_data_bytes > 0 &&
         (!checked_add_u64(hdr.audio_data_offset, hdr.audio_data_bytes, aud_end) || aud_end > file_size)))
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "section offset/length out of bounds in XUANLAT2 file: " + path);
    }

    H3LatentV2Metadata meta{};
    meta.version = hdr.version;
    meta.fps = hdr.fps;
    meta.aud_hz = hdr.aud_hz;
    meta.pixel_frames = (hdr.pixel_frames > 0) ? hdr.pixel_frames : relay_pixel_frames_h3(hdr.vid_t);
    meta.segment_index = hdr.segment_index;
    meta.sigma_floor = hdr.sigma_floor;
    meta.rope_mode = static_cast<LatentRopeMode>(hdr.rope_mode);

    std::string meta_json;
    if (hdr.meta_json_bytes > 0) {
        meta_json.resize(static_cast<size_t>(hdr.meta_json_bytes));
        if (!pread_exact(fd, meta_json.data(), meta_json.size(), hdr.meta_json_offset, &io_err)) {
            return set_fail(1, out_exit_code, err, "failed to read XUANLAT2 metadata from " + path + ": " + io_err);
        }
        JsonParser jp(meta_json);
        JsonVal root;
        if (!jp.parse(root) || !root.is_object()) {
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                            "malformed JSON metadata in XUANLAT2 file: " + path);
        }
        parse_metadata_fields_from_json(root, meta);
    }

    if (verify_crc32c) {
        uint32_t crc = 0xFFFFFFFFu;
        if (!meta_json.empty()) {
            crc = multi_decode_crc32c_update(crc, meta_json.data(), meta_json.size());
        }
        std::vector<uint8_t> scratch(kStreamIoChunkBytes);
        if (hdr.video_data_bytes > 0 &&
            !pread_region_crc32c(fd, hdr.video_data_offset, hdr.video_data_bytes, crc, scratch, &io_err))
        {
            return set_fail(1, out_exit_code, err, "CRC32C read error (video) in " + path + ": " + io_err);
        }
        if (hdr.audio_data_bytes > 0 &&
            !pread_region_crc32c(fd, hdr.audio_data_offset, hdr.audio_data_bytes, crc, scratch, &io_err))
        {
            return set_fail(1, out_exit_code, err, "CRC32C read error (audio) in " + path + ": " + io_err);
        }
        const uint32_t computed = multi_decode_crc32c_finalize(crc);
        if (computed != hdr.crc32c) {
            std::ostringstream oss;
            oss << "CRC32C mismatch in " << path << ": header=0x" << std::hex << hdr.crc32c
                << " computed=0x" << computed;
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }
    }

    out_info = H3LatentSegmentInfo{};
    out_info.path = path;
    out_info.is_legacy_safetensors = false;
    out_info.header = hdr;
    if (out_info.header.pixel_frames <= 0) {
        out_info.header.pixel_frames = relay_pixel_frames_h3(hdr.vid_t);
    }
    out_info.meta = std::move(meta);
    return true;
}

bool probe_legacy_safetensors(
    int fd,
    uint64_t file_size,
    const std::string& path,
    H3LatentSegmentInfo& out_info,
    int* out_exit_code,
    std::string* err)
{
    if (file_size <= 8) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "file too small to be XUANLAT2 or safetensors: " + path);
    }
    uint8_t len_le[8] = {};
    std::string io_err;
    if (!pread_exact(fd, len_le, 8, 0, &io_err)) {
        return set_fail(1, out_exit_code, err, "failed to read safetensors header length from " + path + ": " + io_err);
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) {
        hdr_len |= (static_cast<uint64_t>(len_le[i]) << (8 * i));
    }
    uint64_t data_base = 0;
    if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes ||
        !checked_add_u64(8ULL, hdr_len, data_base) || data_base > file_size)
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "invalid legacy safetensors header length in " + path);
    }

    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (!pread_exact(fd, hdr_json.data(), hdr_json.size(), 8, &io_err)) {
        return set_fail(1, out_exit_code, err, "failed to read safetensors header JSON from " + path + ": " + io_err);
    }

    JsonParser jp(hdr_json);
    JsonVal root;
    if (!jp.parse(root) || !root.is_object()) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "malformed safetensors header JSON in " + path);
    }

    ParsedSafetensorDesc vdesc{};
    if (!extract_safetensor_desc(root, "video_latent", vdesc) &&
        !extract_safetensor_desc(root, "video", vdesc))
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "legacy safetensors missing video_latent/video tensor: " + path);
    }

    int32_t vc = 0, vt = 0, vh = 0, vw = 0;
    if (vdesc.shape.size() == 5 && vdesc.shape[0] == 1) {
        vc = static_cast<int32_t>(vdesc.shape[1]);
        vt = static_cast<int32_t>(vdesc.shape[2]);
        vh = static_cast<int32_t>(vdesc.shape[3]);
        vw = static_cast<int32_t>(vdesc.shape[4]);
    } else if (vdesc.shape.size() == 4) {
        vc = static_cast<int32_t>(vdesc.shape[0]);
        vt = static_cast<int32_t>(vdesc.shape[1]);
        vh = static_cast<int32_t>(vdesc.shape[2]);
        vw = static_cast<int32_t>(vdesc.shape[3]);
    } else {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "unsupported video_latent rank in legacy safetensors: " + path);
    }
    if (vc <= 0 || vt <= 0 || vh <= 0 || vw <= 0) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "non-positive video_latent dimensions in legacy safetensors: " + path);
    }
    uint64_t vid_abs_end = 0;
    const uint64_t vid_bytes = vdesc.end - vdesc.begin;
    const size_t vid_eb = payload_dtype_bytes(vdesc.dtype);
    uint64_t exp_vid_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(vc), static_cast<uint64_t>(vt), exp_vid_bytes) ||
        !checked_mul_u64(exp_vid_bytes, static_cast<uint64_t>(vh), exp_vid_bytes) ||
        !checked_mul_u64(exp_vid_bytes, static_cast<uint64_t>(vw), exp_vid_bytes) ||
        !checked_mul_u64(exp_vid_bytes, static_cast<uint64_t>(vid_eb), exp_vid_bytes) ||
        exp_vid_bytes != vid_bytes ||
        !checked_add_u64(data_base, vdesc.end, vid_abs_end) || vid_abs_end > file_size)
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "video_latent byte bounds mismatch in legacy safetensors: " + path);
    }

    H3LatentV2Header hdr{};
    hdr.version = 1;
    hdr.fps = 24;
    hdr.aud_hz = 40;
    hdr.vid_c = vc;
    hdr.vid_t = vt;
    hdr.vid_h = vh;
    hdr.vid_w = vw;
    hdr.vid_dtype = vdesc.dtype;
    hdr.video_data_offset = data_base + vdesc.begin;
    hdr.video_data_bytes = vid_bytes;
    hdr.pixel_frames = relay_pixel_frames_h3(vt);
    hdr.aud_c = 32;
    hdr.aud_stereo_ch = 2;
    hdr.aud_t = 0;
    hdr.aud_dtype = static_cast<uint32_t>(LatentPayloadDType::F32);
    hdr.audio_data_offset = 0;
    hdr.audio_data_bytes = 0;

    ParsedSafetensorDesc adesc{};
    if (extract_safetensor_desc(root, "audio_latent", adesc) ||
        extract_safetensor_desc(root, "audio", adesc))
    {
        int32_t ac = 0, as = 0, at = 0;
        if (adesc.shape.size() == 4 && adesc.shape[0] == 1) {
            ac = static_cast<int32_t>(adesc.shape[1]);
            as = static_cast<int32_t>(adesc.shape[2]);
            at = static_cast<int32_t>(adesc.shape[3]);
        } else if (adesc.shape.size() == 3) {
            ac = static_cast<int32_t>(adesc.shape[0]);
            as = static_cast<int32_t>(adesc.shape[1]);
            at = static_cast<int32_t>(adesc.shape[2]);
        } else {
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                            "unsupported audio_latent rank in legacy safetensors: " + path);
        }
        if (at > 0) {
            const uint64_t aud_bytes = adesc.end - adesc.begin;
            const size_t aud_eb = payload_dtype_bytes(adesc.dtype);
            uint64_t exp_aud_bytes = 0;
            uint64_t aud_abs_end = 0;
            if (ac <= 0 || as <= 0 ||
                !checked_mul_u64(static_cast<uint64_t>(ac), static_cast<uint64_t>(as), exp_aud_bytes) ||
                !checked_mul_u64(exp_aud_bytes, static_cast<uint64_t>(at), exp_aud_bytes) ||
                !checked_mul_u64(exp_aud_bytes, static_cast<uint64_t>(aud_eb), exp_aud_bytes) ||
                exp_aud_bytes != aud_bytes ||
                !checked_add_u64(data_base, adesc.end, aud_abs_end) || aud_abs_end > file_size)
            {
                return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                                "audio_latent byte bounds mismatch in legacy safetensors: " + path);
            }
            hdr.aud_c = ac;
            hdr.aud_stereo_ch = as;
            hdr.aud_t = at;
            hdr.aud_dtype = adesc.dtype;
            hdr.audio_data_offset = data_base + adesc.begin;
            hdr.audio_data_bytes = aud_bytes;
        }
    }

    H3LatentV2Metadata meta{};
    meta.version = 1;
    meta.fps = hdr.fps;
    meta.aud_hz = hdr.aud_hz;
    meta.pixel_frames = hdr.pixel_frames;
    if (const JsonVal* md = root.find("__metadata__"); md && md->is_object()) {
        parse_metadata_fields_from_json(*md, meta);
        if (meta.fps > 0) hdr.fps = meta.fps;
        if (meta.aud_hz > 0) hdr.aud_hz = meta.aud_hz;
        if (meta.pixel_frames > 0) hdr.pixel_frames = meta.pixel_frames;
    }

    out_info = H3LatentSegmentInfo{};
    out_info.path = path;
    out_info.is_legacy_safetensors = true;
    out_info.header = hdr;
    out_info.meta = std::move(meta);
    return true;
}

// Reads [count] contiguous elements of dtype_u32 from fd at byte_offset into dst_f32.
bool pread_tensor_slice_f32(
    int fd,
    uint64_t byte_offset,
    size_t count,
    uint32_t dtype_u32,
    float* dst_f32,
    std::vector<uint8_t>& raw_buf,
    std::string* err)
{
    if (count == 0) return true;
    const size_t eb = payload_dtype_bytes(dtype_u32);
    if (eb == 0) {
        if (err) *err = "unsupported tensor payload dtype";
        return false;
    }
    if (static_cast<LatentPayloadDType>(dtype_u32) == LatentPayloadDType::F32) {
        return pread_exact(fd, dst_f32, count * sizeof(float), byte_offset, err);
    }
    const size_t max_elems_per_read = std::max<size_t>(1, raw_buf.size() / eb);
    size_t done = 0;
    while (done < count) {
        const size_t n = std::min(count - done, max_elems_per_read);
        const size_t bytes = n * eb;
        if (!pread_exact(fd, raw_buf.data(), bytes, byte_offset + static_cast<uint64_t>(done) * eb, err)) {
            return false;
        }
        decode_raw_elements_to_f32(raw_buf.data(), n, dtype_u32, dst_f32 + done);
        done += n;
    }
    return true;
}

} // namespace

uint32_t multi_decode_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    const auto& tbl = crc32c_table();
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t c = crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ bytes[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

uint32_t multi_decode_crc32c_finalize(uint32_t crc) noexcept {
    return ~crc;
}

uint32_t multi_decode_crc32c(const void* data, size_t len) noexcept {
    return multi_decode_crc32c_finalize(multi_decode_crc32c_update(0xFFFFFFFFu, data, len));
}

std::vector<float> multi_decode_cosine_sq_weights(int32_t k_len) {
    std::vector<float> w;
    if (k_len <= 0) {
        return w;
    }
    w.resize(static_cast<size_t>(k_len));
    for (int32_t i = 0; i < k_len; ++i) {
        const double theta = (kPi * (static_cast<double>(i) + 0.5)) / (2.0 * static_cast<double>(k_len));
        const double s = std::sin(theta);
        w[static_cast<size_t>(i)] = static_cast<float>(s * s);
    }
    return w;
}

bool probe_latent_segment_pread(
    const std::string& path,
    H3LatentSegmentInfo& out_info,
    bool verify_crc32c,
    int* out_exit_code,
    std::string* err)
{
    if (out_exit_code) {
        *out_exit_code = 0;
    }
    if (path.empty()) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, "empty latent segment path");
    }
    FdGuard fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        return set_fail(1, out_exit_code, err,
                        "failed to open latent segment '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                        "invalid or unreadable regular latent file: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    char magic[8] = {};
    std::string io_err;
    if (!pread_exact(fd.fd, magic, 8, 0, &io_err)) {
        return set_fail(1, out_exit_code, err, "failed to read magic from " + path + ": " + io_err);
    }
    if (std::memcmp(magic, kLatentContainerV2Magic, 8) == 0) {
        return probe_v2_header(fd.fd, file_size, path, verify_crc32c, out_info, out_exit_code, err);
    }
    return probe_legacy_safetensors(fd.fd, file_size, path, out_info, out_exit_code, err);
}

bool stitch_latent_segments_pread(
    const std::vector<std::string>& segment_paths,
    bool verify_crc32c,
    std::vector<float>& out_video_cthw_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_audio_cst_f32,
    std::array<int32_t, 3>& out_aud_shape,
    uint32_t& out_fps,
    uint32_t& out_aud_hz,
    int* out_exit_code,
    std::string* err)
{
    if (out_exit_code) {
        *out_exit_code = 0;
    }
    out_video_cthw_f32.clear();
    out_audio_cst_f32.clear();
    out_vid_shape = {0, 0, 0, 0};
    out_aud_shape = {0, 0, 0};
    out_fps = 24;
    out_aud_hz = 40;

    if (segment_paths.empty()) {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, "no latent segment paths supplied");
    }

    std::vector<H3LatentSegmentInfo> infos(segment_paths.size());
    for (size_t i = 0; i < segment_paths.size(); ++i) {
        int code = 0;
        if (!probe_latent_segment_pread(segment_paths[i], infos[i], verify_crc32c, &code, err)) {
            if (out_exit_code) *out_exit_code = (code != 0) ? code : 1;
            return false;
        }
    }

    const auto& ref = infos[0].header;
    const int32_t vid_c = ref.vid_c;
    const int32_t vid_h = ref.vid_h;
    const int32_t vid_w = ref.vid_w;
    const uint32_t fps = ref.fps;
    const bool has_audio = (ref.aud_t > 0);
    const int32_t aud_c = has_audio ? ref.aud_c : 0;
    const int32_t aud_s = has_audio ? ref.aud_stereo_ch : 0;
    const uint32_t aud_hz = ref.aud_hz;

    std::vector<int32_t> ov_vid(infos.size(), 0);
    std::vector<int32_t> ov_aud(infos.size(), 0);

    int64_t total_vid_t = ref.vid_t;
    int64_t total_aud_t = has_audio ? ref.aud_t : 0;

    for (size_t i = 1; i < infos.size(); ++i) {
        const auto& h = infos[i].header;
        const auto& m = infos[i].meta;
        if (h.vid_c != vid_c || h.vid_h != vid_h || h.vid_w != vid_w) {
            std::ostringstream oss;
            oss << "segment[" << i << "] (" << infos[i].path << ") video shape [" << h.vid_c << "," << h.vid_h
                << "," << h.vid_w << "] mismatches segment[0] [" << vid_c << "," << vid_h << "," << vid_w << "]";
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }
        if (h.fps != fps) {
            std::ostringstream oss;
            oss << "segment[" << i << "] (" << infos[i].path << ") fps=" << h.fps
                << " mismatches segment[0] fps=" << fps;
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }
        if (h.aud_hz != aud_hz) {
            std::ostringstream oss;
            oss << "segment[" << i << "] (" << infos[i].path << ") aud_hz=" << h.aud_hz
                << " mismatches segment[0] aud_hz=" << aud_hz;
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }
        const bool seg_has_audio = (h.aud_t > 0);
        if (seg_has_audio != has_audio) {
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err,
                            "segment[" + std::to_string(i) + "] audio presence mismatch with segment[0]");
        }
        if (has_audio && (h.aud_c != aud_c || h.aud_stereo_ch != aud_s || h.aud_hz != aud_hz)) {
            std::ostringstream oss;
            oss << "segment[" << i << "] (" << infos[i].path << ") audio spec [C=" << h.aud_c
                << ",S=" << h.aud_stereo_ch << ",Hz=" << h.aud_hz << "] mismatches segment[0] [C=" << aud_c
                << ",S=" << aud_s << ",Hz=" << aud_hz << "]";
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }

        const int32_t k_ov = m.overlap_k_lat;
        if (k_ov < 0 || k_ov >= h.vid_t || k_ov > total_vid_t) {
            std::ostringstream oss;
            oss << "segment[" << i << "] invalid overlap_k_lat=" << k_ov
                << " (seg_vid_t=" << h.vid_t << ", prev_total_vid_t=" << total_vid_t << ")";
            return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
        }
        ov_vid[i] = k_ov;
        total_vid_t += static_cast<int64_t>(h.vid_t - k_ov);

        if (has_audio) {
            int32_t a_ov = m.overlap_aud_lat;
            if (a_ov == 0 && k_ov > 0) {
                a_ov = relay_audio_latents_for_video_span(k_ov, fps, aud_hz);
            }
            if (a_ov < 0 || a_ov >= h.aud_t || a_ov > total_aud_t) {
                std::ostringstream oss;
                oss << "segment[" << i << "] invalid overlap_aud_lat=" << a_ov
                    << " (seg_aud_t=" << h.aud_t << ", prev_total_aud_t=" << total_aud_t << ")";
                return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, oss.str());
            }
            ov_aud[i] = a_ov;
            total_aud_t += static_cast<int64_t>(h.aud_t - a_ov);
        }
    }

    if (total_vid_t <= 0 || total_vid_t > std::numeric_limits<int32_t>::max() ||
        total_aud_t > std::numeric_limits<int32_t>::max())
    {
        return set_fail(kLatentCompatMismatchExitCode, out_exit_code, err, "stitched timeline length overflow");
    }

    const size_t hw = static_cast<size_t>(vid_h) * static_cast<size_t>(vid_w);
    const size_t total_vt = static_cast<size_t>(total_vid_t);
    const size_t total_at = static_cast<size_t>(total_aud_t);

    uint64_t total_vid_elems = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(vid_c), static_cast<uint64_t>(total_vt), total_vid_elems) ||
        !checked_mul_u64(total_vid_elems, static_cast<uint64_t>(hw), total_vid_elems))
    {
        return set_fail(1, out_exit_code, err, "video stitched buffer size overflow");
    }
    out_video_cthw_f32.assign(static_cast<size_t>(total_vid_elems), 0.0f);

    if (has_audio && total_at > 0) {
        uint64_t total_aud_elems = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(aud_c), static_cast<uint64_t>(aud_s), total_aud_elems) ||
            !checked_mul_u64(total_aud_elems, static_cast<uint64_t>(total_at), total_aud_elems))
        {
            return set_fail(1, out_exit_code, err, "audio stitched buffer size overflow");
        }
        out_audio_cst_f32.assign(static_cast<size_t>(total_aud_elems), 0.0f);
    }

    std::vector<uint8_t> raw_io_buf(kStreamIoChunkBytes);
    std::vector<float> frame_tmp(hw);
    std::vector<float> aud_ov_tmp;

    size_t dst_vt = 0;
    size_t dst_at = 0;

    for (size_t i = 0; i < infos.size(); ++i) {
        const auto& h = infos[i].header;
        FdGuard fd(::open(infos[i].path.c_str(), O_RDONLY));
        if (fd.fd < 0) {
            return set_fail(1, out_exit_code, err,
                            "failed to reopen latent segment '" + infos[i].path + "': " + std::strerror(errno));
        }

        const size_t seg_vt = static_cast<size_t>(h.vid_t);
        const size_t vid_eb = payload_dtype_bytes(h.vid_dtype);
        const size_t k_ov = static_cast<size_t>(ov_vid[i]);
        const std::vector<float> w_vid = multi_decode_cosine_sq_weights(ov_vid[i]);

        std::string io_err;
        for (int32_t c = 0; c < vid_c; ++c) {
            const uint64_t src_chan_base =
                h.video_data_offset + static_cast<uint64_t>(c) * seg_vt * hw * vid_eb;
            float* dst_chan = out_video_cthw_f32.data() + static_cast<size_t>(c) * total_vt * hw;

            // Blend overlapping prefix frames in-place with cosine-squared crossfade.
            for (size_t k = 0; k < k_ov; ++k) {
                const uint64_t frame_off = src_chan_base + static_cast<uint64_t>(k) * hw * vid_eb;
                if (!pread_tensor_slice_f32(fd.fd, frame_off, hw, h.vid_dtype, frame_tmp.data(), raw_io_buf, &io_err)) {
                    return set_fail(1, out_exit_code, err,
                                    "video overlap read failed in " + infos[i].path + ": " + io_err);
                }
                float* dst_frame = dst_chan + (dst_vt - k_ov + k) * hw;
                const float alpha = w_vid[k];
                const float one_minus_alpha = 1.0f - alpha;
                for (size_t s = 0; s < hw; ++s) {
                    dst_frame[s] = one_minus_alpha * dst_frame[s] + alpha * frame_tmp[s];
                }
            }

            // Stream-copy non-overlapping tail frames directly into stitched timeline.
            const size_t new_vt = seg_vt - k_ov;
            if (new_vt > 0) {
                const uint64_t tail_off = src_chan_base + static_cast<uint64_t>(k_ov) * hw * vid_eb;
                float* dst_tail = dst_chan + dst_vt * hw;
                if (!pread_tensor_slice_f32(fd.fd, tail_off, new_vt * hw, h.vid_dtype, dst_tail, raw_io_buf, &io_err)) {
                    return set_fail(1, out_exit_code, err,
                                    "video tail read failed in " + infos[i].path + ": " + io_err);
                }
            }
        }
        dst_vt += (seg_vt - k_ov);

        if (has_audio && h.aud_t > 0) {
            const size_t seg_at = static_cast<size_t>(h.aud_t);
            const size_t aud_eb = payload_dtype_bytes(h.aud_dtype);
            const size_t a_ov = static_cast<size_t>(ov_aud[i]);
            const std::vector<float> w_aud = multi_decode_cosine_sq_weights(ov_aud[i]);
            if (aud_ov_tmp.size() < a_ov) {
                aud_ov_tmp.resize(a_ov);
            }
            const size_t num_planes = static_cast<size_t>(aud_c) * static_cast<size_t>(aud_s);
            for (size_t p = 0; p < num_planes; ++p) {
                const uint64_t src_plane_base =
                    h.audio_data_offset + static_cast<uint64_t>(p) * seg_at * aud_eb;
                float* dst_plane = out_audio_cst_f32.data() + p * total_at;

                if (a_ov > 0) {
                    if (!pread_tensor_slice_f32(fd.fd, src_plane_base, a_ov, h.aud_dtype,
                                                aud_ov_tmp.data(), raw_io_buf, &io_err))
                    {
                        return set_fail(1, out_exit_code, err,
                                        "audio overlap read failed in " + infos[i].path + ": " + io_err);
                    }
                    float* dst_ov = dst_plane + (dst_at - a_ov);
                    for (size_t k = 0; k < a_ov; ++k) {
                        const float alpha = w_aud[k];
                        dst_ov[k] = (1.0f - alpha) * dst_ov[k] + alpha * aud_ov_tmp[k];
                    }
                }

                const size_t new_at = seg_at - a_ov;
                if (new_at > 0) {
                    const uint64_t tail_off = src_plane_base + static_cast<uint64_t>(a_ov) * aud_eb;
                    if (!pread_tensor_slice_f32(fd.fd, tail_off, new_at, h.aud_dtype,
                                                dst_plane + dst_at, raw_io_buf, &io_err))
                    {
                        return set_fail(1, out_exit_code, err,
                                        "audio tail read failed in " + infos[i].path + ": " + io_err);
                    }
                }
            }
            dst_at += (seg_at - a_ov);
        }
    }

    out_vid_shape = {vid_c, static_cast<int32_t>(total_vid_t), vid_h, vid_w};
    out_aud_shape = {aud_c, aud_s, static_cast<int32_t>(total_aud_t)};
    out_fps = fps;
    out_aud_hz = aud_hz;
    return true;
}

int execute_multi_segment_decode(
    const MultiDecodeRequest& req,
    const MultiDecodeHooks& hooks,
    MultiDecodeResult* out_result)
{
    const auto t0 = Clock::now();
    MultiDecodeResult res{};

    auto finish_with = [&](int exit_code, const std::string& error_msg) -> int {
        res.exit_code = exit_code;
        res.error = error_msg;
        if (hooks.query_peak_vram_mib) {
            res.peak_vram_mib = hooks.query_peak_vram_mib();
        }
        if (hooks.query_vmm_post_free_mib) {
            res.vmm_post_free_mib = hooks.query_vmm_post_free_mib();
        }
        res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (out_result) {
            *out_result = res;
        }
        return exit_code;
    };

    if (req.segment_paths.empty()) {
        return finish_with(kLatentCompatMismatchExitCode, "multi_decode: segment_paths is empty");
    }
    if (!hooks.decode_video_chunk) {
        return finish_with(1, "multi_decode: hooks.decode_video_chunk callback is required");
    }

    // 1. Streaming pread validation + CRC32C check + cosine-squared overlap stitching.
    std::vector<float> stitched_video;
    std::array<int32_t, 4> vid_shape{0, 0, 0, 0};
    std::vector<float> stitched_audio;
    std::array<int32_t, 3> aud_shape{0, 0, 0};
    uint32_t seg_fps = 24;
    uint32_t aud_hz = 40;
    int stitch_code = 0;
    std::string err;

    if (!stitch_latent_segments_pread(
            req.segment_paths,
            req.verify_crc32c,
            stitched_video,
            vid_shape,
            stitched_audio,
            aud_shape,
            seg_fps,
            aud_hz,
            &stitch_code,
            &err))
    {
        return finish_with((stitch_code != 0) ? stitch_code : 1, err);
    }

    const int32_t vid_c = vid_shape[0];
    const int32_t total_vid_t = vid_shape[1];
    const int32_t vid_h = vid_shape[2];
    const int32_t vid_w = vid_shape[3];
    const int32_t aud_c = aud_shape[0];
    const int32_t aud_s = aud_shape[1];
    const int32_t total_aud_t = aud_shape[2];
    const uint32_t fps = (req.fps_override > 0) ? req.fps_override : seg_fps;
    const int32_t total_pixel_frames = relay_pixel_frames_h3(total_vid_t);

    res.segments_merged = static_cast<int32_t>(req.segment_paths.size());
    res.total_vid_latents = total_vid_t;
    res.total_aud_latents = total_aud_t;
    res.total_pixel_frames = total_pixel_frames;

    // Compute exact audio-video duration drift on the MiniMax-H3 {1,4,4,4,4} period-5 timeline.
    const double video_span_ms =
        (fps > 0 && total_pixel_frames > 0)
            ? (1000.0 * static_cast<double>(total_pixel_frames) / static_cast<double>(fps))
            : 0.0;
    if (total_aud_t > 0 && aud_hz > 0) {
        const double audio_span_ms = 1000.0 * static_cast<double>(total_aud_t) / static_cast<double>(aud_hz);
        res.av_drift_ms = std::abs(audio_span_ms - video_span_ms);
        if (req.max_av_drift_ms >= 0.0 && res.av_drift_ms > req.max_av_drift_ms) {
            std::ostringstream oss;
            oss << "multi_decode: latent audio-video duration drift " << res.av_drift_ms
                << " ms exceeds gate " << req.max_av_drift_ms << " ms (video=" << video_span_ms
                << " ms, audio=" << audio_span_ms << " ms)";
            return finish_with(kLatentCompatMismatchExitCode, oss.str());
        }
    } else {
        res.av_drift_ms = 0.0;
    }

    // 2. Enforce strict temporal chunk upper bound (<= 17 latent frames) to lock VRAM < 15.0 GiB.
    const int32_t req_chunk = (req.temporal_chunk_latents <= 0)
        ? kMultiDecodeMaxTemporalChunkLatents
        : req.temporal_chunk_latents;
    const int32_t chunk_limit = std::clamp(req_chunk, 1, kMultiDecodeMaxTemporalChunkLatents);

    // 3. Optional AudioVAE decode prior to opening the streaming MP4 muxer session.
    MultiDecodeAudioPcm audio_pcm{};
    const MultiDecodeAudioPcm* audio_pcm_ptr = nullptr;
    if (total_aud_t > 0 && hooks.decode_audio_vae) {
        MultiDecodeAudioInput ain{};
        ain.audio_cst_f32 = stitched_audio.data();
        ain.channels = aud_c;
        ain.stereo_ch = aud_s;
        ain.total_aud_t = total_aud_t;
        ain.aud_hz = aud_hz;
        ain.target_pixel_frames = total_pixel_frames;
        ain.fps = fps;
        if (!hooks.decode_audio_vae(ain, audio_pcm, &err)) {
            return finish_with(1, err.empty() ? "multi_decode: decode_audio_vae failed" : err);
        }
        if (audio_pcm.samples_per_channel > 0 && audio_pcm.sample_rate > 0) {
            const double pcm_ms = 1000.0 * static_cast<double>(audio_pcm.samples_per_channel) /
                                  static_cast<double>(audio_pcm.sample_rate);
            res.av_drift_ms = std::abs(pcm_ms - video_span_ms);
            if (req.max_av_drift_ms >= 0.0 && res.av_drift_ms > req.max_av_drift_ms) {
                std::ostringstream oss;
                oss << "multi_decode: decoded PCM audio-video drift " << res.av_drift_ms
                    << " ms exceeds gate " << req.max_av_drift_ms << " ms (video=" << video_span_ms
                    << " ms, pcm=" << pcm_ms << " ms)";
                return finish_with(1, oss.str());
            }
        }
        audio_pcm_ptr = &audio_pcm;
    }

    // 4. Open single shared VideoVAE + StreamingMp4Muxer Stage D session (zero per-chunk teardown/re-stage).
    const int32_t eff_max_chunk = std::min(chunk_limit, std::max<int32_t>(1, total_vid_t));
    bool session_open = false;
    if (hooks.begin_session) {
        if (!hooks.begin_session(
                req, vid_c, vid_h, vid_w, total_vid_t, total_pixel_frames, fps,
                eff_max_chunk, audio_pcm_ptr, &err))
        {
            if (hooks.abort_session) hooks.abort_session();
            return finish_with(1, err.empty() ? "multi_decode: begin_session failed" : err);
        }
        session_open = true;
    }

    // 5. Stream stitched video latents through Causal Temporal Tiling chunks (<= 17 latents each).
    const size_t hw = static_cast<size_t>(vid_h) * static_cast<size_t>(vid_w);
    const size_t total_vt = static_cast<size_t>(total_vid_t);
    std::vector<float> chunk_buf;
    if (total_vid_t > eff_max_chunk) {
        chunk_buf.reserve(static_cast<size_t>(vid_c) * static_cast<size_t>(eff_max_chunk) * hw);
    }

    int32_t covered_t = 0;
    int32_t emitted_px = 0;
    int32_t chunk_idx = 0;

    while (covered_t < total_vid_t) {
        const bool is_first = (chunk_idx == 0);
        int32_t t_start = 0;
        int32_t t_end = 0;
        int32_t emit_px = 0;

        if (is_first) {
            t_start = 0;
            t_end = std::min(chunk_limit, total_vid_t);
            emit_px = relay_pixel_frames_h3(t_end);
        } else {
            const int32_t causal_ctx = (chunk_limit >= 2 && covered_t >= 1) ? 1 : 0;
            t_start = covered_t - causal_ctx;
            t_end = std::min(t_start + chunk_limit, total_vid_t);
            emit_px = relay_pixel_frames_h3(t_end) - relay_pixel_frames_h3(covered_t);
        }

        const int32_t chunk_t = t_end - t_start;
        const bool is_last = (t_end >= total_vid_t);

        // Pack contiguous [C_v, chunk_t, H_lat, W_lat] slice for VideoVAE GPU chunk decode
        // (zero-copy pass-through when a single chunk covers the entire stitched timeline).
        const float* chunk_ptr = nullptr;
        if (t_start == 0 && t_end == total_vid_t) {
            chunk_ptr = stitched_video.data();
        } else {
            chunk_buf.resize(static_cast<size_t>(vid_c) * static_cast<size_t>(chunk_t) * hw);
            for (int32_t c = 0; c < vid_c; ++c) {
                const float* src_c = stitched_video.data() +
                                     (static_cast<size_t>(c) * total_vt + static_cast<size_t>(t_start)) * hw;
                float* dst_c = chunk_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(chunk_t) * hw;
                std::memcpy(dst_c, src_c, static_cast<size_t>(chunk_t) * hw * sizeof(float));
            }
            chunk_ptr = chunk_buf.data();
        }

        MultiDecodeVideoChunk chunk{};
        chunk.video_cthw_f32 = chunk_ptr;
        chunk.channels = vid_c;
        chunk.chunk_t = chunk_t;
        chunk.height = vid_h;
        chunk.width = vid_w;
        chunk.global_t_start = t_start;
        chunk.emit_pixel_start = emitted_px;
        chunk.emit_pixel_count = emit_px;
        chunk.is_first_chunk = is_first;
        chunk.is_last_chunk = is_last;

        if (!hooks.decode_video_chunk(chunk, &err)) {
            if (session_open && hooks.abort_session) hooks.abort_session();
            return finish_with(1, err.empty() ? "multi_decode: decode_video_chunk failed" : err);
        }

        covered_t = t_end;
        emitted_px += emit_px;
        ++chunk_idx;
        res.chunks_decoded = chunk_idx;
    }

    if (emitted_px != total_pixel_frames) {
        if (session_open && hooks.abort_session) hooks.abort_session();
        return finish_with(
            1,
            "multi_decode: emitted pixel frames " + std::to_string(emitted_px) +
            " != expected " + std::to_string(total_pixel_frames));
    }

    // 6. Finalize single shared Stage D MP4 muxer & VMM release.
    if (hooks.finish_session) {
        const bool ok = hooks.finish_session(&err);
        session_open = false;
        if (!ok) {
            if (hooks.abort_session) hooks.abort_session();
            return finish_with(1, err.empty() ? "multi_decode: finish_session failed" : err);
        }
    }

    return finish_with(0, "");
}

} // namespace r9700::app

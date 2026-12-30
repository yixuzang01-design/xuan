#include "models/h3/h3_latent_relay.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace r9700::models::h3 {

namespace {

constexpr size_t kStreamChunkBytes = 64 * 1024; // 64 KiB bounded I/O chunk
constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxMetaJsonBytes = 16ULL * 1024ULL * 1024ULL;
constexpr double kPi = 3.14159265358979323846264338327950288;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

inline size_t payload_dtype_bytes(LatentPayloadDType dt) noexcept {
    switch (dt) {
        case LatentPayloadDType::F32:  return 4;
        case LatentPayloadDType::BF16: return 2;
        case LatentPayloadDType::F16:  return 2;
    }
    return 0;
}

inline bool is_valid_payload_dtype(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(LatentPayloadDType::F16);
}

inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool shape4_numel(const std::array<int32_t, 4>& sh, uint64_t& out) noexcept {
    out = 1;
    for (int i = 0; i < 4; ++i) {
        if (sh[i] <= 0) return false;
        if (!safe_mul_u64(out, static_cast<uint64_t>(sh[i]), out)) return false;
    }
    return true;
}

inline bool shape3_numel(const std::array<int32_t, 3>& sh, uint64_t& out) noexcept {
    out = 1;
    for (int i = 0; i < 3; ++i) {
        if (sh[i] <= 0) return false;
        if (!safe_mul_u64(out, static_cast<uint64_t>(sh[i]), out)) return false;
    }
    return true;
}

// ============================================================================
// POSIX pread/pwrite RAII wrapper (strictly no mmap)
// ============================================================================

struct ScopedFd {
    int fd = -1;
    ScopedFd() = default;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() { close_now(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void close_now() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset, std::string* err) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return fail(err, std::string("pread failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            return fail(err, "Unexpected EOF during pread");
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, size_t nbytes, uint64_t offset, std::string* err) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return fail(err, std::string("pwrite failed: ") + std::strerror(errno));
        }
        if (w == 0) {
            return fail(err, "Short write (0 bytes) during pwrite");
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

// ============================================================================
// Castagnoli CRC32C (0x82F63B78 reflected)
// ============================================================================

class Crc32c {
public:
    Crc32c() = default;

    void update(const void* data, size_t len) noexcept {
        static const auto table = make_table();
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint32_t c = state_;
        for (size_t i = 0; i < len; ++i) {
            c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
        }
        state_ = c;
    }

    uint32_t finalize() const noexcept {
        return state_ ^ 0xFFFFFFFFu;
    }

private:
    static std::array<uint32_t, 256> make_table() noexcept {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }

    uint32_t state_ = 0xFFFFFFFFu;
};

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (streaming)
// ============================================================================

class Sha256 {
public:
    Sha256() = default;

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            while (i < len && buf_len_ < 64) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    std::string finalize_hex() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(buf_);
        buf_len_ = 0;

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = h_[i];
            for (int n = 0; n < 8; ++n) {
                out[i * 8 + n] = kHex[(v >> ((7 - n) * 4)) & 0xFu];
            }
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

// ============================================================================
// Exact IEEE 754 F32 <-> BF16 / F16 conversions (pure C++20)
// ============================================================================

inline uint16_t f32_to_bf16(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint16_t f32_to_f16(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits >= 0x47800000u) {
        if (abs_bits > 0x7F800000u) {
            const uint32_t mant = (bits >> 13) & 0x03FFu;
            return static_cast<uint16_t>(sign | 0x7C00u | (mant ? mant : 0x0200u));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = abs_bits >> 23;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 113u - exp; // in [1, 11]
        const uint32_t half_mant = mant >> (shift + 13u);
        const uint32_t rem_mask = (1u << (shift + 13u)) - 1u;
        const uint32_t rem = mant & rem_mask;
        const uint32_t half_bit = 1u << (shift + 12u);
        const uint32_t round_up = (rem > half_bit || (rem == half_bit && (half_mant & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + round_up));
    }
    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = (abs_bits >> 13) & 0x03FFu;
    const uint32_t rem = abs_bits & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | ((exp | mant) + round_up));
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

void encode_f32_chunk(const float* src, size_t n, LatentPayloadDType dt, uint8_t* dst) noexcept {
    switch (dt) {
        case LatentPayloadDType::F32:
            std::memcpy(dst, src, n * sizeof(float));
            break;
        case LatentPayloadDType::BF16: {
            uint16_t* out = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(src[i]);
            break;
        }
        case LatentPayloadDType::F16: {
            uint16_t* out = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16(src[i]);
            break;
        }
    }
}

void decode_chunk_to_f32(const uint8_t* src, size_t n, LatentPayloadDType dt, float* dst) noexcept {
    switch (dt) {
        case LatentPayloadDType::F32:
            std::memcpy(dst, src, n * sizeof(float));
            break;
        case LatentPayloadDType::BF16: {
            const uint16_t* in = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(in[i]);
            break;
        }
        case LatentPayloadDType::F16: {
            const uint16_t* in = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(in[i]);
            break;
        }
    }
}

// ============================================================================
// Minimal JSON serializer & parser (for v2 metadata + safetensors header)
// ============================================================================

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string serialize_v2_metadata_json(const H3LatentV2Metadata& m) {
    std::ostringstream os;
    os << "{"
       << "\"version\":" << m.version
       << ",\"fps\":" << m.fps
       << ",\"aud_hz\":" << m.aud_hz
       << ",\"pixel_frames\":" << m.pixel_frames
       << ",\"overlap_k_lat\":" << m.overlap_k_lat
       << ",\"overlap_aud_lat\":" << m.overlap_aud_lat
       << ",\"segment_index\":" << m.segment_index
       << ",\"sigma_floor\":" << m.sigma_floor
       << ",\"rope_mode\":\"" << (m.rope_mode == LatentRopeMode::GLOBAL_CONTINUOUS ? "global_continuous" : "segment_local") << "\""
       << ",\"parent_sha256\":\"" << json_escape(m.parent_sha256) << "\""
       << ",\"prompt_hash\":\"" << json_escape(m.prompt_hash) << "\""
       << ",\"seed\":" << m.seed
       << ",\"stage\":\"" << json_escape(m.stage) << "\""
       << "}";
    return os.str();
}

struct MiniJsonParser {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
            ++pos;
        }
    }

    char peek() {
        skip_ws();
        return pos < len ? s[pos] : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (pos < len && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > len) return false;
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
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

    bool parse_number_token(std::string& tok) {
        skip_ws();
        const size_t start = pos;
        if (pos < len && (s[pos] == '-' || s[pos] == '+')) ++pos;
        bool has_digit = false;
        while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; has_digit = true; }
        if (pos < len && s[pos] == '.') {
            ++pos;
            while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; has_digit = true; }
        }
        if (pos < len && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < len && (s[pos] == '-' || s[pos] == '+')) ++pos;
            bool exp_digit = false;
            while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; exp_digit = true; }
            if (!exp_digit) return false;
        }
        if (!has_digit) return false;
        tok.assign(s + start, pos - start);
        return true;
    }

    bool parse_i64(int64_t& out) {
        std::string tok;
        if (!parse_number_token(tok)) return false;
        char* endp = nullptr;
        errno = 0;
        long long v = std::strtoll(tok.c_str(), &endp, 10);
        if (errno != 0 || !endp || *endp != '\0') return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    bool parse_u64(uint64_t& out) {
        std::string tok;
        if (!parse_number_token(tok)) return false;
        if (!tok.empty() && tok[0] == '-') return false;
        char* endp = nullptr;
        errno = 0;
        unsigned long long v = std::strtoull(tok.c_str(), &endp, 10);
        if (errno != 0 || !endp || *endp != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    }

    bool parse_f32(float& out) {
        std::string tok;
        if (!parse_number_token(tok)) return false;
        char* endp = nullptr;
        errno = 0;
        float v = std::strtof(tok.c_str(), &endp);
        if (errno != 0 || !endp || *endp != '\0') return false;
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 64) return false;
        const char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { pos += 4; return true; }
        std::string num;
        return parse_number_token(num);
    }
};

bool parse_v2_metadata_json(std::string_view json, H3LatentV2Metadata& out, std::string* err) {
    MiniJsonParser p{json.data(), json.size(), 0};
    if (!p.consume('{')) return fail(err, "v2 metadata JSON must start with '{'");
    if (p.consume('}')) return true;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) {
            return fail(err, "Malformed key in v2 metadata JSON");
        }
        if (key == "version") {
            uint64_t v = 0;
            if (!p.parse_u64(v)) return fail(err, "Invalid version in v2 metadata JSON");
            out.version = static_cast<uint32_t>(v);
        } else if (key == "fps") {
            uint64_t v = 0;
            if (!p.parse_u64(v)) return fail(err, "Invalid fps in v2 metadata JSON");
            out.fps = static_cast<uint32_t>(v);
        } else if (key == "aud_hz") {
            uint64_t v = 0;
            if (!p.parse_u64(v)) return fail(err, "Invalid aud_hz in v2 metadata JSON");
            out.aud_hz = static_cast<uint32_t>(v);
        } else if (key == "pixel_frames") {
            int64_t v = 0;
            if (!p.parse_i64(v)) return fail(err, "Invalid pixel_frames in v2 metadata JSON");
            out.pixel_frames = static_cast<int32_t>(v);
        } else if (key == "overlap_k_lat") {
            int64_t v = 0;
            if (!p.parse_i64(v)) return fail(err, "Invalid overlap_k_lat in v2 metadata JSON");
            out.overlap_k_lat = static_cast<int32_t>(v);
        } else if (key == "overlap_aud_lat") {
            int64_t v = 0;
            if (!p.parse_i64(v)) return fail(err, "Invalid overlap_aud_lat in v2 metadata JSON");
            out.overlap_aud_lat = static_cast<int32_t>(v);
        } else if (key == "segment_index") {
            uint64_t v = 0;
            if (!p.parse_u64(v)) return fail(err, "Invalid segment_index in v2 metadata JSON");
            out.segment_index = static_cast<uint32_t>(v);
        } else if (key == "sigma_floor") {
            float v = 0.0f;
            if (!p.parse_f32(v)) return fail(err, "Invalid sigma_floor in v2 metadata JSON");
            out.sigma_floor = v;
        } else if (key == "rope_mode") {
            if (p.peek() == '"') {
                std::string s;
                if (!p.parse_string(s)) return fail(err, "Invalid rope_mode string");
                out.rope_mode = (s == "global_continuous" || s == "GLOBAL_CONTINUOUS")
                    ? LatentRopeMode::GLOBAL_CONTINUOUS
                    : LatentRopeMode::SEGMENT_LOCAL;
            } else {
                uint64_t v = 0;
                if (!p.parse_u64(v)) return fail(err, "Invalid rope_mode int");
                out.rope_mode = (v == 1u) ? LatentRopeMode::GLOBAL_CONTINUOUS : LatentRopeMode::SEGMENT_LOCAL;
            }
        } else if (key == "parent_sha256") {
            if (!p.parse_string(out.parent_sha256)) return fail(err, "Invalid parent_sha256");
        } else if (key == "prompt_hash") {
            if (!p.parse_string(out.prompt_hash)) return fail(err, "Invalid prompt_hash");
        } else if (key == "seed") {
            if (!p.parse_i64(out.seed)) return fail(err, "Invalid seed");
        } else if (key == "stage") {
            if (!p.parse_string(out.stage)) return fail(err, "Invalid stage");
        } else {
            if (!p.skip_value()) return fail(err, "Malformed value in v2 metadata JSON");
        }
        if (p.consume(',')) continue;
        if (p.consume('}')) return true;
        return fail(err, "Expected ',' or '}' in v2 metadata JSON");
    }
}

struct ParsedSafetensorEntry {
    LatentPayloadDType dtype = LatentPayloadDType::F32;
    bool supported_dtype = false;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

bool parse_safetensors_header_json(
    std::string_view json,
    std::unordered_map<std::string, ParsedSafetensorEntry>& entries,
    std::unordered_map<std::string, std::string>& meta_kv,
    std::string* err)
{
    MiniJsonParser p{json.data(), json.size(), 0};
    if (!p.consume('{')) return fail(err, "Safetensors header JSON must start with '{'");
    if (p.consume('}')) return true;
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) {
            return fail(err, "Malformed top-level key in safetensors header");
        }
        if (key == "__metadata__") {
            if (!p.consume('{')) return fail(err, "__metadata__ must be a JSON object");
            if (!p.consume('}')) {
                while (true) {
                    std::string mk, mv;
                    if (!p.parse_string(mk) || !p.consume(':')) {
                        return fail(err, "Malformed __metadata__ entry");
                    }
                    if (p.peek() == '"') {
                        if (!p.parse_string(mv)) return fail(err, "Malformed __metadata__ string value");
                        meta_kv[mk] = std::move(mv);
                    } else {
                        if (!p.skip_value()) return fail(err, "Malformed __metadata__ value");
                    }
                    if (p.consume(',')) continue;
                    if (p.consume('}')) break;
                    return fail(err, "Expected ',' or '}' in __metadata__");
                }
            }
        } else {
            ParsedSafetensorEntry e{};
            bool got_dtype = false, got_shape = false, got_offsets = false;
            if (!p.consume('{')) return fail(err, "Tensor entry must be JSON object");
            if (!p.consume('}')) {
                while (true) {
                    std::string fk;
                    if (!p.parse_string(fk) || !p.consume(':')) {
                        return fail(err, "Malformed tensor field key");
                    }
                    if (fk == "dtype") {
                        std::string dt;
                        if (!p.parse_string(dt)) return fail(err, "Invalid tensor dtype string");
                        got_dtype = true;
                        if (dt == "F32") { e.dtype = LatentPayloadDType::F32; e.supported_dtype = true; }
                        else if (dt == "BF16") { e.dtype = LatentPayloadDType::BF16; e.supported_dtype = true; }
                        else if (dt == "F16") { e.dtype = LatentPayloadDType::F16; e.supported_dtype = true; }
                        else { e.supported_dtype = false; }
                    } else if (fk == "shape") {
                        if (!p.consume('[')) return fail(err, "Tensor shape must be array");
                        if (!p.consume(']')) {
                            while (true) {
                                int64_t dim = 0;
                                if (!p.parse_i64(dim) || dim < 0) return fail(err, "Invalid tensor shape dim");
                                e.shape.push_back(dim);
                                if (p.consume(',')) continue;
                                if (p.consume(']')) break;
                                return fail(err, "Expected ',' or ']' in shape");
                            }
                        }
                        got_shape = true;
                    } else if (fk == "data_offsets") {
                        if (!p.consume('[')) return fail(err, "data_offsets must be array");
                        if (!p.parse_u64(e.offset_begin) || !p.consume(',') ||
                            !p.parse_u64(e.offset_end) || !p.consume(']')) {
                            return fail(err, "Invalid data_offsets pair");
                        }
                        if (e.offset_end < e.offset_begin) return fail(err, "data_offsets end < begin");
                        got_offsets = true;
                    } else {
                        if (!p.skip_value()) return fail(err, "Invalid extra field in tensor entry");
                    }
                    if (p.consume(',')) continue;
                    if (p.consume('}')) break;
                    return fail(err, "Expected ',' or '}' in tensor entry");
                }
            }
            if (!got_dtype || !got_shape || !got_offsets) {
                return fail(err, "Incomplete tensor descriptor in safetensors header: " + key);
            }
            entries[key] = std::move(e);
        }
        if (p.consume(',')) continue;
        if (p.consume('}')) return true;
        return fail(err, "Expected ',' or '}' in safetensors header");
    }
}

bool probe_fd_internal(
    int fd,
    const std::string& path,
    uint64_t file_size,
    H3LatentSegmentInfo& out_info,
    std::string* err)
{
    out_info = H3LatentSegmentInfo{};
    out_info.path = path;

    if (file_size < 8) {
        return fail(err, "Latent file too small (< 8 bytes): " + path);
    }
    char magic_buf[8];
    if (!pread_exact(fd, magic_buf, 8, 0, err)) return false;

    if (std::memcmp(magic_buf, kLatentContainerV2Magic, 8) == 0) {
        if (file_size < sizeof(H3LatentV2Header)) {
            return fail(err, "Truncated XUANLAT2 v2 header (< 128 bytes): " + path);
        }
        H3LatentV2Header hdr{};
        if (!pread_exact(fd, &hdr, sizeof(hdr), 0, err)) return false;
        if (hdr.version != kLatentContainerV2Version) {
            return fail(err, "Unsupported XUANLAT2 version: " + std::to_string(hdr.version));
        }
        if (!is_valid_payload_dtype(hdr.vid_dtype) || !is_valid_payload_dtype(hdr.aud_dtype)) {
            return fail(err, "Invalid payload dtype in XUANLAT2 header");
        }
        if (hdr.vid_c <= 0 || hdr.vid_t <= 0 || hdr.vid_h <= 0 || hdr.vid_w <= 0) {
            return fail(err, "Invalid video shape in XUANLAT2 header");
        }
        if (hdr.aud_t < 0 || (hdr.aud_t > 0 && (hdr.aud_c <= 0 || hdr.aud_stereo_ch <= 0))) {
            return fail(err, "Invalid audio shape in XUANLAT2 header");
        }
        if (hdr.meta_json_offset < sizeof(H3LatentV2Header) ||
            hdr.meta_json_bytes > kMaxMetaJsonBytes ||
            hdr.meta_json_offset + hdr.meta_json_bytes > file_size) {
            return fail(err, "Invalid metadata JSON range in XUANLAT2 header");
        }
        uint64_t vid_numel = 0;
        if (!shape4_numel({hdr.vid_c, hdr.vid_t, hdr.vid_h, hdr.vid_w}, vid_numel)) {
            return fail(err, "Video shape overflow in XUANLAT2 header");
        }
        uint64_t expected_vid_bytes = 0;
        if (!safe_mul_u64(vid_numel, payload_dtype_bytes(static_cast<LatentPayloadDType>(hdr.vid_dtype)), expected_vid_bytes) ||
            expected_vid_bytes != hdr.video_data_bytes) {
            return fail(err, "Video byte count mismatch in XUANLAT2 header");
        }
        if ((hdr.video_data_offset % kLatentContainerAlignBytes) != 0 ||
            hdr.video_data_offset < hdr.meta_json_offset + hdr.meta_json_bytes ||
            hdr.video_data_offset + hdr.video_data_bytes > file_size) {
            return fail(err, "Invalid or unaligned video data offset in XUANLAT2 header");
        }
        uint64_t expected_aud_bytes = 0;
        if (hdr.aud_t > 0) {
            uint64_t aud_numel = 0;
            if (!shape3_numel({hdr.aud_c, hdr.aud_stereo_ch, hdr.aud_t}, aud_numel) ||
                !safe_mul_u64(aud_numel, payload_dtype_bytes(static_cast<LatentPayloadDType>(hdr.aud_dtype)), expected_aud_bytes)) {
                return fail(err, "Audio shape overflow in XUANLAT2 header");
            }
        }
        if (expected_aud_bytes != hdr.audio_data_bytes) {
            return fail(err, "Audio byte count mismatch in XUANLAT2 header");
        }
        if (hdr.audio_data_bytes > 0) {
            if ((hdr.audio_data_offset % kLatentContainerAlignBytes) != 0 ||
                hdr.audio_data_offset < hdr.video_data_offset + hdr.video_data_bytes ||
                hdr.audio_data_offset + hdr.audio_data_bytes > file_size) {
                return fail(err, "Invalid or unaligned audio data offset in XUANLAT2 header");
            }
        }

        if (hdr.pixel_frames <= 0) {
            hdr.pixel_frames = relay_pixel_frames_h3(hdr.vid_t);
        }
        H3LatentV2Metadata meta{};
        meta.version = hdr.version;
        meta.fps = hdr.fps;
        meta.aud_hz = hdr.aud_hz;
        meta.pixel_frames = hdr.pixel_frames;
        meta.segment_index = hdr.segment_index;
        meta.sigma_floor = hdr.sigma_floor;
        meta.rope_mode = (hdr.rope_mode == static_cast<uint32_t>(LatentRopeMode::GLOBAL_CONTINUOUS))
            ? LatentRopeMode::GLOBAL_CONTINUOUS
            : LatentRopeMode::SEGMENT_LOCAL;

        if (hdr.meta_json_bytes > 0) {
            std::string meta_json(static_cast<size_t>(hdr.meta_json_bytes), '\0');
            if (!pread_exact(fd, meta_json.data(), meta_json.size(), hdr.meta_json_offset, err)) {
                return false;
            }
            if (!parse_v2_metadata_json(meta_json, meta, err)) {
                return false;
            }
        }
        out_info.is_legacy_safetensors = false;
        out_info.header = hdr;
        out_info.meta = std::move(meta);
        return true;
    }

    // Backward-compatible v0.5.0 .latent.safetensors detection
    uint64_t header_len = 0;
    std::memcpy(&header_len, magic_buf, sizeof(header_len));
    if (header_len == 0 || header_len > kMaxSafetensorsHeaderBytes || 8ULL + header_len > file_size) {
        return fail(err, "Unrecognized latent file (neither XUANLAT2 nor valid safetensors): " + path);
    }
    std::string header_json(static_cast<size_t>(header_len), '\0');
    if (!pread_exact(fd, header_json.data(), header_json.size(), 8, err)) return false;

    std::unordered_map<std::string, ParsedSafetensorEntry> entries;
    std::unordered_map<std::string, std::string> meta_kv;
    if (!parse_safetensors_header_json(header_json, entries, meta_kv, err)) {
        return false;
    }

    const ParsedSafetensorEntry* vid_entry = nullptr;
    for (const char* k : {"video_latent", "video", "b1_video_latent"}) {
        auto it = entries.find(k);
        if (it != entries.end()) { vid_entry = &it->second; break; }
    }
    if (!vid_entry) {
        return fail(err, "Legacy safetensors missing video_latent/video tensor: " + path);
    }
    if (!vid_entry->supported_dtype) {
        return fail(err, "Legacy safetensors video tensor has unsupported dtype (expected F32/BF16/F16)");
    }

    std::array<int32_t, 4> vsh{0, 0, 0, 0};
    if (vid_entry->shape.size() == 5) {
        if (vid_entry->shape[0] != 1) {
            return fail(err, "Legacy safetensors 5D video tensor must have batch==1");
        }
        for (int i = 0; i < 4; ++i) vsh[i] = static_cast<int32_t>(vid_entry->shape[i + 1]);
    } else if (vid_entry->shape.size() == 4) {
        for (int i = 0; i < 4; ++i) vsh[i] = static_cast<int32_t>(vid_entry->shape[i]);
    } else {
        return fail(err, "Legacy safetensors video tensor must be 4D [C,T,H,W] or 5D [1,C,T,H,W]");
    }
    uint64_t vid_numel = 0;
    if (!shape4_numel(vsh, vid_numel)) {
        return fail(err, "Invalid video shape in legacy safetensors");
    }
    const uint64_t data_base = 8ULL + header_len;
    const uint64_t vid_bytes = vid_entry->offset_end - vid_entry->offset_begin;
    if (vid_bytes != vid_numel * payload_dtype_bytes(vid_entry->dtype) ||
        data_base + vid_entry->offset_end > file_size) {
        return fail(err, "Legacy safetensors video tensor data_offsets mismatch or out of bounds");
    }

    const ParsedSafetensorEntry* aud_entry = nullptr;
    for (const char* k : {"audio_latent", "audio", "b1_audio_latent"}) {
        auto it = entries.find(k);
        if (it != entries.end()) { aud_entry = &it->second; break; }
    }

    std::array<int32_t, 3> ash{32, 2, 0};
    uint64_t aud_offset = 0;
    uint64_t aud_bytes = 0;
    LatentPayloadDType aud_dtype = LatentPayloadDType::F32;
    if (aud_entry) {
        if (!aud_entry->supported_dtype) {
            return fail(err, "Legacy safetensors audio tensor has unsupported dtype (expected F32/BF16/F16)");
        }
        if (aud_entry->shape.size() == 4) {
            if (aud_entry->shape[0] != 1) {
                return fail(err, "Legacy safetensors 4D audio tensor must have batch==1");
            }
            for (int i = 0; i < 3; ++i) ash[i] = static_cast<int32_t>(aud_entry->shape[i + 1]);
        } else if (aud_entry->shape.size() == 3) {
            for (int i = 0; i < 3; ++i) ash[i] = static_cast<int32_t>(aud_entry->shape[i]);
        } else {
            return fail(err, "Legacy safetensors audio tensor must be 3D [C,ch,Ta] or 4D [1,C,ch,Ta]");
        }
        uint64_t aud_numel = 0;
        if (!shape3_numel(ash, aud_numel)) {
            return fail(err, "Invalid audio shape in legacy safetensors");
        }
        aud_dtype = aud_entry->dtype;
        aud_bytes = aud_entry->offset_end - aud_entry->offset_begin;
        aud_offset = data_base + aud_entry->offset_begin;
        if (aud_bytes != aud_numel * payload_dtype_bytes(aud_dtype) ||
            data_base + aud_entry->offset_end > file_size) {
            return fail(err, "Legacy safetensors audio tensor data_offsets mismatch or out of bounds");
        }
    }

    H3LatentV2Header hdr{};
    hdr.version = 1;
    hdr.fps = 24;
    hdr.aud_hz = 40;
    hdr.vid_c = vsh[0];
    hdr.vid_t = vsh[1];
    hdr.vid_h = vsh[2];
    hdr.vid_w = vsh[3];
    hdr.aud_c = ash[0];
    hdr.aud_stereo_ch = ash[1];
    hdr.aud_t = ash[2];
    hdr.pixel_frames = relay_pixel_frames_h3(vsh[1]);
    hdr.vid_dtype = static_cast<uint32_t>(vid_entry->dtype);
    hdr.aud_dtype = static_cast<uint32_t>(aud_dtype);
    hdr.rope_mode = static_cast<uint32_t>(LatentRopeMode::SEGMENT_LOCAL);
    hdr.meta_json_offset = 8;
    hdr.meta_json_bytes = header_len;
    hdr.video_data_offset = data_base + vid_entry->offset_begin;
    hdr.video_data_bytes = vid_bytes;
    hdr.audio_data_offset = aud_offset;
    hdr.audio_data_bytes = aud_bytes;

    H3LatentV2Metadata meta{};
    meta.version = 1;
    meta.fps = 24;
    meta.aud_hz = 40;
    meta.pixel_frames = hdr.pixel_frames;
    meta.stage = "legacy_safetensors";
    if (auto it = meta_kv.find("fps"); it != meta_kv.end()) {
        const unsigned long v = std::strtoul(it->second.c_str(), nullptr, 10);
        if (v > 0) { hdr.fps = static_cast<uint32_t>(v); meta.fps = hdr.fps; }
    }
    if (auto it = meta_kv.find("aud_hz"); it != meta_kv.end()) {
        const unsigned long v = std::strtoul(it->second.c_str(), nullptr, 10);
        if (v > 0) { hdr.aud_hz = static_cast<uint32_t>(v); meta.aud_hz = hdr.aud_hz; }
    }
    if (auto it = meta_kv.find("seed"); it != meta_kv.end()) {
        meta.seed = std::strtoll(it->second.c_str(), nullptr, 10);
    }
    if (auto it = meta_kv.find("stage"); it != meta_kv.end()) {
        meta.stage = it->second;
    }
    if (auto it = meta_kv.find("prompt_hash"); it != meta_kv.end()) {
        meta.prompt_hash = it->second;
    }
    if (auto it = meta_kv.find("parent_sha256"); it != meta_kv.end()) {
        meta.parent_sha256 = it->second;
    }
    if (auto it = meta_kv.find("overlap_k_lat"); it != meta_kv.end()) {
        meta.overlap_k_lat = static_cast<int32_t>(std::strtol(it->second.c_str(), nullptr, 10));
    }
    if (auto it = meta_kv.find("overlap_aud_lat"); it != meta_kv.end()) {
        meta.overlap_aud_lat = static_cast<int32_t>(std::strtol(it->second.c_str(), nullptr, 10));
    }

    out_info.is_legacy_safetensors = true;
    out_info.header = hdr;
    out_info.meta = std::move(meta);
    return true;
}

bool stream_read_tensor_f32(
    int fd,
    uint64_t byte_offset,
    size_t numel,
    LatentPayloadDType dt,
    float* dst_f32,
    Crc32c* crc,
    std::vector<uint8_t>& io_buf,
    std::string* err)
{
    const size_t eb = payload_dtype_bytes(dt);
    const size_t max_elems_per_chunk = std::max<size_t>(1, io_buf.size() / eb);
    size_t done = 0;
    while (done < numel) {
        const size_t n = std::min(max_elems_per_chunk, numel - done);
        const size_t nb = n * eb;
        if (!pread_exact(fd, io_buf.data(), nb, byte_offset + done * eb, err)) {
            return false;
        }
        if (crc) crc->update(io_buf.data(), nb);
        decode_chunk_to_f32(io_buf.data(), n, dt, dst_f32 + done);
        done += n;
    }
    return true;
}

bool stream_crc_range(
    int fd,
    uint64_t byte_offset,
    uint64_t nbytes,
    Crc32c& crc,
    std::vector<uint8_t>& io_buf,
    std::string* err)
{
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t nb = static_cast<size_t>(std::min<uint64_t>(io_buf.size(), nbytes - done));
        if (!pread_exact(fd, io_buf.data(), nb, byte_offset + done, err)) {
            return false;
        }
        crc.update(io_buf.data(), nb);
        done += nb;
    }
    return true;
}

bool verify_v2_crc32c_streaming(
    int fd,
    const H3LatentV2Header& hdr,
    std::vector<uint8_t>& io_buf,
    std::string* err)
{
    Crc32c crc;
    if (!stream_crc_range(fd, hdr.meta_json_offset, hdr.meta_json_bytes, crc, io_buf, err)) return false;
    if (!stream_crc_range(fd, hdr.video_data_offset, hdr.video_data_bytes, crc, io_buf, err)) return false;
    if (!stream_crc_range(fd, hdr.audio_data_offset, hdr.audio_data_bytes, crc, io_buf, err)) return false;
    const uint32_t actual = crc.finalize();
    if (actual != hdr.crc32c) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "XUANLAT2 CRC32C mismatch: header=0x%08x computed=0x%08x",
                      hdr.crc32c, actual);
        return fail(err, buf);
    }
    return true;
}

bool parse_strict_i32(std::string_view sv, int32_t& out) noexcept {
    if (sv.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (sv[0] == '-') {
        neg = true;
        i = 1;
        if (i >= sv.size()) return false;
    }
    int64_t acc = 0;
    for (; i < sv.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        if (!std::isdigit(c)) return false;
        acc = acc * 10 + (c - '0');
        if (acc > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL) return false;
    }
    if (neg) acc = -acc;
    if (acc < std::numeric_limits<int32_t>::min() || acc > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(acc);
    return true;
}

std::string ascii_lower(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace

// ============================================================================
// 1. Streaming pread/pwrite .latent v2 Container I/O
// ============================================================================

bool write_latent_container_v2(
    const std::string& path,
    const float* video_f32,
    const std::array<int32_t, 4>& vid_shape,
    const float* audio_f32,
    const std::array<int32_t, 3>& aud_shape,
    const H3LatentV2Metadata& meta,
    LatentPayloadDType vid_dtype,
    LatentPayloadDType aud_dtype,
    std::string* err)
{
    if (path.empty()) return fail(err, "write_latent_container_v2: empty output path");
    if (!video_f32) return fail(err, "write_latent_container_v2: null video_f32 pointer");

    uint64_t vid_numel = 0;
    if (!shape4_numel(vid_shape, vid_numel)) {
        return fail(err, "write_latent_container_v2: invalid video shape");
    }
    const bool has_audio = (aud_shape[2] > 0);
    uint64_t aud_numel = 0;
    if (has_audio) {
        if (!audio_f32) return fail(err, "write_latent_container_v2: null audio_f32 with aud_t > 0");
        if (!shape3_numel(aud_shape, aud_numel)) {
            return fail(err, "write_latent_container_v2: invalid audio shape");
        }
    } else if (aud_shape[2] < 0) {
        return fail(err, "write_latent_container_v2: negative audio time dimension");
    }

    const size_t vid_eb = payload_dtype_bytes(vid_dtype);
    const size_t aud_eb = payload_dtype_bytes(aud_dtype);
    if (vid_eb == 0 || aud_eb == 0) {
        return fail(err, "write_latent_container_v2: unsupported payload dtype");
    }

    uint64_t vid_bytes = 0, aud_bytes = 0;
    if (!safe_mul_u64(vid_numel, vid_eb, vid_bytes) ||
        !safe_mul_u64(aud_numel, aud_eb, aud_bytes)) {
        return fail(err, "write_latent_container_v2: payload byte size overflow");
    }

    H3LatentV2Metadata norm_meta = meta;
    norm_meta.version = kLatentContainerV2Version;
    if (norm_meta.fps == 0) norm_meta.fps = 24;
    if (norm_meta.aud_hz == 0) norm_meta.aud_hz = 40;
    if (norm_meta.pixel_frames <= 0) {
        norm_meta.pixel_frames = relay_pixel_frames_h3(vid_shape[1]);
    }

    const std::string meta_json = serialize_v2_metadata_json(norm_meta);
    const uint64_t meta_off = sizeof(H3LatentV2Header);
    const uint64_t meta_bytes = meta_json.size();
    const uint64_t vid_off = align_up_u64(meta_off + meta_bytes, kLatentContainerAlignBytes);
    const uint64_t aud_off = align_up_u64(vid_off + vid_bytes, kLatentContainerAlignBytes);

    H3LatentV2Header hdr{};
    std::memcpy(hdr.magic, kLatentContainerV2Magic, 8);
    hdr.version = kLatentContainerV2Version;
    hdr.flags = 0;
    hdr.fps = norm_meta.fps;
    hdr.aud_hz = norm_meta.aud_hz;
    hdr.vid_c = vid_shape[0];
    hdr.vid_t = vid_shape[1];
    hdr.vid_h = vid_shape[2];
    hdr.vid_w = vid_shape[3];
    hdr.aud_c = (aud_shape[0] > 0) ? aud_shape[0] : 32;
    hdr.aud_stereo_ch = (aud_shape[1] > 0) ? aud_shape[1] : 2;
    hdr.aud_t = aud_shape[2];
    hdr.pixel_frames = norm_meta.pixel_frames;
    hdr.vid_dtype = static_cast<uint32_t>(vid_dtype);
    hdr.aud_dtype = static_cast<uint32_t>(aud_dtype);
    hdr.rope_mode = static_cast<uint32_t>(norm_meta.rope_mode);
    hdr.segment_index = norm_meta.segment_index;
    hdr.sigma_floor = norm_meta.sigma_floor;
    hdr.crc32c = 0;
    hdr.meta_json_offset = meta_off;
    hdr.meta_json_bytes = meta_bytes;
    hdr.video_data_offset = vid_off;
    hdr.video_data_bytes = vid_bytes;
    hdr.audio_data_offset = aud_off;
    hdr.audio_data_bytes = aud_bytes;

    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t tmp_seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = path + ".tmp." +
                                 std::to_string(static_cast<long long>(::getpid())) + "." +
                                 std::to_string(tmp_seq);
    ScopedFd fd(::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644));
    if (fd.fd < 0) {
        return fail(err, "Failed to open output file '" + tmp_path + "': " + std::strerror(errno));
    }

    auto cleanup_tmp = [&]() {
        fd.close_now();
        ::unlink(tmp_path.c_str());
    };

    Crc32c crc;
    // 1. Write metadata JSON
    if (meta_bytes > 0) {
        if (!pwrite_exact(fd.fd, meta_json.data(), meta_json.size(), meta_off, err)) {
            cleanup_tmp();
            return false;
        }
        crc.update(meta_json.data(), meta_json.size());
    }

    // Deterministic zero padding between metadata and video payload
    static constexpr uint8_t kZeroPad[64]{};
    if (vid_off > meta_off + meta_bytes) {
        const size_t pad = static_cast<size_t>(vid_off - (meta_off + meta_bytes));
        if (!pwrite_exact(fd.fd, kZeroPad, pad, meta_off + meta_bytes, err)) {
            cleanup_tmp();
            return false;
        }
    }

    // 2. Stream-convert & pwrite video payload in bounded chunks
    std::vector<uint8_t> io_buf(kStreamChunkBytes);
    {
        const size_t max_elems = std::max<size_t>(1, io_buf.size() / vid_eb);
        uint64_t done = 0;
        while (done < vid_numel) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(max_elems, vid_numel - done));
            const size_t nb = n * vid_eb;
            encode_f32_chunk(video_f32 + done, n, vid_dtype, io_buf.data());
            crc.update(io_buf.data(), nb);
            if (!pwrite_exact(fd.fd, io_buf.data(), nb, vid_off + done * vid_eb, err)) {
                cleanup_tmp();
                return false;
            }
            done += n;
        }
    }

    // Deterministic zero padding between video and audio payload
    if (aud_bytes > 0 && aud_off > vid_off + vid_bytes) {
        const size_t pad = static_cast<size_t>(aud_off - (vid_off + vid_bytes));
        if (!pwrite_exact(fd.fd, kZeroPad, pad, vid_off + vid_bytes, err)) {
            cleanup_tmp();
            return false;
        }
    }

    // 3. Stream-convert & pwrite audio payload in bounded chunks
    if (aud_bytes > 0) {
        const size_t max_elems = std::max<size_t>(1, io_buf.size() / aud_eb);
        uint64_t done = 0;
        while (done < aud_numel) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(max_elems, aud_numel - done));
            const size_t nb = n * aud_eb;
            encode_f32_chunk(audio_f32 + done, n, aud_dtype, io_buf.data());
            crc.update(io_buf.data(), nb);
            if (!pwrite_exact(fd.fd, io_buf.data(), nb, aud_off + done * aud_eb, err)) {
                cleanup_tmp();
                return false;
            }
            done += n;
        }
    }

    // 4. Finalize CRC32C and pwrite the 128B header at offset 0
    hdr.crc32c = crc.finalize();
    if (!pwrite_exact(fd.fd, &hdr, sizeof(hdr), 0, err)) {
        cleanup_tmp();
        return false;
    }

    fd.close_now();
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return fail(err, "Failed to rename '" + tmp_path + "' to '" + path + "': " + std::strerror(errno));
    }
    return true;
}

std::string compute_file_sha256_streaming(const std::string& path, std::string* err) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        fail(err, "compute_file_sha256_streaming: cannot open '" + path + "': " + std::strerror(errno));
        return {};
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        fail(err, "compute_file_sha256_streaming: fstat failed: " + std::string(std::strerror(errno)));
        return {};
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    std::vector<uint8_t> buf(kStreamChunkBytes);
    Sha256 sha;
    uint64_t off = 0;
    while (off < file_size) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), file_size - off));
        if (!pread_exact(fd.fd, buf.data(), n, off, err)) return {};
        sha.update(buf.data(), n);
        off += n;
    }
    return sha.finalize_hex();
}

bool probe_latent_segment(
    const std::string& path,
    H3LatentSegmentInfo& out_info,
    std::string* err)
{
    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        return fail(err, "probe_latent_segment: cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        return fail(err, "probe_latent_segment: fstat failed: " + std::string(std::strerror(errno)));
    }
    return probe_fd_internal(fd.fd, path, static_cast<uint64_t>(st.st_size), out_info, err);
}

bool read_latent_segment_streaming(
    const std::string& path,
    std::vector<float>& out_video_f32,
    std::vector<float>& out_audio_f32,
    H3LatentSegmentInfo& out_info,
    std::string* err)
{
    out_video_f32.clear();
    out_audio_f32.clear();

    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        return fail(err, "read_latent_segment_streaming: cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        return fail(err, "read_latent_segment_streaming: fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!probe_fd_internal(fd.fd, path, static_cast<uint64_t>(st.st_size), out_info, err)) {
        return false;
    }

    const auto& hdr = out_info.header;
    uint64_t vid_numel = 0;
    if (!shape4_numel({hdr.vid_c, hdr.vid_t, hdr.vid_h, hdr.vid_w}, vid_numel)) {
        return fail(err, "Invalid video shape in segment header");
    }
    uint64_t aud_numel = 0;
    if (hdr.aud_t > 0) {
        if (!shape3_numel({hdr.aud_c, hdr.aud_stereo_ch, hdr.aud_t}, aud_numel)) {
            return fail(err, "Invalid audio shape in segment header");
        }
    }

    std::vector<uint8_t> io_buf(kStreamChunkBytes);
    Crc32c crc;
    Crc32c* crc_ptr = out_info.is_legacy_safetensors ? nullptr : &crc;

    if (crc_ptr && hdr.meta_json_bytes > 0) {
        if (!stream_crc_range(fd.fd, hdr.meta_json_offset, hdr.meta_json_bytes, crc, io_buf, err)) {
            return false;
        }
    }

    out_video_f32.resize(static_cast<size_t>(vid_numel));
    if (!stream_read_tensor_f32(
            fd.fd, hdr.video_data_offset, static_cast<size_t>(vid_numel),
            static_cast<LatentPayloadDType>(hdr.vid_dtype), out_video_f32.data(), crc_ptr, io_buf, err)) {
        out_video_f32.clear();
        return false;
    }

    if (aud_numel > 0) {
        out_audio_f32.resize(static_cast<size_t>(aud_numel));
        if (!stream_read_tensor_f32(
                fd.fd, hdr.audio_data_offset, static_cast<size_t>(aud_numel),
                static_cast<LatentPayloadDType>(hdr.aud_dtype), out_audio_f32.data(), crc_ptr, io_buf, err)) {
            out_video_f32.clear();
            out_audio_f32.clear();
            return false;
        }
    }

    if (crc_ptr) {
        const uint32_t actual = crc.finalize();
        if (actual != hdr.crc32c) {
            out_video_f32.clear();
            out_audio_f32.clear();
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "XUANLAT2 CRC32C mismatch on '%s': header=0x%08x computed=0x%08x",
                          path.c_str(), hdr.crc32c, actual);
            return fail(err, buf);
        }
    }
    return true;
}

bool read_latent_slice_streaming(
    const std::string& path,
    const ExtendSliceSpec& slice_spec,
    std::vector<float>& out_vid_prefix_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_aud_prefix_f32,
    std::array<int32_t, 3>& out_aud_shape,
    H3LatentSegmentInfo& out_info,
    std::string* err)
{
    out_vid_prefix_f32.clear();
    out_aud_prefix_f32.clear();
    out_vid_shape = {0, 0, 0, 0};
    out_aud_shape = {0, 0, 0};

    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        return fail(err, "read_latent_slice_streaming: cannot open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        return fail(err, "read_latent_slice_streaming: fstat failed: " + std::string(std::strerror(errno)));
    }
    if (!probe_fd_internal(fd.fd, path, static_cast<uint64_t>(st.st_size), out_info, err)) {
        return false;
    }

    const auto& hdr = out_info.header;
    std::vector<uint8_t> io_buf(kStreamChunkBytes);
    if (!out_info.is_legacy_safetensors) {
        if (!verify_v2_crc32c_streaming(fd.fd, hdr, io_buf, err)) {
            return false;
        }
    }

    const int32_t k_lat = (slice_spec.aligned_k_lat > 0)
        ? slice_spec.aligned_k_lat
        : relay_snap_phase_locked_k_lat(slice_spec.requested_k_lat);
    if (k_lat <= 0 || k_lat > hdr.vid_t) {
        return fail(err, "Requested slice k_lat=" + std::to_string(k_lat) +
                         " exceeds segment vid_t=" + std::to_string(hdr.vid_t));
    }

    int32_t t_start = 0;
    switch (slice_spec.anchor_mode) {
        case ExtendAnchorMode::Tail:
            t_start = hdr.vid_t - k_lat;
            break;
        case ExtendAnchorMode::Head:
            t_start = 0;
            break;
        case ExtendAnchorMode::AtIndex:
            t_start = slice_spec.at_index;
            if (t_start < 0 || t_start + k_lat > hdr.vid_t) {
                return fail(err, "Slice anchor at=" + std::to_string(t_start) +
                                 " with k_lat=" + std::to_string(k_lat) +
                                 " out of range [0, " + std::to_string(hdr.vid_t) + "]");
            }
            break;
    }

    const size_t spatial = static_cast<size_t>(hdr.vid_h) * static_cast<size_t>(hdr.vid_w);
    const size_t slice_t_elems = static_cast<size_t>(k_lat) * spatial;
    const size_t full_c_elems = static_cast<size_t>(hdr.vid_t) * spatial;
    const auto vid_dt = static_cast<LatentPayloadDType>(hdr.vid_dtype);
    const size_t vid_eb = payload_dtype_bytes(vid_dt);

    out_vid_shape = {hdr.vid_c, k_lat, hdr.vid_h, hdr.vid_w};
    out_vid_prefix_f32.resize(static_cast<size_t>(hdr.vid_c) * slice_t_elems);
    for (int32_t c = 0; c < hdr.vid_c; ++c) {
        const uint64_t elem_off = static_cast<uint64_t>(c) * full_c_elems +
                                  static_cast<uint64_t>(t_start) * spatial;
        const uint64_t byte_off = hdr.video_data_offset + elem_off * vid_eb;
        float* dst = out_vid_prefix_f32.data() + static_cast<size_t>(c) * slice_t_elems;
        if (!stream_read_tensor_f32(fd.fd, byte_off, slice_t_elems, vid_dt, dst, nullptr, io_buf, err)) {
            out_vid_prefix_f32.clear();
            return false;
        }
    }

    if (hdr.aud_t > 0) {
        const uint32_t fps = (hdr.fps > 0) ? hdr.fps : 24u;
        const uint32_t aud_hz = (hdr.aud_hz > 0) ? hdr.aud_hz : 40u;
        const int32_t k_aud = relay_audio_latents_for_video_span(k_lat, fps, aud_hz);
        if (k_aud > hdr.aud_t) {
            out_vid_prefix_f32.clear();
            return fail(err, "Audio slice k_aud=" + std::to_string(k_aud) +
                             " exceeds segment aud_t=" + std::to_string(hdr.aud_t));
        }
        int32_t a_start = 0;
        switch (slice_spec.anchor_mode) {
            case ExtendAnchorMode::Tail:
                a_start = std::max<int32_t>(0, hdr.aud_t - k_aud);
                break;
            case ExtendAnchorMode::Head:
                a_start = 0;
                break;
            case ExtendAnchorMode::AtIndex:
                a_start = relay_audio_latents_for_video_span(t_start, fps, aud_hz);
                a_start = std::clamp<int32_t>(a_start, 0, std::max<int32_t>(0, hdr.aud_t - k_aud));
                break;
        }
        const auto aud_dt = static_cast<LatentPayloadDType>(hdr.aud_dtype);
        const size_t aud_eb = payload_dtype_bytes(aud_dt);
        out_aud_shape = {hdr.aud_c, hdr.aud_stereo_ch, k_aud};
        out_aud_prefix_f32.resize(static_cast<size_t>(hdr.aud_c) * static_cast<size_t>(hdr.aud_stereo_ch) * static_cast<size_t>(k_aud));
        const int32_t num_rows = hdr.aud_c * hdr.aud_stereo_ch;
        for (int32_t row = 0; row < num_rows; ++row) {
            const uint64_t elem_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(hdr.aud_t) +
                                      static_cast<uint64_t>(a_start);
            const uint64_t byte_off = hdr.audio_data_offset + elem_off * aud_eb;
            float* dst = out_aud_prefix_f32.data() + static_cast<size_t>(row) * static_cast<size_t>(k_aud);
            if (!stream_read_tensor_f32(fd.fd, byte_off, static_cast<size_t>(k_aud), aud_dt, dst, nullptr, io_buf, err)) {
                out_vid_prefix_f32.clear();
                out_aud_prefix_f32.clear();
                return false;
            }
        }
    } else {
        out_aud_shape = {hdr.aud_c, hdr.aud_stereo_ch, 0};
    }

    return true;
}

// ============================================================================
// 2. --extend Syntax Parsing & Compatibility Guard
// ============================================================================

bool parse_extend_slice_spec(
    std::string_view raw_spec,
    ExtendSliceSpec& out_spec,
    std::string* err)
{
    out_spec = ExtendSliceSpec{};
    if (raw_spec.empty()) {
        return fail(err, "Empty --extend slice specification");
    }

    std::string_view rem = raw_spec;
    bool seen_anchor = false;
    bool seen_k_lat = false;
    int32_t requested_k = H3_RELAY_DEFAULT_PREFIX_K_LAT;

    while (true) {
        const size_t colon = rem.rfind(':');
        if (colon == std::string_view::npos) break;
        // Protect Windows drive prefix like "C:\..." / "C:/..."
        if (colon == 1 && std::isalpha(static_cast<unsigned char>(rem[0]))) {
            break;
        }
        const std::string_view tok = rem.substr(colon + 1);
        const std::string low = ascii_lower(tok);

        if (low == "tail") {
            if (seen_anchor) {
                return fail(err, "Conflicting anchor modifiers in --extend spec: " + std::string(raw_spec));
            }
            out_spec.anchor_mode = ExtendAnchorMode::Tail;
            out_spec.at_index = -1;
            seen_anchor = true;
            rem = rem.substr(0, colon);
            continue;
        }
        if (low == "head") {
            if (seen_anchor) {
                return fail(err, "Conflicting anchor modifiers in --extend spec: " + std::string(raw_spec));
            }
            out_spec.anchor_mode = ExtendAnchorMode::Head;
            out_spec.at_index = -1;
            seen_anchor = true;
            rem = rem.substr(0, colon);
            continue;
        }
        if (low.size() >= 3 && low.compare(0, 3, "at=") == 0) {
            if (seen_anchor) {
                return fail(err, "Conflicting anchor modifiers in --extend spec: " + std::string(raw_spec));
            }
            int32_t idx = -1;
            if (!parse_strict_i32(tok.substr(3), idx) || idx < 0) {
                return fail(err, "Invalid ':at=<idx>' value in --extend spec (expected non-negative integer): " + std::string(tok));
            }
            out_spec.anchor_mode = ExtendAnchorMode::AtIndex;
            out_spec.at_index = idx;
            seen_anchor = true;
            rem = rem.substr(0, colon);
            continue;
        }

        int32_t parsed_k = 0;
        if (!seen_k_lat && parse_strict_i32(tok, parsed_k)) {
            if (parsed_k <= 0) {
                return fail(err, "Invalid K_lat in --extend spec (must be > 0): " + std::string(tok));
            }
            requested_k = parsed_k;
            seen_k_lat = true;
            rem = rem.substr(0, colon);
            continue;
        }

        break;
    }

    if (rem.empty()) {
        return fail(err, "Missing segment file path in --extend spec: " + std::string(raw_spec));
    }

    out_spec.path = std::string(rem);
    out_spec.requested_k_lat = requested_k;
    const int32_t snapped = relay_snap_phase_locked_k_lat(requested_k);
    const bool phase_ok = (requested_k >= H3_RELAY_MIN_PREFIX_K_LAT) && relay_is_phase_locked_k_lat(requested_k);
    out_spec.aligned_k_lat = snapped;
    if (!phase_ok) {
        out_spec.was_auto_aligned = true;
        out_spec.warning_msg =
            "Warning: requested K_lat=" + std::to_string(requested_k) +
            " is not audio-video phase-locked ((K_lat - 2) % 5 == 0 and >= 2); " +
            "auto-aligned upward to K_lat=" + std::to_string(snapped) + ".";
    } else {
        out_spec.was_auto_aligned = false;
        out_spec.warning_msg.clear();
    }
    return true;
}

bool validate_extend_compatibility(
    const H3LatentSegmentInfo& prev_info,
    int32_t target_vid_c,
    int32_t target_vid_h,
    int32_t target_vid_w,
    int32_t target_aud_c,
    uint32_t target_fps,
    std::string* err)
{
    const auto& h = prev_info.header;
    std::ostringstream diffs;
    bool ok = true;
    auto add_diff = [&](const std::string& d) {
        if (!ok) diffs << "; ";
        diffs << d;
        ok = false;
    };

    if (h.vid_c != target_vid_c) {
        add_diff("video channels mismatch (prev=" + std::to_string(h.vid_c) +
                 " vs target=" + std::to_string(target_vid_c) + ")");
    }
    if (h.vid_h != target_vid_h || h.vid_w != target_vid_w) {
        add_diff("latent resolution mismatch (prev=" + std::to_string(h.vid_w) + "x" + std::to_string(h.vid_h) +
                 " vs target=" + std::to_string(target_vid_w) + "x" + std::to_string(target_vid_h) + ")");
    }
    if (target_aud_c > 0 && h.aud_c != target_aud_c) {
        add_diff("audio channels mismatch (prev=" + std::to_string(h.aud_c) +
                 " vs target=" + std::to_string(target_aud_c) + ")");
    }
    if (target_fps == 0 || h.fps != target_fps) {
        add_diff("FPS mismatch (prev=" + std::to_string(h.fps) +
                 " vs target=" + std::to_string(target_fps) + ")");
    }

    if (!ok) {
        return fail(err, "Incompatible --extend predecessor '" + prev_info.path + "': " + diffs.str());
    }
    return true;
}

// ============================================================================
// 3. Three-in-One Anti-Burn Stabilizer & Audio-Video Phase-Locked Stitcher
// ============================================================================

void generate_deterministic_prefix_noise(
    int64_t seed,
    int64_t offset,
    size_t numel,
    float* out_eps)
{
    if (!out_eps || numel == 0) return;
    uint64_t state = static_cast<uint64_t>(seed) ^
                     (static_cast<uint64_t>(offset) * 0x9e3779b97f4a7c15ULL + 0x243f6a8885a308d3ULL);
    (void)splitmix64_next(state);
    (void)splitmix64_next(state);

    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    size_t i = 0;
    while (i < numel) {
        const uint64_t r1 = splitmix64_next(state) >> 11;
        const uint64_t r2 = splitmix64_next(state) >> 11;
        const double u1 = (static_cast<double>(r1) + 0.5) * kInv2Pow53;
        const double u2 = static_cast<double>(r2) * kInv2Pow53;
        const double mag = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * kPi * u2;
        out_eps[i++] = static_cast<float>(mag * std::cos(theta));
        if (i < numel) {
            out_eps[i++] = static_cast<float>(mag * std::sin(theta));
        }
    }
}

void generate_deterministic_prefix_noise(
    int64_t seed,
    int64_t offset,
    size_t numel,
    std::vector<float>& out_eps)
{
    out_eps.resize(numel);
    generate_deterministic_prefix_noise(seed, offset, numel, out_eps.data());
}

bool apply_prefix_soft_anchor_step(
    float* z_latent_f32,
    const float* z_anchor_f32,
    const float* eps_fixed_f32,
    int32_t channels,
    int32_t total_t,
    int32_t k_lat,
    int32_t spatial_elems,
    float t_sigma,
    const AntiBurnConfig& cfg,
    std::string* err)
{
    if (!z_latent_f32 || !z_anchor_f32 || !eps_fixed_f32) {
        return fail(err, "apply_prefix_soft_anchor_step: null tensor pointer");
    }
    if (channels <= 0 || total_t <= 0 || k_lat <= 0 || k_lat > total_t || spatial_elems <= 0) {
        return fail(err, "apply_prefix_soft_anchor_step: invalid dimensions");
    }

    const float sigma_pre = std::clamp(cfg.sigma_prefix, AntiBurnConfig::kMinSigmaPrefix, AntiBurnConfig::kMaxSigmaPrefix);
    const float t_pos = std::max(0.0f, t_sigma);
    const float tau_t = std::min(t_pos, sigma_pre);
    const float one_minus_tau = 1.0f - tau_t;

    const size_t sp = static_cast<size_t>(spatial_elems);
    const size_t full_c_stride = static_cast<size_t>(total_t) * sp;
    const size_t pre_c_stride = static_cast<size_t>(k_lat) * sp;

    for (int32_t c = 0; c < channels; ++c) {
        float* dst = z_latent_f32 + static_cast<size_t>(c) * full_c_stride;
        const float* anc = z_anchor_f32 + static_cast<size_t>(c) * pre_c_stride;
        const float* eps = eps_fixed_f32 + static_cast<size_t>(c) * pre_c_stride;
        for (size_t idx = 0; idx < pre_c_stride; ++idx) {
            dst[idx] = one_minus_tau * anc[idx] + tau_t * eps[idx];
        }
    }
    return true;
}

std::vector<float> compute_cosine_sq_blend_weights(int32_t k_len) {
    if (k_len <= 0) return {};
    std::vector<float> w(static_cast<size_t>(k_len));
    const double denom = 2.0 * static_cast<double>(k_len);
    for (int32_t i = 0; i < k_len; ++i) {
        const double s = std::sin(kPi * (static_cast<double>(i) + 0.5) / denom);
        w[static_cast<size_t>(i)] = static_cast<float>(s * s);
    }
    return w;
}

bool stitch_latent_segments_f32(
    const std::vector<LatentSegmentTensor>& segments,
    std::vector<float>& out_video_f32,
    std::array<int32_t, 4>& out_vid_shape,
    std::vector<float>& out_audio_f32,
    std::array<int32_t, 3>& out_aud_shape,
    int32_t& out_total_px_frames,
    std::string* err,
    bool enable_cosine_sq_crossfade)
{
    out_video_f32.clear();
    out_audio_f32.clear();
    out_vid_shape = {0, 0, 0, 0};
    out_aud_shape = {0, 0, 0};
    out_total_px_frames = 0;

    if (segments.empty()) {
        return fail(err, "stitch_latent_segments_f32: empty segment list");
    }

    const auto& s0 = segments[0];
    const int32_t vid_c = s0.vid_shape[0];
    const int32_t vid_h = s0.vid_shape[2];
    const int32_t vid_w = s0.vid_shape[3];
    const uint32_t fps = (s0.fps > 0) ? s0.fps : 24u;
    const uint32_t aud_hz = (s0.aud_hz > 0) ? s0.aud_hz : 40u;
    const bool has_audio = (s0.aud_shape[2] > 0);
    const int32_t aud_c = s0.aud_shape[0];
    const int32_t aud_ch = s0.aud_shape[1];

    if (vid_c <= 0 || s0.vid_shape[1] <= 0 || vid_h <= 0 || vid_w <= 0) {
        return fail(err, "stitch_latent_segments_f32: invalid video shape in segment 0");
    }
    if (has_audio && (aud_c <= 0 || aud_ch <= 0)) {
        return fail(err, "stitch_latent_segments_f32: invalid audio shape in segment 0");
    }

    int64_t total_vid_t = 0;
    int64_t total_aud_t = 0;
    std::vector<int32_t> resolved_ov_vid(segments.size(), 0);
    std::vector<int32_t> resolved_ov_aud(segments.size(), 0);

    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& seg = segments[i];
        uint64_t expected_v = 0;
        if (!shape4_numel(seg.vid_shape, expected_v) || seg.video_f32.size() != expected_v) {
            return fail(err, "stitch_latent_segments_f32: video shape/buffer mismatch in segment " + std::to_string(i));
        }
        if (seg.vid_shape[0] != vid_c || seg.vid_shape[2] != vid_h || seg.vid_shape[3] != vid_w) {
            return fail(err, "stitch_latent_segments_f32: video spatial/channel mismatch in segment " + std::to_string(i));
        }
        const uint32_t seg_fps = (seg.fps > 0) ? seg.fps : 24u;
        const uint32_t seg_hz = (seg.aud_hz > 0) ? seg.aud_hz : 40u;
        if (seg_fps != fps || seg_hz != aud_hz) {
            return fail(err, "stitch_latent_segments_f32: fps/aud_hz mismatch in segment " + std::to_string(i));
        }

        const bool seg_has_audio = (seg.aud_shape[2] > 0);
        if (seg_has_audio != has_audio) {
            return fail(err, "stitch_latent_segments_f32: inconsistent audio presence in segment " + std::to_string(i));
        }
        if (has_audio) {
            uint64_t expected_a = 0;
            if (!shape3_numel(seg.aud_shape, expected_a) || seg.audio_f32.size() != expected_a) {
                return fail(err, "stitch_latent_segments_f32: audio shape/buffer mismatch in segment " + std::to_string(i));
            }
            if (seg.aud_shape[0] != aud_c || seg.aud_shape[1] != aud_ch) {
                return fail(err, "stitch_latent_segments_f32: audio channel mismatch in segment " + std::to_string(i));
            }
        }

        if (i == 0) {
            total_vid_t = seg.vid_shape[1];
            total_aud_t = has_audio ? seg.aud_shape[2] : 0;
        } else {
            const int32_t ov_v = seg.overlap_k_lat;
            if (ov_v < 0 || ov_v > total_vid_t || ov_v > seg.vid_shape[1]) {
                return fail(err, "stitch_latent_segments_f32: invalid overlap_k_lat in segment " + std::to_string(i));
            }
            if (ov_v > 0 && (ov_v < H3_RELAY_MIN_PREFIX_K_LAT || !relay_is_phase_locked_k_lat(ov_v))) {
                return fail(err, "stitch_latent_segments_f32: non-phase-locked overlap_k_lat=" +
                                 std::to_string(ov_v) + " in segment " + std::to_string(i));
            }
            resolved_ov_vid[i] = ov_v;
            total_vid_t += (seg.vid_shape[1] - ov_v);

            if (has_audio) {
                const int32_t expected_ov_a = relay_audio_latents_for_video_span(ov_v, fps, aud_hz);
                const int32_t ov_a = (seg.overlap_aud_lat > 0) ? seg.overlap_aud_lat : expected_ov_a;
                if (ov_v > 0 && ov_a != expected_ov_a) {
                    return fail(err, "stitch_latent_segments_f32: audio overlap=" + std::to_string(ov_a) +
                                     " violates phase-lock expected=" + std::to_string(expected_ov_a) +
                                     " for overlap_k_lat=" + std::to_string(ov_v) +
                                     " in segment " + std::to_string(i));
                }
                if (ov_a < 0 || ov_a > total_aud_t || ov_a > seg.aud_shape[2]) {
                    return fail(err, "stitch_latent_segments_f32: invalid overlap_aud_lat in segment " + std::to_string(i));
                }
                resolved_ov_aud[i] = ov_a;
                total_aud_t += (seg.aud_shape[2] - ov_a);
            }
        }
    }

    if (total_vid_t <= 0 || total_vid_t > std::numeric_limits<int32_t>::max() ||
        total_aud_t < 0 || total_aud_t > std::numeric_limits<int32_t>::max()) {
        return fail(err, "stitch_latent_segments_f32: stitched temporal length overflow");
    }

    const int32_t out_vt = static_cast<int32_t>(total_vid_t);
    const int32_t out_at = static_cast<int32_t>(total_aud_t);
    const size_t spatial = static_cast<size_t>(vid_h) * static_cast<size_t>(vid_w);

    out_vid_shape = {vid_c, out_vt, vid_h, vid_w};
    out_video_f32.assign(static_cast<size_t>(vid_c) * static_cast<size_t>(out_vt) * spatial, 0.0f);

    if (has_audio) {
        out_aud_shape = {aud_c, aud_ch, out_at};
        out_audio_f32.assign(static_cast<size_t>(aud_c) * static_cast<size_t>(aud_ch) * static_cast<size_t>(out_at), 0.0f);
    } else {
        out_aud_shape = {aud_c, aud_ch, 0};
    }

    int32_t cursor_vt = 0;
    int32_t cursor_at = 0;

    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& seg = segments[i];
        const int32_t seg_vt = seg.vid_shape[1];
        const int32_t ov_v = resolved_ov_vid[i];

        std::vector<float> w_v;
        if (ov_v > 0) {
            w_v = enable_cosine_sq_crossfade
                ? compute_cosine_sq_blend_weights(ov_v)
                : std::vector<float>(static_cast<size_t>(ov_v), 1.0f);
        }

        for (int32_t c = 0; c < vid_c; ++c) {
            float* out_c = out_video_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(out_vt) * spatial;
            const float* src_c = seg.video_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(seg_vt) * spatial;

            for (int32_t j = 0; j < ov_v; ++j) {
                const float w = w_v[static_cast<size_t>(j)];
                const float one_m_w = 1.0f - w;
                float* dst_f = out_c + static_cast<size_t>(cursor_vt - ov_v + j) * spatial;
                const float* src_f = src_c + static_cast<size_t>(j) * spatial;
                for (size_t s = 0; s < spatial; ++s) {
                    dst_f[s] = one_m_w * dst_f[s] + w * src_f[s];
                }
            }
            const int32_t tail_t = seg_vt - ov_v;
            if (tail_t > 0) {
                std::memcpy(
                    out_c + static_cast<size_t>(cursor_vt) * spatial,
                    src_c + static_cast<size_t>(ov_v) * spatial,
                    static_cast<size_t>(tail_t) * spatial * sizeof(float));
            }
        }
        cursor_vt += (seg_vt - ov_v);

        if (has_audio) {
            const int32_t seg_at = seg.aud_shape[2];
            const int32_t ov_a = resolved_ov_aud[i];
            std::vector<float> w_a;
            if (ov_a > 0) {
                w_a = enable_cosine_sq_crossfade
                    ? compute_cosine_sq_blend_weights(ov_a)
                    : std::vector<float>(static_cast<size_t>(ov_a), 1.0f);
            }
            const int32_t aud_rows = aud_c * aud_ch;
            for (int32_t row = 0; row < aud_rows; ++row) {
                float* out_r = out_audio_f32.data() + static_cast<size_t>(row) * static_cast<size_t>(out_at);
                const float* src_r = seg.audio_f32.data() + static_cast<size_t>(row) * static_cast<size_t>(seg_at);
                for (int32_t j = 0; j < ov_a; ++j) {
                    const float w = w_a[static_cast<size_t>(j)];
                    float& dst_val = out_r[cursor_at - ov_a + j];
                    dst_val = (1.0f - w) * dst_val + w * src_r[j];
                }
                const int32_t tail_a = seg_at - ov_a;
                if (tail_a > 0) {
                    std::memcpy(
                        out_r + cursor_at,
                        src_r + ov_a,
                        static_cast<size_t>(tail_a) * sizeof(float));
                }
            }
            cursor_at += (seg_at - ov_a);
        }
    }

    out_total_px_frames = relay_pixel_frames_h3(out_vt);
    return true;
}

std::vector<int32_t> build_segment_local_rope_time_indices(int32_t t_seg) {
    if (t_seg <= 0) return {};
    std::vector<int32_t> idx(static_cast<size_t>(t_seg));
    for (int32_t i = 0; i < t_seg; ++i) { idx[static_cast<size_t>(i)] = i; }
    return idx;
}

double compute_av_phase_drift_ms(
    int32_t total_vid_t,
    int32_t total_aud_t,
    uint32_t fps,
    uint32_t aud_hz) noexcept
{
    if (fps == 0 || aud_hz == 0 || total_vid_t <= 0) return 0.0;
    const double vid_sec = static_cast<double>(relay_pixel_frames_h3(total_vid_t)) / static_cast<double>(fps);
    const double aud_sec = static_cast<double>(total_aud_t) / static_cast<double>(aud_hz);
    return (aud_sec - vid_sec) * 1000.0;
}

} // namespace r9700::models::h3

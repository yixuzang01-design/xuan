#include "models/h3/h3_image_pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

std::string lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

std::string_view strip_known_prefix(std::string_view k) {
    static constexpr std::string_view kPrefixes[] = {
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "model.",
    };
    for (std::string_view p : kPrefixes) {
        if (k.size() > p.size() && k.substr(0, p.size()) == p) {
            return k.substr(p.size());
        }
    }
    return k;
}

bool parse_indexed_key(std::string_view s, std::string_view prefix, int32_t& out_idx, std::string_view* out_rest = nullptr) {
    if (s.size() <= prefix.size() || s.substr(0, prefix.size()) != prefix) {
        return false;
    }
    size_t i = prefix.size();
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
        return false;
    }
    int64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10 + (s[i] - '0');
        if (v > 1000000) return false;
        ++i;
    }
    if (i >= s.size() || s[i] != '.') {
        return false;
    }
    out_idx = static_cast<int32_t>(v);
    if (out_rest != nullptr) {
        *out_rest = s.substr(i + 1);
    }
    return true;
}

bool contains_forbidden_quant(std::string_view text, std::string* matched_token) {
    const std::string low = lower_ascii(text);
    static constexpr std::string_view kForbidden[] = {
        "int4",
        "uint4",
        "w4a8",
        "w4a4",
        "w4a16",
        "awq",
        "gptq",
        "nf4",
        "nvfp4",
        "mxfp4",
        "fp4",
        "q4_0",
        "q4_k",
    };
    for (std::string_view tok : kForbidden) {
        if (low.find(tok) != std::string::npos) {
            if (matched_token != nullptr) {
                *matched_token = std::string(tok);
            }
            return true;
        }
    }
    return false;
}

bool is_forbidden_safetensor_dtype(std::string_view dtype, std::string* matched_token) {
    const std::string low = lower_ascii(dtype);
    if (low == "i4" || low == "u4" || low == "int4" || low == "uint4" ||
        low == "f4" || low == "fp4" || low == "nf4" || low == "fp4_e2m1" ||
        low == "mxfp4" || low == "nvfp4") {
        if (matched_token != nullptr) {
            *matched_token = std::string(dtype);
        }
        return true;
    }
    return contains_forbidden_quant(dtype, matched_token);
}

bool pread_exact(int fd, void* dst, size_t nbytes, off_t offset, std::string* err) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, out + done, nbytes - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            set_err(err, std::string("pread failed: ") + std::strerror(errno));
            return false;
        }
        if (r == 0) {
            set_err(err, "Unexpected EOF while reading safetensors header");
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

struct HeaderTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

struct MinimalJsonParser {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos < len) {
            const char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos;
            } else {
                break;
            }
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
            const char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                const char esc = s[pos++];
                switch (esc) {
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
                        for (int i = 0; i < 4; ++i) {
                            const char h = s[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + (h - 'a'));
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + (h - 'A'));
                            else return false;
                        }
                        if (cp <= 0x7Fu) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp <= 0x7FFu) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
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

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos >= len || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        uint64_t val = 0;
        while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            const uint64_t d = static_cast<uint64_t>(s[pos++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            val = val * 10ULL + d;
        }
        out = val;
        return true;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        bool neg = false;
        if (pos < len && s[pos] == '-') {
            neg = true;
            ++pos;
        }
        uint64_t u = 0;
        if (!parse_uint64(u)) return false;
        if (neg) {
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) return false;
            out = -static_cast<int64_t>(u);
        } else {
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(u);
        }
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > kMaxDepth) return false;
        skip_ws();
        if (pos >= len) return false;
        const char c = s[pos];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { pos += 4; return true; }
        // Number
        const size_t start = pos;
        if (s[pos] == '-') ++pos;
        bool has_digit = false;
        while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; has_digit = true; }
        if (pos < len && s[pos] == '.') {
            ++pos;
            while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; has_digit = true; }
        }
        if (pos < len && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < len && (s[pos] == '+' || s[pos] == '-')) ++pos;
            bool exp_digit = false;
            while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; exp_digit = true; }
            if (!exp_digit) return false;
        }
        return has_digit && pos > start;
    }
};

bool parse_safetensors_header_json(
    std::string_view header_json,
    std::unordered_map<std::string, HeaderTensorEntry>& out_entries,
    std::unordered_map<std::string, std::string>& out_metadata,
    std::string* err)
{
    out_entries.clear();
    out_metadata.clear();
    MinimalJsonParser p{header_json.data(), header_json.size(), 0};
    if (!p.consume('{')) {
        set_err(err, "Safetensors header is not a JSON object");
        return false;
    }
    if (p.consume('}')) {
        return true;
    }
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':')) {
            set_err(err, "Malformed key in safetensors JSON header");
            return false;
        }
        if (key == "__metadata__") {
            if (p.peek() == 'n') {
                if (!p.skip_value()) {
                    set_err(err, "Malformed null __metadata__ in safetensors header");
                    return false;
                }
            } else {
                if (!p.consume('{')) {
                    set_err(err, "__metadata__ must be a JSON object");
                    return false;
                }
                if (!p.consume('}')) {
                    while (true) {
                        std::string mk, mv;
                        if (!p.parse_string(mk) || !p.consume(':')) {
                            set_err(err, "Malformed __metadata__ key");
                            return false;
                        }
                        if (p.peek() == '"') {
                            if (!p.parse_string(mv)) {
                                set_err(err, "Malformed __metadata__ string value");
                                return false;
                            }
                            out_metadata.emplace(std::move(mk), std::move(mv));
                        } else if (!p.skip_value()) {
                            set_err(err, "Malformed __metadata__ value");
                            return false;
                        }
                        if (p.consume('}')) break;
                        if (!p.consume(',')) {
                            set_err(err, "Expected ',' or '}' in __metadata__");
                            return false;
                        }
                    }
                }
            }
        } else {
            if (!p.consume('{')) {
                set_err(err, "Tensor entry must be a JSON object for key: " + key);
                return false;
            }
            HeaderTensorEntry entry{};
            bool has_dtype = false;
            bool has_shape = false;
            bool has_offsets = false;
            if (!p.consume('}')) {
                while (true) {
                    std::string field;
                    if (!p.parse_string(field) || !p.consume(':')) {
                        set_err(err, "Malformed field in tensor entry: " + key);
                        return false;
                    }
                    if (field == "dtype") {
                        if (!p.parse_string(entry.dtype)) {
                            set_err(err, "Malformed dtype in tensor entry: " + key);
                            return false;
                        }
                        has_dtype = true;
                    } else if (field == "shape") {
                        if (!p.consume('[')) {
                            set_err(err, "Malformed shape array in tensor entry: " + key);
                            return false;
                        }
                        if (!p.consume(']')) {
                            while (true) {
                                int64_t d = 0;
                                if (!p.parse_int64(d) || d < 0) {
                                    set_err(err, "Malformed shape dim in tensor entry: " + key);
                                    return false;
                                }
                                entry.shape.push_back(d);
                                if (p.consume(']')) break;
                                if (!p.consume(',')) {
                                    set_err(err, "Expected ',' or ']' in shape array: " + key);
                                    return false;
                                }
                            }
                        }
                        has_shape = true;
                    } else if (field == "data_offsets") {
                        if (!p.consume('[') ||
                            !p.parse_uint64(entry.offset_begin) ||
                            !p.consume(',') ||
                            !p.parse_uint64(entry.offset_end) ||
                            !p.consume(']')) {
                            set_err(err, "Malformed data_offsets in tensor entry: " + key);
                            return false;
                        }
                        if (entry.offset_end < entry.offset_begin) {
                            set_err(err, "Inverted data_offsets in tensor entry: " + key);
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!p.skip_value()) {
                            set_err(err, "Malformed extra field in tensor entry: " + key);
                            return false;
                        }
                    }
                    if (p.consume('}')) break;
                    if (!p.consume(',')) {
                        set_err(err, "Expected ',' or '}' in tensor entry: " + key);
                        return false;
                    }
                }
            }
            if (!has_dtype || !has_shape || !has_offsets) {
                set_err(err, "Incomplete tensor entry in safetensors header: " + key);
                return false;
            }
            out_entries.emplace(std::move(key), std::move(entry));
        }
        if (p.consume('}')) break;
        if (!p.consume(',')) {
            set_err(err, "Expected ',' or '}' at top level of safetensors header");
            return false;
        }
    }
    return true;
}

bool extract_json_number_field(const std::string& json, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size()) return false;
    char* endp = nullptr;
    const double v = std::strtod(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool extract_json_number_array(const std::string& json, const std::string& key, std::vector<double>& out) {
    out.clear();
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + 1);
    if (pos == std::string::npos) return false;
    const size_t end = json.find(']', pos + 1);
    if (end == std::string::npos) return false;
    const char* cur = json.c_str() + pos + 1;
    const char* stop = json.c_str() + end;
    while (cur < stop) {
        while (cur < stop && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= stop) break;
        char* endp = nullptr;
        const double v = std::strtod(cur, &endp);
        if (endp == cur || !std::isfinite(v)) return false;
        out.push_back(v);
        cur = endp;
    }
    return !out.empty();
}

int32_t pad_even(int32_t dim) {
    return (dim & 1) == 0 ? dim : (dim + 1);
}

std::vector<double> axis_from_sqrt_area(int32_t dim, int32_t patch, double sqrt_area, double scale) {
    const double ratio = static_cast<double>(dim) / sqrt_area;
    const int32_t n = dim / patch;
    const double step = ratio / static_cast<double>(n);
    const double offset = (1.0 - ratio) / 2.0;
    std::vector<double> ax(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        ax[static_cast<size_t>(i)] = (static_cast<double>(i) * step + offset) * scale;
    }
    return ax;
}

// Evaluates the PDD sigma grid linearly in grid index (matching ComfyUI MiniMaxH3ImageModelSampling).
// u = 1.0 -> pdd_grid.front() (1.0), u = 0.0 -> pdd_grid.back() (0.0).
float eval_pdd_grid_linear(const std::vector<float>& grid_desc, double u) {
    const int32_t n = static_cast<int32_t>(grid_desc.size()) - 1;
    if (n <= 0) return 0.0f;
    if (u <= 0.0) return grid_desc.back();
    if (u >= 1.0) return grid_desc.front();
    // pos_desc = (1 - u) * n in [0, n]
    const double pos_desc = (1.0 - u) * static_cast<double>(n);
    const int32_t i = std::clamp(static_cast<int32_t>(std::floor(pos_desc)), 0, n - 1);
    const double frac = std::clamp(pos_desc - static_cast<double>(i), 0.0, 1.0);
    const double s0 = static_cast<double>(grid_desc[static_cast<size_t>(i)]);
    const double s1 = static_cast<double>(grid_desc[static_cast<size_t>(i + 1)]);
    return static_cast<float>(s0 + (s1 - s0) * frac);
}

bool validate_pdd_grid(const std::vector<float>& grid, std::string* err) {
    if (grid.size() < 2) {
        set_err(err, "PDD sigma grid must have at least 2 entries");
        return false;
    }
    for (size_t i = 0; i < grid.size(); ++i) {
        if (!std::isfinite(grid[i]) || grid[i] < 0.0f || grid[i] > 1.0001f) {
            set_err(err, "PDD sigma grid contains out-of-range or non-finite value");
            return false;
        }
        if (i > 0 && !(grid[i] < grid[i - 1])) {
            set_err(err, "PDD sigma grid must be strictly decreasing");
            return false;
        }
    }
    if (std::fabs(grid.back()) > 1e-6f) {
        set_err(err, "PDD sigma grid must terminate at 0.0f");
        return false;
    }
    return true;
}

PddHeadBlendWeights compute_pdd_blend_for_interval(
    const std::vector<float>& pdd_grid,
    int32_t step_index,
    float sigma,
    float sigma_next)
{
    const int32_t n = static_cast<int32_t>(pdd_grid.size()) - 1;
    auto nearest_idx = [&](float s) -> int32_t {
        int32_t best_k = 0;
        double best_diff = std::fabs(static_cast<double>(pdd_grid[0]) - static_cast<double>(s));
        for (int32_t k = 1; k <= n; ++k) {
            const double d = std::fabs(static_cast<double>(pdd_grid[static_cast<size_t>(k)]) - static_cast<double>(s));
            if (d < best_diff) {
                best_diff = d;
                best_k = k;
            }
        }
        return best_k;
    };

    int32_t start = nearest_idx(sigma);
    int32_t stop = nearest_idx(sigma_next);
    start = std::min(start, n - 1);
    stop = std::max(stop, start + 1);
    stop = std::min(stop, n);

    // Matches ComfyUI model.py::_pdd_head:
    //   dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    //   w  = dt / sum(dt)
    //   first = max(start, 1)
    //   W_eff = rows[0] + sum_{k=first}^{stop-1} w[k - start] * rows[k]
    double dt_sum = 0.0;
    std::vector<double> dt(static_cast<size_t>(stop - start), 0.0);
    for (int32_t k = start; k < stop; ++k) {
        const double d = static_cast<double>(pdd_grid[static_cast<size_t>(k)]) -
                         static_cast<double>(pdd_grid[static_cast<size_t>(k + 1)]);
        dt[static_cast<size_t>(k - start)] = std::max(0.0, d);
        dt_sum += dt[static_cast<size_t>(k - start)];
    }

    PddHeadBlendWeights out{};
    out.step_index = step_index;
    out.sigma = sigma;
    out.sigma_next = sigma_next;
    out.start = start;
    out.stop = stop;
    out.block_weights.assign(static_cast<size_t>(n), 0.0f);
    out.block_weights[0] = 1.0f; // Row block 0 is always the base full head.

    const int32_t first = std::max<int32_t>(start, 1);
    for (int32_t k = first; k < stop; ++k) {
        const double wk = (dt_sum > 0.0)
                              ? (dt[static_cast<size_t>(k - start)] / dt_sum)
                              : (1.0 / static_cast<double>(stop - start));
        out.block_weights[static_cast<size_t>(k)] = static_cast<float>(wk);
    }
    return out;
}

} // namespace

// ==========================================================================
// 1. Header-Only H3-Image Checkpoint Probe
// ==========================================================================
bool H3ImageCheckpointProbe::probe_header_json(
    std::string_view header_json,
    std::string_view source_hint,
    H3ImageCheckpointProbe& out,
    std::string* err)
{
    out = H3ImageCheckpointProbe{};
    out.path = std::string(source_hint);
    out.header_bytes = static_cast<uint64_t>(header_json.size());

    std::string bad_tok;
    if (contains_forbidden_quant(source_hint, &bad_tok)) {
        out.has_forbidden_quant = true;
        out.forbidden_quant_token = bad_tok;
        set_err(err, "Forbidden low-bit quantization token '" + bad_tok + "' in checkpoint path: " + out.path);
        return false;
    }

    std::unordered_map<std::string, HeaderTensorEntry> entries;
    std::unordered_map<std::string, std::string> metadata;
    if (!parse_safetensors_header_json(header_json, entries, metadata, err)) {
        return false;
    }
    if (entries.empty()) {
        set_err(err, "Safetensors header contains no tensor entries");
        return false;
    }
    out.num_tensors = static_cast<int32_t>(entries.size());

    for (const auto& [mk, mv] : metadata) {
        if (contains_forbidden_quant(mk, &bad_tok) || contains_forbidden_quant(mv, &bad_tok)) {
            out.has_forbidden_quant = true;
            out.forbidden_quant_token = bad_tok;
            set_err(err, "Forbidden quantization token '" + bad_tok + "' in safetensors metadata '" + mk + "'");
            return false;
        }
    }

    int32_t max_blk = -1;
    int32_t max_refiner = -1;
    int32_t attn_inner = 0;
    bool has_final_video_out_w = false;
    bool has_final_video_out_b = false;
    int32_t final_video_out_bias_len = 0;

    for (const auto& [raw_key, e] : entries) {
        if (contains_forbidden_quant(raw_key, &bad_tok)) {
            out.has_forbidden_quant = true;
            out.forbidden_quant_token = bad_tok;
            set_err(err, "Forbidden quantization token '" + bad_tok + "' in tensor key: " + raw_key);
            return false;
        }
        if (is_forbidden_safetensor_dtype(e.dtype, &bad_tok)) {
            out.has_forbidden_quant = true;
            out.forbidden_quant_token = bad_tok;
            set_err(err, "Forbidden low-bit tensor dtype '" + bad_tok + "' on tensor: " + raw_key);
            return false;
        }
        if (e.dtype == "I8") {
            out.is_int8_quantized = true;
        }

        const std::string_view k = strip_known_prefix(raw_key);
        if (k.find("comfy_quant") != std::string_view::npos) {
            out.has_comfy_quant = true;
        }
        if (k.find("audio_patch_proj") != std::string_view::npos ||
            k.find("final_layer.audio_out") != std::string_view::npos ||
            k.find("audio_out") != std::string_view::npos ||
            k.find("audio_proj") != std::string_view::npos) {
            out.has_audio_stream = true;
        }

        if (k == "adaln_t_table" && e.shape.size() == 2) {
            out.adaln_uses_curve_basis = true;
            out.adaln_curve_grid = static_cast<int32_t>(e.shape[0]);
            if (out.adaln_in_dim == 0) {
                out.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
            }
        }

        int32_t idx = -1;
        std::string_view rest;
        if (parse_indexed_key(k, "blocks.", idx, &rest)) {
            max_blk = std::max(max_blk, idx);
            if (idx == 0) {
                if (rest == "norm1.weight" && e.shape.size() == 1) {
                    out.hidden_size = static_cast<int32_t>(e.shape[0]);
                } else if (rest == "attn.q_norm.weight" && e.shape.size() == 1) {
                    out.head_dim = static_cast<int32_t>(e.shape[0]);
                } else if (rest == "attn.out_proj.weight" && e.shape.size() == 2) {
                    attn_inner = static_cast<int32_t>(e.shape[1]);
                    if (out.hidden_size == 0) out.hidden_size = static_cast<int32_t>(e.shape[0]);
                } else if (rest == "attn.qkv_proj.weight" && e.shape.size() == 2) {
                    if (attn_inner == 0 && (e.shape[0] % 3) == 0) {
                        attn_inner = static_cast<int32_t>(e.shape[0] / 3);
                    }
                    if (out.hidden_size == 0) out.hidden_size = static_cast<int32_t>(e.shape[1]);
                } else if (rest == "mlp.fc2.weight" && e.shape.size() == 2) {
                    out.ffn_size = static_cast<int32_t>(e.shape[1]);
                    if (out.hidden_size == 0) out.hidden_size = static_cast<int32_t>(e.shape[0]);
                } else if (rest == "mlp.fc1.weight" && e.shape.size() == 2 && out.ffn_size == 0) {
                    if ((e.shape[0] % 2) == 0) out.ffn_size = static_cast<int32_t>(e.shape[0] / 2);
                } else if (rest == "adaln_proj.linear.weight" && e.shape.size() == 2) {
                    out.adaln_out_features = static_cast<int32_t>(e.shape[0]);
                    out.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
                }
            }
        }
        if (parse_indexed_key(k, "token_refiner.blocks.", idx)) {
            max_refiner = std::max(max_refiner, idx);
        }
        if (k == "condition_proj.weight" && e.shape.size() == 2) {
            out.text_dim = static_cast<int32_t>(e.shape[1]);
        }
        if (k == "video_patch_proj.weight" && e.shape.size() >= 2) {
            if (e.shape.size() == 5) {
                out.latents_dim = static_cast<int32_t>(e.shape[1]);
                out.patch_size = {
                    static_cast<int32_t>(e.shape[2]),
                    static_cast<int32_t>(e.shape[3]),
                    static_cast<int32_t>(e.shape[4]),
                };
                out.video_patch_dim = out.latents_dim * out.patch_size[0] * out.patch_size[1] * out.patch_size[2];
            } else {
                out.video_patch_dim = static_cast<int32_t>(e.shape[1]);
                if (out.hidden_size == 0) out.hidden_size = static_cast<int32_t>(e.shape[0]);
                if (out.latents_dim == 0 && (out.video_patch_dim % 4) == 0) {
                    out.latents_dim = out.video_patch_dim / 4;
                }
            }
        }
        if (k == "final_layer.video_out.weight" && e.shape.size() == 2) {
            has_final_video_out_w = true;
            out.final_video_out_rows = static_cast<int32_t>(e.shape[0]);
            out.final_video_out_cols = static_cast<int32_t>(e.shape[1]);
        }
        if (k == "final_layer.video_out.bias" && e.shape.size() == 1) {
            has_final_video_out_b = true;
            final_video_out_bias_len = static_cast<int32_t>(e.shape[0]);
        }
        if (k == "final_layer.adaln_proj.linear.weight" && e.shape.size() == 2) {
            out.final_adaln_out_features = static_cast<int32_t>(e.shape[0]);
        }
        if (k == "rope.inv_freq" && e.shape.size() == 1) {
            out.rope_inv_freq_len = static_cast<int32_t>(e.shape[0]);
            out.rot_dim = out.rope_inv_freq_len * 6;
        }
    }

    out.num_layers = (max_blk >= 0) ? (max_blk + 1) : 0;
    out.token_refiner_num_layers = (max_refiner >= 0) ? (max_refiner + 1) : 0;
    if (out.head_dim > 0 && attn_inner > 0 && (attn_inner % out.head_dim) == 0) {
        out.num_heads = attn_inner / out.head_dim;
    }

    // Parse metadata config JSON (e.g. {"transformer": {"pdd_steps": 6, "pdd_sigmas": [...]}}).
    if (auto it = metadata.find("config"); it != metadata.end()) {
        const std::string& cfg_json = it->second;
        double v = 0.0;
        if (extract_json_number_field(cfg_json, "pdd_steps", v)) {
            out.pdd_steps = static_cast<int32_t>(std::llround(v));
        }
        if (extract_json_number_field(cfg_json, "norm_eps", v)) {
            out.norm_eps = static_cast<float>(v);
        }
        if (extract_json_number_field(cfg_json, "qk_norm_eps", v)) {
            out.qk_norm_eps = static_cast<float>(v);
        }
        if (extract_json_number_array(cfg_json, "pdd_sigmas", out.pdd_sigmas_f64)) {
            out.pdd_sigmas.clear();
            out.pdd_sigmas.reserve(out.pdd_sigmas_f64.size());
            for (double s : out.pdd_sigmas_f64) {
                out.pdd_sigmas.push_back(static_cast<float>(s));
            }
        }
    }

    // Core geometry validation.
    if (out.num_layers <= 0 || out.hidden_size <= 0 || out.num_heads <= 0 ||
        out.head_dim <= 0 || out.ffn_size <= 0 || out.video_patch_dim <= 0) {
        set_err(err, "Failed to probe mandatory H3-Image DiT dimensions from safetensors header");
        return false;
    }

    // Image checkpoint must NOT contain audio stream tensors.
    if (out.has_audio_stream) {
        set_err(err, "Checkpoint contains audio stream tensors (expected image-only H3-Image DiT without audio_out)");
        return false;
    }

    // Mandatory full unpruned AdaLN output features: 3 modalities * 6 params * hidden_size.
    const int32_t expected_full_adaln_out = 3 * 6 * out.hidden_size;
    if (out.adaln_out_features <= 0) {
        set_err(err, "Missing blocks.0.adaln_proj.linear.weight in safetensors header");
        return false;
    }
    if ((out.adaln_out_features % (6 * out.hidden_size)) == 0) {
        out.adaln_modalities = out.adaln_out_features / (6 * out.hidden_size);
    }
    out.adaln_is_pruned = (out.adaln_out_features != expected_full_adaln_out);
    if (out.adaln_is_pruned) {
        set_err(err,
                "Pruned AdaLN output features rejected: got " + std::to_string(out.adaln_out_features) +
                ", expected full unpruned 3x6xhidden=" + std::to_string(expected_full_adaln_out));
        return false;
    }

    // Verify final_layer.video_out PDD head bank.
    if (!has_final_video_out_w || out.final_video_out_cols != out.hidden_size) {
        set_err(err, "Missing or incompatible final_layer.video_out.weight");
        return false;
    }
    if (has_final_video_out_b && final_video_out_bias_len != out.final_video_out_rows) {
        set_err(err, "final_layer.video_out.bias length does not match weight rows");
        return false;
    }
    if ((out.final_video_out_rows % out.video_patch_dim) != 0) {
        set_err(err, "final_layer.video_out.weight rows not divisible by video_patch_dim");
        return false;
    }
    const int32_t head_pdd_steps = out.final_video_out_rows / out.video_patch_dim;
    if (out.pdd_steps == 0) {
        out.pdd_steps = head_pdd_steps;
    } else if (out.pdd_steps != head_pdd_steps) {
        set_err(err,
                "Metadata pdd_steps (" + std::to_string(out.pdd_steps) +
                ") disagrees with final_layer.video_out head bank count (" + std::to_string(head_pdd_steps) + ")");
        return false;
    }
    if (out.pdd_steps <= 0) {
        set_err(err, "Invalid pdd_steps <= 0");
        return false;
    }

    if (!out.pdd_sigmas.empty()) {
        if (static_cast<int32_t>(out.pdd_sigmas.size()) != out.pdd_steps + 1) {
            set_err(err,
                    "Metadata pdd_sigmas length (" + std::to_string(out.pdd_sigmas.size()) +
                    ") must equal pdd_steps + 1 (" + std::to_string(out.pdd_steps + 1) + ")");
            return false;
        }
        if (!validate_pdd_grid(out.pdd_sigmas, err)) {
            return false;
        }
    }

    return true;
}

bool H3ImageCheckpointProbe::probe_file(
    const std::string& safetensors_path,
    H3ImageCheckpointProbe& out,
    std::string* err)
{
    out = H3ImageCheckpointProbe{};
    out.path = safetensors_path;

    std::string bad_tok;
    if (contains_forbidden_quant(safetensors_path, &bad_tok)) {
        out.has_forbidden_quant = true;
        out.forbidden_quant_token = bad_tok;
        set_err(err, "Forbidden low-bit quantization token '" + bad_tok + "' in checkpoint path: " + safetensors_path);
        return false;
    }

    const int raw_fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (raw_fd < 0) {
        set_err(err, "Failed to open safetensors file '" + safetensors_path + "': " + std::strerror(errno));
        return false;
    }
    ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        set_err(err, std::string("fstat failed: ") + std::strerror(errno));
        return false;
    }
    if (st.st_size < 8) {
        set_err(err, "Safetensors file smaller than 8-byte header length prefix");
        return false;
    }

    uint64_t header_len = 0;
    if (!pread_exact(fd.fd, &header_len, sizeof(header_len), 0, err)) {
        return false;
    }
    constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
    if (header_len == 0 || header_len > kMaxHeaderBytes ||
        static_cast<uint64_t>(st.st_size) < 8ULL + header_len) {
        set_err(err, "Invalid safetensors header length: " + std::to_string(header_len));
        return false;
    }

    std::string header_json(static_cast<size_t>(header_len), '\0');
    if (!pread_exact(fd.fd, header_json.data(), static_cast<size_t>(header_len), 8, err)) {
        return false;
    }

    if (!probe_header_json(header_json, safetensors_path, out, err)) {
        return false;
    }

    // Secondary redline: if small blocks.0.*.comfy_quant UTF-8 descriptor tensors exist,
    // inspect them via pread (a few dozen bytes each) so an INT4/W4A8 file with a generic
    // filename is still caught without ever reading bulk tensor weights.
    if (out.has_comfy_quant) {
        std::unordered_map<std::string, HeaderTensorEntry> entries;
        std::unordered_map<std::string, std::string> metadata;
        if (parse_safetensors_header_json(header_json, entries, metadata, nullptr)) {
            const uint64_t data_base = 8ULL + header_len;
            int checked = 0;
            for (const auto& [raw_key, e] : entries) {
                if (checked >= 8) break;
                if (e.dtype != "U8") continue;
                const std::string_view k = strip_known_prefix(raw_key);
                if (k.find("blocks.0.") != 0 || k.find(".comfy_quant") == std::string_view::npos) continue;
                const uint64_t nbytes = e.offset_end - e.offset_begin;
                if (nbytes == 0 || nbytes > 4096ULL) continue;
                if (data_base + e.offset_end > static_cast<uint64_t>(st.st_size)) continue;
                std::string qjson(static_cast<size_t>(nbytes), '\0');
                if (!pread_exact(fd.fd, qjson.data(), static_cast<size_t>(nbytes),
                                 static_cast<off_t>(data_base + e.offset_begin), err)) {
                    return false;
                }
                if (contains_forbidden_quant(qjson, &bad_tok)) {
                    out.has_forbidden_quant = true;
                    out.forbidden_quant_token = bad_tok;
                    set_err(err, "Forbidden quantization token '" + bad_tok + "' inside comfy_quant tensor '" + raw_key + "'");
                    return false;
                }
                ++checked;
            }
        }
    }

    return true;
}

bool probe_h3_image_checkpoint(
    const std::string& safetensors_path,
    H3ImageCheckpointProbe& out,
    std::string* err)
{
    return H3ImageCheckpointProbe::probe_file(safetensors_path, out, err);
}

// ==========================================================================
// 2. 6-Step PDD Scheduler & _pdd_head Weight Bank Blending
// ==========================================================================
float compute_h3_dynamic_shift_mu(
    const H3PddScheduleConfig& cfg,
    int32_t latent_h,
    int32_t latent_w)
{
    const int32_t ph = pad_even(std::max<int32_t>(1, latent_h));
    const int32_t pw = pad_even(std::max<int32_t>(1, latent_w));
    const double n_tok = static_cast<double>((ph / kH3ImageSpatialPatch) * (pw / kH3ImageSpatialPatch));
    const double n0 = static_cast<double>(cfg.ref_tokens_min);
    const double n1 = static_cast<double>(cfg.ref_tokens_max);
    double t = 0.0;
    if (n1 > n0) {
        t = std::clamp((n_tok - n0) / (n1 - n0), 0.0, 1.0);
    }
    const double mu = static_cast<double>(cfg.mu_base) +
                      (static_cast<double>(cfg.mu_max) - static_cast<double>(cfg.mu_base)) * t;
    return static_cast<float>(mu);
}

float apply_flow_time_shift_f32(float sigma, float mu) {
    if (sigma <= 0.0f) return 0.0f;
    if (sigma >= 1.0f) return 1.0f;
    if (!std::isfinite(mu) || mu <= 0.0f) return sigma;
    if (std::fabs(mu - 1.0f) < 1e-7f) return sigma;
    const double s = static_cast<double>(sigma);
    const double m = static_cast<double>(mu);
    return static_cast<float>((m * s) / (1.0 + (m - 1.0) * s));
}

bool build_h3_pdd_schedule(
    const H3PddScheduleConfig& cfg,
    int32_t latent_h,
    int32_t latent_w,
    std::vector<float>& out_sigmas,
    std::vector<PddHeadBlendWeights>& out_head_spans,
    std::string* err)
{
    out_sigmas.clear();
    out_head_spans.clear();

    if (latent_h <= 0 || latent_w <= 0) {
        set_err(err, "latent_h and latent_w must be positive");
        return false;
    }
    if ((latent_h % kH3ImageSpatialPatch) != 0 || (latent_w % kH3ImageSpatialPatch) != 0) {
        set_err(err,
                "H3-Image target latent dimensions (" + std::to_string(latent_h) + "x" +
                std::to_string(latent_w) + ") must be even (pixel width % 32 == 0 && height % 32 == 0)");
        return false;
    }
    if (cfg.steps <= 0) {
        set_err(err, "steps must be positive");
        return false;
    }
    if (!std::isfinite(cfg.denoise) || cfg.denoise <= 0.0f || cfg.denoise > 1.0f) {
        set_err(err, "denoise must be finite and in (0, 1]");
        return false;
    }

    // Resolve reference PDD grid (checkpoint-probed or default canonical 6-step grid).
    std::vector<float> pdd_grid;
    if (!cfg.checkpoint_pdd_sigmas.empty()) {
        pdd_grid = cfg.checkpoint_pdd_sigmas;
    } else {
        pdd_grid.assign(kH3ImageDefaultPddSigmas.begin(), kH3ImageDefaultPddSigmas.end());
    }
    if (!validate_pdd_grid(pdd_grid, err)) {
        return false;
    }
    const int32_t pdd_steps = static_cast<int32_t>(pdd_grid.size()) - 1;

    // Step 1: Build full-denoise schedule of length cfg.steps + 1.
    std::vector<float> full_sigmas;
    full_sigmas.reserve(static_cast<size_t>(cfg.steps) + 1);

    if (cfg.mode == H3ScheduleMode::PDD_IMAGE_6STEP) {
        if (cfg.steps == pdd_steps) {
            // Exact bit-identical hit on checkpoint PDD grid.
            full_sigmas = pdd_grid;
        } else {
            for (int32_t i = 0; i < cfg.steps; ++i) {
                const double u = 1.0 - static_cast<double>(i) / static_cast<double>(cfg.steps);
                full_sigmas.push_back(eval_pdd_grid_linear(pdd_grid, u));
            }
            full_sigmas.push_back(0.0f);
        }
        if (cfg.enable_dynamic_shift) {
            const float mu = compute_h3_dynamic_shift_mu(cfg, latent_h, latent_w);
            for (float& s : full_sigmas) {
                s = apply_flow_time_shift_f32(s, mu);
            }
        }
    } else if (cfg.mode == H3ScheduleMode::DiscreteFlow) {
        const float mu = cfg.enable_dynamic_shift
                             ? compute_h3_dynamic_shift_mu(cfg, latent_h, latent_w)
                             : cfg.mu_base;
        for (int32_t i = 0; i < cfg.steps; ++i) {
            const float base = static_cast<float>(1.0 - static_cast<double>(i) / static_cast<double>(cfg.steps));
            full_sigmas.push_back(apply_flow_time_shift_f32(base, mu));
        }
        full_sigmas.push_back(0.0f);
    } else {
        set_err(err, "Unsupported H3ScheduleMode");
        return false;
    }
    full_sigmas.back() = 0.0f;

    // Step 2: Apply --denoise d in (0, 1] start truncation while preserving exact 0.0f endpoint.
    if (cfg.denoise >= 1.0f - 1e-6f) {
        out_sigmas = std::move(full_sigmas);
    } else {
        const double pos_from_top = (1.0 - static_cast<double>(cfg.denoise)) * static_cast<double>(cfg.steps);
        const int32_t idx = std::clamp(static_cast<int32_t>(std::floor(pos_from_top)), 0, cfg.steps - 1);
        const double frac = std::clamp(pos_from_top - static_cast<double>(idx), 0.0, 1.0);

        if (frac <= 1e-6) {
            out_sigmas.assign(full_sigmas.begin() + idx, full_sigmas.end());
        } else {
            const double s0 = static_cast<double>(full_sigmas[static_cast<size_t>(idx)]);
            const double s1 = static_cast<double>(full_sigmas[static_cast<size_t>(idx + 1)]);
            const float sigma_start = static_cast<float>(s0 + (s1 - s0) * frac);
            out_sigmas.reserve(static_cast<size_t>(cfg.steps - idx) + 1);
            out_sigmas.push_back(sigma_start);
            for (int32_t k = idx + 1; k <= cfg.steps; ++k) {
                out_sigmas.push_back(full_sigmas[static_cast<size_t>(k)]);
            }
        }
        out_sigmas.back() = 0.0f;
    }

    if (out_sigmas.size() < 2) {
        set_err(err, "Generated sigma schedule has fewer than 2 points");
        return false;
    }
    for (size_t i = 1; i < out_sigmas.size(); ++i) {
        if (!(out_sigmas[i] < out_sigmas[i - 1])) {
            set_err(err, "Generated sigma schedule is not strictly decreasing");
            return false;
        }
    }

    // Step 3: Compute per-step _pdd_head blend weights against the checkpoint PDD grid.
    const int32_t num_steps = static_cast<int32_t>(out_sigmas.size()) - 1;
    out_head_spans.reserve(static_cast<size_t>(num_steps));
    for (int32_t i = 0; i < num_steps; ++i) {
        out_head_spans.push_back(compute_pdd_blend_for_interval(
            pdd_grid, i, out_sigmas[static_cast<size_t>(i)], out_sigmas[static_cast<size_t>(i + 1)]));
    }

    return true;
}

bool blend_pdd_head_weights_f32(
    const float* weight_bank,
    const float* bias_bank,
    int32_t pdd_steps,
    int32_t out_dim,
    int32_t in_dim,
    const PddHeadBlendWeights& blend,
    float* out_weight,
    float* out_bias,
    std::string* err)
{
    if (weight_bank == nullptr || out_weight == nullptr) {
        set_err(err, "weight_bank and out_weight must be non-null");
        return false;
    }
    if (pdd_steps <= 0 || out_dim <= 0 || in_dim <= 0) {
        set_err(err, "pdd_steps, out_dim, and in_dim must be positive");
        return false;
    }
    if (static_cast<int32_t>(blend.block_weights.size()) != pdd_steps) {
        set_err(err, "blend.block_weights length must equal pdd_steps");
        return false;
    }
    if (std::fabs(blend.block_weights[0] - 1.0f) > 1e-6f) {
        set_err(err, "blend.block_weights[0] must be 1.0f (base full head)");
        return false;
    }

    const size_t block_w_elems = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    const size_t block_b_elems = static_cast<size_t>(out_dim);

    // Initialize from row block 0 (full base head).
    std::memcpy(out_weight, weight_bank, block_w_elems * sizeof(float));
    if (out_bias != nullptr) {
        if (bias_bank != nullptr) {
            std::memcpy(out_bias, bias_bank, block_b_elems * sizeof(float));
        } else {
            std::memset(out_bias, 0, block_b_elems * sizeof(float));
        }
    }

    // Accumulate weighted delta blocks 1 .. pdd_steps - 1.
    for (int32_t k = 1; k < pdd_steps; ++k) {
        const float wk = blend.block_weights[static_cast<size_t>(k)];
        if (wk == 0.0f) continue;
        const float* src_w = weight_bank + static_cast<size_t>(k) * block_w_elems;
        for (size_t i = 0; i < block_w_elems; ++i) {
            out_weight[i] += wk * src_w[i];
        }
        if (out_bias != nullptr && bias_bank != nullptr) {
            const float* src_b = bias_bank + static_cast<size_t>(k) * block_b_elems;
            for (size_t i = 0; i < block_b_elems; ++i) {
                out_bias[i] += wk * src_b[i];
            }
        }
    }
    return true;
}

// ==========================================================================
// 3. --ref Multi-Reference Image KV PackedLayout Planner
// ==========================================================================
bool build_h3_image_ref_layout(
    int32_t text_len,
    int32_t target_lat_h,
    int32_t target_lat_w,
    const std::vector<std::pair<int32_t, int32_t>>& ref_latent_shapes,
    H3ImageRefLayout& out_layout,
    std::string* err)
{
    out_layout = H3ImageRefLayout{};

    if (text_len <= 0) {
        set_err(err, "text_len must be positive");
        return false;
    }
    if (target_lat_h <= 0 || target_lat_w <= 0) {
        set_err(err, "target_lat_h and target_lat_w must be positive");
        return false;
    }
    if ((target_lat_h % kH3ImageSpatialPatch) != 0 || (target_lat_w % kH3ImageSpatialPatch) != 0) {
        set_err(err,
                "H3-Image target latent dimensions (" + std::to_string(target_lat_h) + "x" +
                std::to_string(target_lat_w) + ") must be even (pixel width % 32 == 0 && height % 32 == 0)");
        return false;
    }
    if (static_cast<int32_t>(ref_latent_shapes.size()) > H3ImageRequest::kMaxRefImages) {
        set_err(err,
                "Too many reference images: " + std::to_string(ref_latent_shapes.size()) +
                " (max " + std::to_string(H3ImageRequest::kMaxRefImages) + ")");
        return false;
    }
    for (size_t r = 0; r < ref_latent_shapes.size(); ++r) {
        if (ref_latent_shapes[r].first <= 0 || ref_latent_shapes[r].second <= 0) {
            set_err(err, "Reference image #" + std::to_string(r + 1) + " latent shape must be positive");
            return false;
        }
    }

    const int32_t target_ph = pad_even(target_lat_h);
    const int32_t target_pw = pad_even(target_lat_w);
    const int32_t target_tokens = (target_ph / kH3ImageSpatialPatch) * (target_pw / kH3ImageSpatialPatch);

    int32_t total_ref_tokens = 0;
    std::vector<std::pair<int32_t, int32_t>> ref_padded;
    ref_padded.reserve(ref_latent_shapes.size());
    for (const auto& [rh, rw] : ref_latent_shapes) {
        const int32_t prh = pad_even(rh);
        const int32_t prw = pad_even(rw);
        ref_padded.emplace_back(prh, prw);
        total_ref_tokens += (prh / kH3ImageSpatialPatch) * (prw / kH3ImageSpatialPatch);
    }

    const int32_t total_tokens = text_len + total_ref_tokens + target_tokens;
    out_layout.text_len = text_len;
    out_layout.target_orig_h = target_lat_h;
    out_layout.target_orig_w = target_lat_w;
    out_layout.target_padded_h = target_ph;
    out_layout.target_padded_w = target_pw;
    out_layout.target_latent_t = 1;
    out_layout.num_refs = static_cast<int32_t>(ref_latent_shapes.size());
    out_layout.total_tokens = total_tokens;
    out_layout.ref_cond_timestep_anchor = kH3ImageRefCondTimestep;

    out_layout.segments.reserve(ref_latent_shapes.size() + 2);
    out_layout.position_ids.reserve(static_cast<size_t>(total_tokens));
    out_layout.img_pos.reserve(static_cast<size_t>(total_ref_tokens + target_tokens));
    out_layout.img_update.reserve(static_cast<size_t>(total_ref_tokens + target_tokens));

    // Segment 0: Text tokens [0, text_len), position_ids = (i, 0, 0), SEG_TAG["text"] = 1.
    int32_t row = 0;
    out_layout.segments.push_back(H3ImageLayoutSegment{
        0, text_len, H3ImageSegmentKind::Text, 0, 1, 0, 0, 0, 0, 0.0
    });
    for (int32_t i = 0; i < text_len; ++i) {
        out_layout.position_ids.push_back({static_cast<double>(i), 0.0, 0.0});
    }
    row += text_len;

    // Segments 1..K: Reference images, each advancing t cursor by +1.0, SEG_TAG["ref_img"] = 0.
    double cursor = static_cast<double>(text_len);
    for (size_t r = 0; r < ref_latent_shapes.size(); ++r) {
        const int32_t orig_h = ref_latent_shapes[r].first;
        const int32_t orig_w = ref_latent_shapes[r].second;
        const int32_t prh = ref_padded[r].first;
        const int32_t prw = ref_padded[r].second;
        const double sqrt_area = std::sqrt(static_cast<double>(prh) * static_cast<double>(prw));
        const auto h_ax = axis_from_sqrt_area(prh, kH3ImageSpatialPatch, sqrt_area, kH3ImageCoordScale);
        const auto w_ax = axis_from_sqrt_area(prw, kH3ImageSpatialPatch, sqrt_area, kH3ImageCoordScale);
        const int32_t n = static_cast<int32_t>(h_ax.size() * w_ax.size());

        out_layout.segments.push_back(H3ImageLayoutSegment{
            row, row + n, H3ImageSegmentKind::RefImage, static_cast<int32_t>(r), 0,
            orig_h, orig_w, prh, prw, cursor
        });
        for (double hc : h_ax) {
            for (double wc : w_ax) {
                out_layout.position_ids.push_back({cursor, hc, wc});
            }
        }
        for (int32_t j = 0; j < n; ++j) {
            out_layout.img_pos.push_back(row + j);
            out_layout.img_update.push_back(0);
        }
        row += n;
        cursor += 1.0;
    }

    // Final segment: Target image (T_lat = 1) placed last, SEG_TAG["video"] = 0.
    {
        const double sqrt_area = std::sqrt(static_cast<double>(target_ph) * static_cast<double>(target_pw));
        const auto h_ax = axis_from_sqrt_area(target_ph, kH3ImageSpatialPatch, sqrt_area, kH3ImageCoordScale);
        const auto w_ax = axis_from_sqrt_area(target_pw, kH3ImageSpatialPatch, sqrt_area, kH3ImageCoordScale);
        const int32_t n = static_cast<int32_t>(h_ax.size() * w_ax.size());

        out_layout.target_segment_index = static_cast<int32_t>(out_layout.segments.size());
        out_layout.segments.push_back(H3ImageLayoutSegment{
            row, row + n, H3ImageSegmentKind::TargetImage, 0, 0,
            target_lat_h, target_lat_w, target_ph, target_pw, cursor
        });
        for (double hc : h_ax) {
            for (double wc : w_ax) {
                out_layout.position_ids.push_back({cursor, hc, wc});
            }
        }
        for (int32_t j = 0; j < n; ++j) {
            out_layout.img_pos.push_back(row + j);
            out_layout.img_update.push_back(1);
        }
        row += n;
    }

    return row == total_tokens;
}

bool build_h3_image_step_timesteps(
    const H3ImageRefLayout& layout,
    float sigma,
    H3ImageStepTimesteps& out_ts,
    std::string* err)
{
    out_ts = H3ImageStepTimesteps{};
    if (layout.segments.empty() || layout.target_segment_index < 0) {
        set_err(err, "Invalid empty H3ImageRefLayout");
        return false;
    }
    if (!std::isfinite(sigma) || sigma < 0.0f || sigma > 1.0001f) {
        set_err(err, "sigma must be finite and in [0, 1]");
        return false;
    }

    const float t_target = std::clamp(1.0f - sigma, 0.0f, 1.0f);
    const float t_ref = std::max(t_target, layout.ref_cond_timestep_anchor);

    out_ts.sigma = sigma;
    out_ts.t_target = t_target;
    out_ts.t_text = t_target;
    out_ts.t_ref = t_ref;

    if (layout.num_refs == 0) {
        out_ts.unique_t = {t_target};
        out_ts.idx_target = 0;
        out_ts.idx_ref = -1;
    } else if (std::fabs(t_ref - t_target) <= 1e-7f) {
        out_ts.unique_t = {t_target};
        out_ts.idx_target = 0;
        out_ts.idx_ref = 0;
    } else {
        // t_target < t_ref because t_ref = max(t_target, anchor)
        out_ts.unique_t = {t_target, t_ref};
        out_ts.idx_target = 0;
        out_ts.idx_ref = 1;
    }

    out_ts.mod_segments.reserve(layout.segments.size());
    for (const auto& seg : layout.segments) {
        const int32_t t_idx = (seg.kind == H3ImageSegmentKind::RefImage) ? out_ts.idx_ref : out_ts.idx_target;
        out_ts.mod_segments.push_back(H3ImageModSegment{
            seg.start,
            seg.stop,
            t_idx * 3 + seg.modality_tag,
        });
    }
    return true;
}

// ==========================================================================
// 4. Latent Mask Synchronous Trajectory Inpainter
// ==========================================================================
bool H3LatentMaskInpainter::downsample_mask_area_soft_dilate(
    const float* m_px,
    int32_t px_h,
    int32_t px_w,
    int32_t lat_h,
    int32_t lat_w,
    int32_t latent_soft_dilate_cells,
    std::vector<float>& out_m_lat,
    std::string* err)
{
    out_m_lat.clear();
    if (m_px == nullptr) {
        set_err(err, "m_px must be non-null");
        return false;
    }
    if (px_h <= 0 || px_w <= 0 || lat_h <= 0 || lat_w <= 0) {
        set_err(err, "Pixel and latent dimensions must be positive");
        return false;
    }
    if ((px_h % 32) != 0 || (px_w % 32) != 0) {
        set_err(err,
                "H3-Image mask pixel dimensions (" + std::to_string(px_w) + "x" +
                std::to_string(px_h) + ") must satisfy width % 32 == 0 && height % 32 == 0");
        return false;
    }
    if ((lat_h % kH3ImageSpatialPatch) != 0 || (lat_w % kH3ImageSpatialPatch) != 0) {
        set_err(err,
                "H3-Image latent mask dimensions (" + std::to_string(lat_w) + "x" +
                std::to_string(lat_h) + ") must be even (pixel width % 32 == 0 && height % 32 == 0)");
        return false;
    }
    if (latent_soft_dilate_cells < 0) {
        set_err(err, "latent_soft_dilate_cells must be >= 0");
        return false;
    }

    // Stage A: Exact Area downsampling from [px_h, px_w] to [lat_h, lat_w].
    std::vector<float> area(static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w), 0.0f);
    const double scale_y = static_cast<double>(px_h) / static_cast<double>(lat_h);
    const double scale_x = static_cast<double>(px_w) / static_cast<double>(lat_w);

    for (int32_t ly = 0; ly < lat_h; ++ly) {
        const double y0 = static_cast<double>(ly) * scale_y;
        const double y1 = static_cast<double>(ly + 1) * scale_y;
        const int32_t py_beg = std::clamp(static_cast<int32_t>(std::floor(y0)), 0, px_h - 1);
        const int32_t py_end = std::clamp(static_cast<int32_t>(std::ceil(y1)), py_beg + 1, px_h);

        for (int32_t lx = 0; lx < lat_w; ++lx) {
            const double x0 = static_cast<double>(lx) * scale_x;
            const double x1 = static_cast<double>(lx + 1) * scale_x;
            const int32_t px_beg = std::clamp(static_cast<int32_t>(std::floor(x0)), 0, px_w - 1);
            const int32_t px_end = std::clamp(static_cast<int32_t>(std::ceil(x1)), px_beg + 1, px_w);

            double acc = 0.0;
            double wsum = 0.0;
            for (int32_t py = py_beg; py < py_end; ++py) {
                const double wy = std::min(y1, static_cast<double>(py + 1)) - std::max(y0, static_cast<double>(py));
                if (wy <= 0.0) continue;
                const float* row_ptr = m_px + static_cast<size_t>(py) * static_cast<size_t>(px_w);
                for (int32_t px = px_beg; px < px_end; ++px) {
                    const double wx = std::min(x1, static_cast<double>(px + 1)) - std::max(x0, static_cast<double>(px));
                    if (wx <= 0.0) continue;
                    const double w = wx * wy;
                    const float mv = std::clamp(row_ptr[px], 0.0f, 1.0f);
                    acc += w * static_cast<double>(mv);
                    wsum += w;
                }
            }
            const float val = (wsum > 0.0) ? std::clamp(static_cast<float>(acc / wsum), 0.0f, 1.0f) : 0.0f;
            area[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)] = val;
        }
    }

    if (latent_soft_dilate_cells == 0) {
        out_m_lat = std::move(area);
        return true;
    }

    // Stage B: Isotropic distance-weighted soft dilation of radius r = latent_soft_dilate_cells.
    // Weight w(dy, dx) = max(0, 1 - sqrt(dy^2 + dx^2) / (r + 1)).
    // Guarantees: dilated >= area everywhere, exact 1 preserved, exact 0 preserved beyond radius r.
    const int32_t r = latent_soft_dilate_cells;
    const int32_t kside = 2 * r + 1;
    std::vector<float> kernel(static_cast<size_t>(kside) * static_cast<size_t>(kside), 0.0f);
    const double denom = static_cast<double>(r + 1);
    for (int32_t dy = -r; dy <= r; ++dy) {
        for (int32_t dx = -r; dx <= r; ++dx) {
            const double dist = std::sqrt(static_cast<double>(dy * dy + dx * dx));
            const double w = std::max(0.0, 1.0 - dist / denom);
            kernel[static_cast<size_t>(dy + r) * static_cast<size_t>(kside) + static_cast<size_t>(dx + r)] =
                static_cast<float>(w);
        }
    }

    out_m_lat.resize(area.size());
    for (int32_t ly = 0; ly < lat_h; ++ly) {
        for (int32_t lx = 0; lx < lat_w; ++lx) {
            float best = area[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)];
            const int32_t ny_beg = std::max<int32_t>(0, ly - r);
            const int32_t ny_end = std::min<int32_t>(lat_h - 1, ly + r);
            const int32_t nx_beg = std::max<int32_t>(0, lx - r);
            const int32_t nx_end = std::min<int32_t>(lat_w - 1, lx + r);
            for (int32_t ny = ny_beg; ny <= ny_end; ++ny) {
                const int32_t ky = (ny - ly) + r;
                const size_t row_off = static_cast<size_t>(ny) * static_cast<size_t>(lat_w);
                const size_t krow_off = static_cast<size_t>(ky) * static_cast<size_t>(kside);
                for (int32_t nx = nx_beg; nx <= nx_end; ++nx) {
                    const int32_t kx = (nx - lx) + r;
                    const float cand = kernel[krow_off + static_cast<size_t>(kx)] * area[row_off + static_cast<size_t>(nx)];
                    if (cand > best) best = cand;
                }
            }
            out_m_lat[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)] =
                std::clamp(best, 0.0f, 1.0f);
        }
    }
    return true;
}

bool H3LatentMaskInpainter::apply_latent_mask_step(
    const float* z_pred_next,
    const float* z_canvas_clean,
    const float* eps_0,
    const float* m_lat,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    float sigma_next,
    float* z_out,
    std::string* err)
{
    if (z_pred_next == nullptr || z_canvas_clean == nullptr || eps_0 == nullptr ||
        m_lat == nullptr || z_out == nullptr) {
        set_err(err, "Null pointer passed to apply_latent_mask_step");
        return false;
    }
    if (channels <= 0 || lat_h <= 0 || lat_w <= 0) {
        set_err(err, "channels, lat_h, and lat_w must be positive");
        return false;
    }
    if (!std::isfinite(sigma_next) || sigma_next < 0.0f || sigma_next > 1.0f) {
        set_err(err, "sigma_next must be finite and in [0, 1]");
        return false;
    }

    const size_t hw = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    const float one_minus_sigma = 1.0f - sigma_next;
    for (int32_t c = 0; c < channels; ++c) {
        const size_t base = static_cast<size_t>(c) * hw;
        const float* zp = z_pred_next + base;
        const float* z0 = z_canvas_clean + base;
        const float* e0 = eps_0 + base;
        float* zo = z_out + base;
        for (size_t i = 0; i < hw; ++i) {
            const float m = std::clamp(m_lat[i], 0.0f, 1.0f);
            const float z_orig = one_minus_sigma * z0[i] + sigma_next * e0[i];
            zo[i] = m * zp[i] + (1.0f - m) * z_orig;
        }
    }
    return true;
}

bool H3LatentMaskInpainter::apply_latent_mask_step(
    const std::vector<float>& z_pred_next,
    const std::vector<float>& z_canvas_clean,
    const std::vector<float>& eps_0,
    const std::vector<float>& m_lat,
    float sigma_next,
    std::vector<float>& z_out,
    std::string* err)
{
    if (m_lat.empty() || z_pred_next.empty()) {
        set_err(err, "Empty latent or mask vector");
        return false;
    }
    if (z_canvas_clean.size() != z_pred_next.size() || eps_0.size() != z_pred_next.size()) {
        set_err(err, "z_pred_next, z_canvas_clean, and eps_0 must have identical sizes");
        return false;
    }
    if ((z_pred_next.size() % m_lat.size()) != 0) {
        set_err(err, "Latent element count must be a multiple of m_lat size");
        return false;
    }
    const int32_t channels = static_cast<int32_t>(z_pred_next.size() / m_lat.size());
    const int32_t hw = static_cast<int32_t>(m_lat.size());
    z_out.resize(z_pred_next.size());
    return apply_latent_mask_step(
        z_pred_next.data(), z_canvas_clean.data(), eps_0.data(), m_lat.data(),
        channels, 1, hw, sigma_next, z_out.data(), err);
}

bool H3LatentMaskInpainter::initialize(
    const float* m_px,
    int32_t px_h,
    int32_t px_w,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    int32_t latent_soft_dilate_cells,
    const float* z_canvas_clean,
    const float* eps_0,
    std::string* err)
{
    initialized_ = false;
    if (channels <= 0 || z_canvas_clean == nullptr || eps_0 == nullptr) {
        set_err(err, "Invalid channels or null z_canvas_clean/eps_0");
        return false;
    }
    std::vector<float> m_lat;
    if (!downsample_mask_area_soft_dilate(
            m_px, px_h, px_w, lat_h, lat_w, latent_soft_dilate_cells, m_lat, err)) {
        return false;
    }
    const size_t total = static_cast<size_t>(channels) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    channels_ = channels;
    lat_h_ = lat_h;
    lat_w_ = lat_w;
    m_lat_ = std::move(m_lat);
    z_canvas_clean_.assign(z_canvas_clean, z_canvas_clean + total);
    eps_0_.assign(eps_0, eps_0 + total);
    initialized_ = true;
    return true;
}

bool H3LatentMaskInpainter::build_initial_latent(
    float sigma_start,
    std::vector<float>& z_init_out,
    std::string* err) const
{
    if (!initialized_) {
        set_err(err, "H3LatentMaskInpainter is not initialized");
        return false;
    }
    if (!std::isfinite(sigma_start) || sigma_start < 0.0f || sigma_start > 1.0f) {
        set_err(err, "sigma_start must be finite and in [0, 1]");
        return false;
    }
    const float one_minus = 1.0f - sigma_start;
    z_init_out.resize(z_canvas_clean_.size());
    for (size_t i = 0; i < z_canvas_clean_.size(); ++i) {
        z_init_out[i] = one_minus * z_canvas_clean_[i] + sigma_start * eps_0_[i];
    }
    return true;
}

bool H3LatentMaskInpainter::step(
    const float* z_pred_next,
    float sigma_next,
    float* z_out,
    std::string* err) const
{
    if (!initialized_) {
        set_err(err, "H3LatentMaskInpainter is not initialized");
        return false;
    }
    return apply_latent_mask_step(
        z_pred_next, z_canvas_clean_.data(), eps_0_.data(), m_lat_.data(),
        channels_, lat_h_, lat_w_, sigma_next, z_out, err);
}

} // namespace r9700::models::h3

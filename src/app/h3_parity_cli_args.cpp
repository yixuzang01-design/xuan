#include "app/h3_parity_cli_args.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_latent_relay.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace r9700::app {
namespace {

using namespace r9700::models::h3;

void set_err(std::string* err, std::string msg) { if (err != nullptr) *err = std::move(msg); }

std::string trim_copy(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}
bool parse_i64(std::string_view sv, int64_t& out) {
    std::string s = trim_copy(sv); char* ep = nullptr;
    if (s.empty()) return false;
    long long v = std::strtoll(s.c_str(), &ep, 10);
    if (ep == s.c_str() || *ep != '\0') return false;
    out = static_cast<int64_t>(v); return true;
}
bool parse_i32(std::string_view sv, int32_t& out) {
    int64_t v = 0;
    if (!parse_i64(sv, v) || v < -2147483647LL || v > 2147483647LL) return false;
    out = static_cast<int32_t>(v); return true;
}
bool parse_f32(std::string_view sv, float& out) {
    std::string s = trim_copy(sv); char* ep = nullptr;
    if (s.empty()) return false;
    float v = std::strtof(s.c_str(), &ep);
    if (ep == s.c_str() || *ep != '\0' || !std::isfinite(v)) return false;
    out = v; return true;
}

bool apply_res_preset(std::string_view val, ParityCliRequest& req, std::string* err) {
    std::string s = trim_copy(val);
    if (s == "544p") { req.width = 960; req.height = 544; req.twopass = false; }
    else if (s == "1088p") { req.width = 1920; req.height = 1088; req.twopass = false; }
    else if (s == "544p+1088p" || s == "twopass_1088p") { req.width = 960; req.height = 544; req.twopass = true; }
    else { set_err(err, "unsupported resolution preset: " + s); return false; }
    req.width_explicit = req.height_explicit = true; return true;
}

bool apply_ref_img_size(std::string_view raw, ParityCliRequest& req, std::string* err) {
    int32_t px = 0;
    if (parse_i32(raw, px)) {
        if (px < H3_CANVAS_MULTIPLE || (px % H3_CANVAS_MULTIPLE) != 0 || px > H3_REF_IMAGE_MAX_SHORT_EDGE) {
            set_err(err, "--ref-image-size int must be 32-aligned in [32, 2048]"); return false;
        }
        req.ref_image_size_px = px; req.ref_image_size_mode = H3RefImageSizeMode::Max; return true;
    }
    req.ref_image_size_px = 0; return parse_h3_ref_image_size_mode(raw, req.ref_image_size_mode, err);
}

std::string json_esc(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    for (unsigned char c : sv) {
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

struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    bool b = false; double n = 0.0; std::string s;
    std::vector<JVal> a, vals; std::vector<std::string> keys;
    const JVal* get(std::string_view key) const {
        for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == key) return &vals[i];
        return nullptr;
    }
};

struct JParser {
    std::string_view src; size_t p = 0;
    void ws() { while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p; }
    bool str(std::string& out, std::string* err) {
        if (p >= src.size() || src[p] != '"') { set_err(err, "expected JSON string"); return false; }
        ++p; out.clear();
        while (p < src.size()) {
            char c = src[p++];
            if (c == '"') return true;
            if (c == '\\' && p < src.size()) {
                char e = src[p++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    if (p + 4 > src.size()) { set_err(err, "short \\u escape"); return false; }
                    uint32_t cp = 0;
                    for (size_t k = 0; k < 4; ++k) {
                        char hc = src[p++];
                        cp <<= 4;
                        if (hc >= '0' && hc <= '9') cp |= static_cast<uint32_t>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') cp |= static_cast<uint32_t>(hc - 'a' + 10);
                        else if (hc >= 'A' && hc <= 'F') cp |= static_cast<uint32_t>(hc - 'A' + 10);
                        else { set_err(err, "invalid \\u hex escape"); return false; }
                    }
                    if (cp == 0) { set_err(err, "embedded NUL forbidden in JSON string"); return false; }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                } else { set_err(err, "bad JSON escape"); return false; }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                set_err(err, "unescaped control char in JSON string"); return false;
            } else out.push_back(c);
        }
        set_err(err, "unterminated JSON string"); return false;
    }
    static constexpr int kMaxJsonDepth = 64;
    bool val(JVal& v, std::string* err, int depth = 0) {
        if (depth > kMaxJsonDepth) { set_err(err, "JSON nesting depth exceeded (max 64)"); return false; }
        ws(); if (p >= src.size()) { set_err(err, "JSON EOF"); return false; }
        char c = src[p];
        if (c == '"') { v.k = JVal::Str; return str(v.s, err); }
        if (c == '{') {
            if (depth + 1 > kMaxJsonDepth) { set_err(err, "JSON nesting depth exceeded (max 64)"); return false; }
            v.k = JVal::Obj; ++p; ws();
            if (p < src.size() && src[p] == '}') { ++p; return true; }
            while (p < src.size()) {
                std::string key; ws(); if (!str(key, err)) return false;
                ws(); if (p >= src.size() || src[p++] != ':') { set_err(err, "expected ':'"); return false; }
                JVal ch; if (!val(ch, err, depth + 1)) return false;
                v.keys.push_back(std::move(key)); v.vals.push_back(std::move(ch)); ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == '}') { ++p; return true; }
                break;
            }
            set_err(err, "bad JSON object"); return false;
        }
        if (c == '[') {
            if (depth + 1 > kMaxJsonDepth) { set_err(err, "JSON nesting depth exceeded (max 64)"); return false; }
            v.k = JVal::Arr; ++p; ws();
            if (p < src.size() && src[p] == ']') { ++p; return true; }
            while (p < src.size()) {
                JVal el; if (!val(el, err, depth + 1)) return false;
                v.a.push_back(std::move(el)); ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == ']') { ++p; return true; }
                break;
            }
            set_err(err, "bad JSON array"); return false;
        }
        if (src.substr(p, 4) == "true") { v.k = JVal::Bool; v.b = true; p += 4; return true; }
        if (src.substr(p, 5) == "false") { v.k = JVal::Bool; v.b = false; p += 5; return true; }
        if (src.substr(p, 4) == "null") { v.k = JVal::Null; p += 4; return true; }
        char* ep = nullptr; std::string tail(src.substr(p));
        double d = std::strtod(tail.c_str(), &ep);
        if (ep == tail.c_str() || !std::isfinite(d)) { set_err(err, "bad JSON token"); return false; }
        v.k = JVal::Num; v.n = d; p += static_cast<size_t>(ep - tail.c_str()); return true;
    }
};

bool apply_kv_option(std::string_view f, std::string_view v, ParityCliRequest& r, std::string* err, bool from_http_json) {
    if (f == "--mode") { r.mode_explicit = true; return parse_h3_generation_mode(v, r.mode, err); }
    if (f == "--resolution") return apply_res_preset(v, r, err);
    if (f == "--width") { r.width_explicit = true; return parse_i32(v, r.width); }
    if (f == "--height") { r.height_explicit = true; return parse_i32(v, r.height); }
    if (f == "--pass2-width") return parse_i32(v, r.pass2_width);
    if (f == "--pass2-height") return parse_i32(v, r.pass2_height);
    if (f == "--frames" || f == "--length") { r.frames_explicit = true; return parse_i32(v, r.frames); }
    if (f == "--seed") return parse_i64(v, r.seed);
    if (f == "--pass2-seed") return parse_i64(v, r.pass2_seed_override);
    if (f == "--steps") { r.steps_explicit = true; return parse_i32(v, r.steps); }
    if (f == "--pass2-steps") { r.pass2_steps_explicit = true; return parse_i32(v, r.pass2_steps); }
    if (f == "--dense-steps") { r.dense_steps_explicit = true; return parse_i32(v, r.dense_steps) && r.dense_steps >= 0; }
    if (f == "--pass2-dense-steps") return parse_i32(v, r.pass2_dense_steps) && r.pass2_dense_steps >= 0;
    if (f == "--text-len") return parse_i32(v, r.text_len);
    if (f == "--neg-text-len") return parse_i32(v, r.neg_text_len);
    if (f == "--denoise") return parse_f32(v, r.denoise);
    if (f == "--pass2-denoise") return parse_f32(v, r.pass2_denoise);
    if (f == "--cfg") { r.cfg_explicit = true; return parse_f32(v, r.cfg); }
    if (f == "--pass2-cfg") return parse_f32(v, r.pass2_cfg);
    if (f == "--shift-v") return parse_f32(v, r.shift_v);
    if (f == "--shift-a") return parse_f32(v, r.shift_a);
    if (f == "--spark-topk") { r.spark_topk_explicit = true; return parse_f32(v, r.spark_topk); }
    if (f == "--spark-topk-schedule") { r.spark_topk_schedule = trim_copy(v); return true; }
    if (f == "--pass2-spark-topk-schedule") { r.pass2_spark_topk_schedule = trim_copy(v); return true; }
    if (f == "--spark-layer-mask-reuse") {
        int32_t lv = 0;
        if (!parse_i32(v, lv) || (lv != 1 && lv != 2)) {
            set_err(err, "--spark-layer-mask-reuse must be 1 or 2");
            return false;
        }
        r.spark_layer_mask_reuse = lv;
        return true;
    }
    if (f == "--solver") {
        std::string s = trim_copy(v);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "unipc3m" || s == "unipc-3m" || s == "unipc_3m") {
            r.solver = "unipc";
            r.unipc_3m = true;
            r.solver_explicit = true;
            return true;
        }
        if (s != "euler" && s != "abm32" && s != "unipc") {
            set_err(err, "--solver must be euler, abm32, unipc, or unipc3m");
            return false;
        }
        r.solver = std::move(s);
        r.solver_explicit = true;
        return true;
    }
    if (f == "--lora-compat") {
        std::string s = trim_copy(v);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return c == '_' ? '-' : static_cast<char>(std::tolower(c));
        });
        if (s != "exact" && s != "comfy-half" && s != "comfy-mmse") {
            set_err(err, "--lora-compat must be exact, comfy-half, or comfy-mmse");
            return false;
        }
        r.lora_compat = std::move(s);
        return true;
    }
    if (f == "--mux-rgb24") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.mux_rgb24 = (v == "1" || v == "true");
        return true;
    }
    if (f == "--pass2-curvature-grid") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.pass2_curvature_grid = (v == "1" || v == "true");
        return true;
    }
    if (f == "--tvd-beta") {
        float bv = 0.0f;
        if (!parse_f32(v, bv) || !std::isfinite(bv) || bv < 0.0f || bv > 2.0f) {
            set_err(err, "--tvd-beta must be in [0.0, 2.0]");
            return false;
        }
        r.tvd_beta = bv;
        return true;
    }
    if (f == "--cfg-cache") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.cfg_cache = (v == "1" || v == "true");
        return true;
    }
    if (f == "--dc-fbcache") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.dc_fbcache = (v == "1" || v == "true");
        return true;
    }
    if (f == "--stage-a-batch") {
        if (from_http_json) {
            set_err(err, "--stage-a-batch is forbidden in HTTP requests");
            return false;
        }
        if (v.empty()) { set_err(err, "empty --stage-a-batch"); return false; }
        r.stage_a_batch_path = std::string(v);
        return true;
    }
    if (f == "--save-cond") {
        if (v.empty()) { set_err(err, "empty --save-cond"); return false; }
        r.save_cond_path = std::string(v);
        return true;
    }
    if (f == "--from-cond") {
        if (v.empty()) { set_err(err, "empty --from-cond"); return false; }
        r.from_cond_path = std::string(v);
        return true;
    }
    if (f == "--color-anchor-latent") {
        if (v.empty()) { set_err(err, "empty --color-anchor-latent"); return false; }
        r.color_anchor_latent_path = std::string(v);
        return true;
    }
    if (f == "--extend") {
        if (v.empty()) { set_err(err, "--extend requires <seg.latent[:K_lat][:at=idx][:tail|:head]>"); return false; }
        ExtendSliceSpec parsed{};
        if (!parse_extend_slice_spec(v, parsed, err)) return false;
        if (parsed.was_auto_aligned && !parsed.warning_msg.empty()) {
            std::fprintf(stderr, "[WARN] %s\n", parsed.warning_msg.c_str());
        }
        r.extend_spec = std::string(v);
        return true;
    }
    if (f == "--decode") {
        std::string dv = trim_copy(v);
        std::transform(dv.begin(), dv.end(), dv.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (dv == "on" || dv == "1" || dv == "true") { r.decode_enabled = true; return true; }
        if (dv == "off" || dv == "0" || dv == "false") { r.decode_enabled = false; return true; }
        set_err(err, "--decode must be on or off");
        return false;
    }
    if (f == "--canvas") {
        if (v.empty()) { set_err(err, "--canvas requires a non-empty image path"); return false; }
        r.canvas_path = std::string(v);
        return true;
    }
    if (f == "--mask") {
        std::string ms = trim_copy(v);
        if (ms.empty()) { set_err(err, "--mask requires <path[:feather=px]>"); return false; }
        int32_t feather = r.mask_feather_px;
        const size_t colon = ms.rfind(':');
        if (colon != std::string::npos && colon > 1 && colon + 1 < ms.size()) {
            std::string_view suffix = std::string_view(ms).substr(colon + 1);
            if (suffix.rfind("feather=", 0) == 0) {
                suffix.remove_prefix(8);
            }
            int32_t parsed_f = -1;
            if (parse_i32(suffix, parsed_f)) {
                if (parsed_f < 0 || parsed_f > 256) {
                    set_err(err, "--mask feather radius must be in [0, 256]");
                    return false;
                }
                feather = parsed_f;
                ms.resize(colon);
            }
        }
        if (ms.empty()) { set_err(err, "--mask path is empty"); return false; }
        r.mask_path = std::move(ms);
        r.mask_feather_px = feather;
        return true;
    }
    if (f == "--mask-feather") {
        int32_t fv = 0;
        if (!parse_i32(v, fv) || fv < 0 || fv > 256) {
            set_err(err, "--mask-feather must be in [0, 256]");
            return false;
        }
        r.mask_feather_px = fv;
        return true;
    }
    if (f == "--dynamic-shift") {
        r.dynamic_shift = (v == "1" || v == "true");
        return v == "0" || v == "1" || v == "false" || v == "true";
    }
    if (f == "--allow-aspect-stretch") {
        r.allow_aspect_stretch = (v == "1" || v == "true");
        return v == "0" || v == "1" || v == "false" || v == "true";
    }
    if (f == "--unipc-3m") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.unipc_3m = (v == "1" || v == "true");
        return true;
    }
    if (f == "--curvature-grid-v2") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.curvature_grid_v2 = (v == "1" || v == "true");
        r.curvature_grid_v2_explicit = true;
        return true;
    }
    if (f == "--cube-sparse-v2") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.cube_sparse_v2 = (v == "1" || v == "true");
        r.cube_sparse_v2_explicit = true;
        return true;
    }
    if (f == "--layer-adaptive-topk") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.layer_adaptive_topk = (v == "1" || v == "true");
        r.layer_adaptive_topk_explicit = true;
        return true;
    }
    if (f == "--b2-windowed-362f") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.b2_windowed_362f = (v == "1" || v == "true");
        return true;
    }
    if (f == "--b2-window-overlap") {
        int32_t ov = 0;
        if (!parse_i32(v, ov) || (ov != 0 && ov != 7 && ov != 12 && ov != 15)) {
            set_err(err, "--b2-window-overlap must be 0, 7, 12, or 15");
            return false;
        }
        r.b2_window_overlap = ov;
        r.b2_window_overlap_explicit = true;
        return true;
    }
    if (f == "--image-fast") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.image_fast = (v == "1" || v == "true");
        return true;
    }
    if (f == "--cn-cache-stride") {
        int32_t cs = 0;
        if (!parse_i32(v, cs) || (cs != 1 && cs != 2)) {
            set_err(err, "--cn-cache-stride must be 1 or 2");
            return false;
        }
        r.cn_cache_stride = cs;
        return true;
    }
    if (f == "--cn-share-spark-mask") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.cn_share_spark_mask = (v == "1" || v == "true");
        return true;
    }
    if (f == "--taylorseer") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.taylorseer = (v == "1" || v == "true");
        return true;
    }
    if (f == "--color-anchor-beta") {
        float bv = 0.0f;
        if (!parse_f32(v, bv) || !std::isfinite(bv) || bv < 0.0f || bv > 1.0f) {
            set_err(err, "--color-anchor-beta must be in [0.0, 1.0]");
            return false;
        }
        r.color_anchor_beta = bv;
        return true;
    }
    if (f == "--abm32-gamma") {
        float gv = 0.0f;
        if (!parse_f32(v, gv) || gv <= 0.0f || gv > 10.0f) {
            set_err(err, "--abm32-gamma must be in (0.0, 10.0]");
            return false;
        }
        r.abm32_gamma = gv;
        return true;
    }
    if (f == "--pass2-abm32-gamma") {
        float gv = 0.0f;
        if (!parse_f32(v, gv) || gv <= 0.0f || gv > 10.0f) {
            set_err(err, "--pass2-abm32-gamma must be in (0.0, 10.0]");
            return false;
        }
        r.pass2_abm32_gamma = gv;
        r.pass2_abm32_gamma_explicit = true;
        return true;
    }
    if (f == "--cube-sparse") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.cube_sparse = (v == "1" || v == "true");
        r.cube_sparse_explicit = true;
        return true;
    }
    if (f == "--cube-keep") {
        float kv = 0.0f;
        if (!parse_f32(v, kv) || kv <= 0.0f || kv > 1.0f) {
            set_err(err, "--cube-keep must be in (0.0, 1.0]");
            return false;
        }
        r.cube_keep = kv;
        r.cube_keep_explicit = true;
        return true;
    }
    if (f == "--sink-decouple") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.sink_decouple = (v == "1" || v == "true");
        r.sink_decouple_explicit = true;
        return true;
    }
    if (f == "--outlier-protect") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.outlier_protect = (v == "1" || v == "true");
        r.outlier_protect_explicit = true;
        return true;
    }
    if (f == "--fast-master") {
        if (v != "0" && v != "1" && v != "false" && v != "true") return false;
        r.fast_master = (v == "1" || v == "true");
        return true;
    }
    if (f == "--controlnet") { r.controlnet_path = std::string(v); return true; }
    if (f == "--control-video") { r.control_video_path = std::string(v); return true; }
    if (f == "--control-image") { r.control_image_path = std::string(v); return true; }
    if (f == "--control-mode") return parse_h3_controlnet_mode(v, r.control_mode, err);
    if (f == "--control-strength") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 10.0f) {
            set_err(err, "--control-strength must be in [0.0, 10.0]");
            return false;
        }
        r.control_strength = sv;
        return true;
    }
    if (f == "--control-start") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 1.0f) {
            set_err(err, "--control-start must be in [0.0, 1.0]");
            return false;
        }
        r.control_start = sv;
        return true;
    }
    if (f == "--control-end") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 1.0f) {
            set_err(err, "--control-end must be in [0.0, 1.0]");
            return false;
        }
        r.control_end = sv;
        return true;
    }
    if (f == "--control-inpaint-mask") { r.control_inpaint_mask_path = std::string(v); return true; }
    if (f == "--control-source-video") { r.control_source_video_path = std::string(v); return true; }
    if (f == "--pass2-controlnet") { r.pass2_controlnet = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--pass2-control-video") { r.pass2_control_video_path = std::string(v); return true; }
    if (f == "--pass2-control-strength") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 2.0f) {
            set_err(err, "--pass2-control-strength must be in [0.0, 2.0]");
            return false;
        }
        r.pass2_control_strength = sv;
        return true;
    }
    if (f == "--pass2-control-start") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 1.0f) {
            set_err(err, "--pass2-control-start must be in [0.0, 1.0]");
            return false;
        }
        r.pass2_control_start = sv;
        return true;
    }
    if (f == "--pass2-control-end") {
        float sv = 0.0f;
        if (!parse_f32(v, sv) || sv < 0.0f || sv > 1.0f) {
            set_err(err, "--pass2-control-end must be in [0.0, 1.0]");
            return false;
        }
        r.pass2_control_end = sv;
        return true;
    }
    if (f == "--prompt-cache-dir") { r.prompt_cache_dir = std::string(v); return true; }
    if (f == "--no-prompt-cache") { r.no_prompt_cache = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--keep-qwen-pagecache") { r.keep_qwen_pagecache = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--save-latent") {
        if (from_http_json) {
            set_err(err, "--save-latent path is forbidden in HTTP requests");
            return false;
        }
        r.save_latent_path = v.empty() ? std::string("auto") : std::string(v);
        return true;
    }
    if (f == "--from-latent") {
        if (from_http_json) {
            set_err(err, "--from-latent path is forbidden in HTTP requests");
            return false;
        }
        if (v.empty()) { set_err(err, "empty --from-latent"); return false; }
        r.from_latent_path = std::string(v);
        return true;
    }
    if (f == "--reuse-kv") { r.reuse_kv = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--lock-audio") { r.lock_audio = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--ref-video-audio") {
        if (v == "auto") { r.ref_video_audio = -1; return true; }
        if (v == "1" || v == "true") { r.ref_video_audio = 1; return true; }
        if (v == "0" || v == "false") { r.ref_video_audio = 0; return true; }
        return false;
    }
    if (f == "--lora" || f == "--pass2-lora" || f == "--turbo-lora") {
        H3LoraSpec sp; if (!parse_h3_lora_spec(v, sp, err)) return false;
        if (f == "--turbo-lora") sp.is_turbo = true;
        (f == "--lora" ? r.loras : r.pass2_loras).push_back(std::move(sp)); return true;
    }
    if (f == "--first-frame") { r.first_frame_path = std::string(v); return !v.empty(); }
    if (f == "--last-frame") { r.last_frame_path = std::string(v); return !v.empty(); }
    if (f == "--guide") { ParityGuideCliItem g; if (!parse_parity_guide_arg(v, g, err)) return false; r.guides.push_back(std::move(g)); return true; }
    if (f == "--ref-image" || f == "--ref") { if (v.empty()) return false; r.ref_images.emplace_back(v); return true; }
    if (f == "--refs") {
        if (v.empty()) return false;
        for (size_t st = 0; st <= v.size();) {
            size_t cm = v.find(',', st);
            std::string_view it = (cm == std::string_view::npos) ? v.substr(st) : v.substr(st, cm - st);
            if (it.empty()) { set_err(err, "empty item in --refs"); return false; }
            r.ref_images.emplace_back(it);
            if (cm == std::string_view::npos) break;
            st = cm + 1;
        }
        return true;
    }
    if (f == "--ref-video") { if (v.empty()) return false; r.ref_videos.push_back({std::string(v), 0, 0, 0, false, 0}); return true; }
    if (f == "--ref-audio") { if (v.empty()) return false; r.ref_audios.push_back({std::string(v), 0}); return true; }
    if (f == "--ref-image-size") return apply_ref_img_size(v, r, err);
    if (f == "--prompt" || f == "-p") {
        const bool is_at_file_candidate =
            !v.empty() && v[0] == '@' && v.find(' ') == std::string_view::npos &&
            !v.starts_with("@image_") && !v.starts_with("@video_") && !v.starts_with("@audio_");
        if (from_http_json && is_at_file_candidate) {
            set_err(err, "@file prompt expansion is forbidden in HTTP requests");
            return false;
        }
        if (!from_http_json && v.size() > 1 && is_at_file_candidate) {
            std::ifstream pf(std::string(v.substr(1)));
            if (!pf.is_open()) { set_err(err, "cannot open prompt file: " + std::string(v)); return false; }
            std::ostringstream ss; ss << pf.rdbuf(); r.prompt = ss.str();
            return !r.prompt.empty();
        }
        r.prompt = std::string(v); return true;
    }
    if (f == "--negative-prompt" || f == "--neg-prompt") { r.negative_prompt = std::string(v); return true; }
    if (f == "--out" || f == "-o") { r.out_path = std::string(v); return !v.empty(); }
    if (f == "--video-vae-mode") {
        std::string m = trim_copy(v);
        for (char& ch : m) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (m == "int8_convrot" || m == "int8-convrot") m = "int8";
        if (m != "fp16" && m != "int8") { set_err(err, "unsupported --video-vae-mode: " + m); return false; }
        r.video_vae_mode = m; return true;
    }
    if (f == "--models-dir" || f == "--tokenizer-dir" || f == "--dit-model" || f == "--qwen-model" ||
        f == "--video-vae" || f == "--audio-vae" || f == "--image-vae" || f == "--upscaler-3d") {
        if (from_http_json) {
            set_err(err, "model/directory path override is forbidden in HTTP requests: " + std::string(f));
            return false;
        }
        if (f == "--models-dir") { r.models_dir = std::string(v); return !v.empty(); }
        if (f == "--tokenizer-dir") { r.tokenizer_dir = std::string(v); return !v.empty(); }
        if (f == "--dit-model") { r.dit_model_path = std::string(v); return true; }
        if (f == "--qwen-model") { r.qwen_model_path = std::string(v); return true; }
        if (f == "--video-vae") { r.video_vae_path = std::string(v); return true; }
        if (f == "--audio-vae") { r.audio_vae_path = std::string(v); return true; }
        if (f == "--image-vae") { r.image_vae_path = std::string(v); return true; }
        if (f == "--upscaler-3d") { r.upscaler_3d_path = std::string(v); return true; }
    }
    set_err(err, "unknown CLI option: " + std::string(f)); return false;
}

void resolve_wave3_defaults(ParityCliRequest& req) {
    if (req.solver == "unipc3m" || req.solver == "unipc-3m" || req.solver == "unipc_3m") {
        req.solver = "unipc";
        req.unipc_3m = true;
    }
    if (req.unipc_3m && !req.solver_explicit) {
        req.solver = "unipc";
    }
    if (req.cube_sparse_v2 && !req.cube_sparse_explicit) {
        req.cube_sparse = true;
    }
    if (req.fast_master) {
        // Post-Discipline-D v0.6.0 Track A+ (--fast-master): only EXP-verified winners retained.
        // UniPC bh2+ (14+3, dense_steps=2, pass2_abm32_gamma=1.25) + Cube-Sparse 2.0 + sink_decouple + outlier_protect.
        // Killed by real R9700 EXP-02/04/05/06/07/08p2: unipc_3m, curvature_grid_v2, layer_adaptive_topk, O=12, taylorseer, image_fast, cn_share/stride2.
        if (!req.solver_explicit) {
            req.solver = "unipc";
        }
        if (!req.pass2_abm32_gamma_explicit) req.pass2_abm32_gamma = 1.25f;
        if (!req.cube_sparse_explicit) req.cube_sparse = true;
        if (!req.cube_sparse_v2_explicit) req.cube_sparse_v2 = true;
        if (!req.sink_decouple_explicit) req.sink_decouple = true;
        if (!req.outlier_protect_explicit) req.outlier_protect = true;
        if (!req.dense_steps_explicit) req.dense_steps = 2;
        if (!req.steps_explicit) req.steps = 14;
        if (!req.pass2_steps_explicit) req.pass2_steps = 3;
    }
    if (req.cube_sparse) {
        if (!req.outlier_protect_explicit) req.outlier_protect = true;
        if (!req.spark_topk_explicit) {
            if (req.cube_keep > 0.0f) {
                req.spark_topk = req.cube_keep;
            } else {
                req.cube_keep = 0.15f;
                req.spark_topk = 0.15f;
            }
        }
    } else if (req.cube_keep_explicit && req.cube_keep > 0.0f && !req.spark_topk_explicit) {
        req.spark_topk = req.cube_keep;
    }
}

bool validate_wave3_guardrails(const ParityCliRequest& req, std::string* err) {
    if (req.cn_cache_stride != 1 && req.cn_cache_stride != 2) {
        set_err(err, "--cn-cache-stride must be 1 or 2");
        return false;
    }
    if (req.b2_window_overlap != 0 && req.b2_window_overlap != 7 &&
        req.b2_window_overlap != 12 && req.b2_window_overlap != 15) {
        set_err(err, "--b2-window-overlap must be 0, 7, 12, or 15");
        return false;
    }
    // Discipline-D v0.6.0 Kill-Gate hard locks (failed real R9700 falsification):
    if (req.taylorseer) {
        set_err(err, "--taylorseer disabled by Discipline-D Kill Gate (EXP-04: PSNR 19.73 dB < 28.5 dB)");
        return false;
    }
    if (req.image_fast) {
        set_err(err, "--image-fast disabled by Discipline-D Kill Gate (EXP-08p2: PSNR 17.67 dB < 35.0 dB & 30397 MiB > 28672 MiB)");
        return false;
    }
    if (req.unipc_3m || req.curvature_grid_v2) {
        set_err(err, "--unipc-3m / --curvature-grid-v2 disabled by Discipline-D Kill Gate (EXP-05: +8.08% highlight saturation overshoot, PSNR 12.91 dB)");
        return false;
    }
    if (req.layer_adaptive_topk) {
        set_err(err, "--layer-adaptive-topk disabled by Discipline-D Kill Gate (EXP-06: +12.85s slower & PSNR 21.68 dB < 38.5 dB)");
        return false;
    }
    if (req.cn_share_spark_mask || req.cn_cache_stride == 2) {
        set_err(err, "--cn-share-spark-mask / --cn-cache-stride 2 disabled by Discipline-D Kill Gate (EXP-07: HSA memory fault / sobel_corr 0.518 < 0.990)");
        return false;
    }
    if (req.fast_master && (req.b2_window_overlap == 7 || req.b2_window_overlap == 12)) {
        set_err(err, "cannot combine --b2-window-overlap 7 or 12 with --fast-master (EXP-02: O=12 PSNR 25.68 dB < 36.5 dB; Track A+ locked to O=15)");
        return false;
    }
    return true;
}

} // namespace

bool is_strict_h3_video_frame_count(int32_t frames) noexcept { return frames >= 5 && ((frames - 5) % 17) == 0; }

bool parse_parity_guide_arg(std::string_view raw, ParityGuideCliItem& out_item, std::string* err) {
    std::string s = trim_copy(raw); size_t c1 = s.find(':'); int32_t idx = 0;
    if (c1 == std::string::npos || c1 == 0 || c1 + 1 >= s.size() || !parse_i32(std::string_view(s).substr(0, c1), idx)) {
        set_err(err, "--guide must be <frame_idx:img_path[:strength]>"); return false;
    }
    std::string rest = s.substr(c1 + 1); float strength = 1.0f;
    if (size_t c2 = rest.rfind(':'); c2 != std::string::npos && c2 > 0 && c2 + 1 < rest.size()) {
        float ps = 1.0f; if (parse_f32(std::string_view(rest).substr(c2 + 1), ps)) { strength = ps; rest.resize(c2); }
    }
    if (rest.empty() || strength < 0.0f || strength > 1.0f) {
        set_err(err, "invalid guide path or strength in: " + s); return false;
    }
    out_item = {idx, rest, strength, 1, false, false}; return true;
}

bool parse_parity_cli_args(std::span<const std::string> args, ParityCliRequest& out_req, std::string* err, bool from_http_json) {
    ParityCliRequest req{};
    for (size_t i = 0; i < args.size(); ++i) {
        std::string a = args[i];
        if (i == 0 && (a == "render" || a == "h3_cli")) continue;
        if (a == "--twopass" || a == "--two-pass") { req.twopass = true; continue; }
        if (a == "--lock-audio") {
            req.lock_audio = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.lock_audio = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--reuse-kv") {
            req.reuse_kv = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.reuse_kv = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--ref-video-audio") {
            req.ref_video_audio = 1;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true" || args[i + 1] == "auto")) {
                const std::string& nv = args[++i];
                req.ref_video_audio = (nv == "auto") ? -1 : ((nv == "1" || nv == "true") ? 1 : 0);
            }
            continue;
        }
        if (a == "--pass2-controlnet") {
            req.pass2_controlnet = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.pass2_controlnet = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-prompt-cache") {
            req.no_prompt_cache = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.no_prompt_cache = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--keep-qwen-pagecache") {
            req.keep_qwen_pagecache = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.keep_qwen_pagecache = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--save-latent") {
            if (from_http_json) {
                set_err(err, "--save-latent is forbidden in HTTP requests");
                return false;
            }
            if (i + 1 < args.size() && !args[i + 1].empty() && !args[i + 1].starts_with("--")) {
                req.save_latent_path = args[++i];
            } else {
                req.save_latent_path = "auto";
            }
            continue;
        }
        if (a == "--cube-sparse") {
            req.cube_sparse = true;
            req.cube_sparse_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.cube_sparse = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-cube-sparse") { req.cube_sparse = false; req.cube_sparse_explicit = true; continue; }
        if (a == "--sink-decouple") {
            req.sink_decouple = true;
            req.sink_decouple_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.sink_decouple = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-sink-decouple") { req.sink_decouple = false; req.sink_decouple_explicit = true; continue; }
        if (a == "--outlier-protect") {
            req.outlier_protect = true;
            req.outlier_protect_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.outlier_protect = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-outlier-protect") { req.outlier_protect = false; req.outlier_protect_explicit = true; continue; }
        if (a == "--fast-master") {
            req.fast_master = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.fast_master = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-fast-master") { req.fast_master = false; continue; }
        if (a == "--mux-rgb24") {
            req.mux_rgb24 = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.mux_rgb24 = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-mux-rgb24") { req.mux_rgb24 = false; continue; }
        if (a == "--pass2-curvature-grid") {
            req.pass2_curvature_grid = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.pass2_curvature_grid = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-pass2-curvature-grid") { req.pass2_curvature_grid = false; continue; }
        if (a == "--cfg-cache") {
            req.cfg_cache = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.cfg_cache = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-cfg-cache") { req.cfg_cache = false; continue; }
        if (a == "--dc-fbcache") {
            req.dc_fbcache = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.dc_fbcache = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-dc-fbcache") { req.dc_fbcache = false; continue; }
        if (a == "--dynamic-shift") {
            req.dynamic_shift = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.dynamic_shift = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-dynamic-shift") { req.dynamic_shift = false; continue; }
        if (a == "--allow-aspect-stretch") {
            req.allow_aspect_stretch = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.allow_aspect_stretch = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-allow-aspect-stretch") { req.allow_aspect_stretch = false; continue; }
        if (a == "--unipc-3m") {
            req.unipc_3m = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.unipc_3m = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-unipc-3m") { req.unipc_3m = false; continue; }
        if (a == "--curvature-grid-v2") {
            req.curvature_grid_v2 = true;
            req.curvature_grid_v2_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.curvature_grid_v2 = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-curvature-grid-v2") { req.curvature_grid_v2 = false; req.curvature_grid_v2_explicit = true; continue; }
        if (a == "--cube-sparse-v2") {
            req.cube_sparse_v2 = true;
            req.cube_sparse_v2_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.cube_sparse_v2 = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-cube-sparse-v2") { req.cube_sparse_v2 = false; req.cube_sparse_v2_explicit = true; continue; }
        if (a == "--layer-adaptive-topk") {
            req.layer_adaptive_topk = true;
            req.layer_adaptive_topk_explicit = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.layer_adaptive_topk = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-layer-adaptive-topk") { req.layer_adaptive_topk = false; req.layer_adaptive_topk_explicit = true; continue; }
        if (a == "--b2-windowed-362f") {
            req.b2_windowed_362f = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.b2_windowed_362f = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-b2-windowed-362f") { req.b2_windowed_362f = false; continue; }
        if (a == "--image-fast") {
            req.image_fast = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.image_fast = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-image-fast") { req.image_fast = false; continue; }
        if (a == "--cn-share-spark-mask") {
            req.cn_share_spark_mask = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.cn_share_spark_mask = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-cn-share-spark-mask") { req.cn_share_spark_mask = false; continue; }
        if (a == "--taylorseer") {
            req.taylorseer = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.taylorseer = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--no-taylorseer") { req.taylorseer = false; continue; }
        if (a == "--plan-only") { req.plan_only = true; continue; }
        if (a == "--dry-run") { req.dry_run = true; continue; }
        if (a == "--json") { req.json_output = true; continue; }
        std::string flag = a, val;
        if (size_t eq = a.find('='); eq != std::string::npos && a.rfind("--", 0) == 0) {
            flag = a.substr(0, eq); val = a.substr(eq + 1);
        } else {
            if (i + 1 >= args.size()) { set_err(err, "missing value for " + flag); return false; }
            val = args[++i];
        }
        if (!apply_kv_option(flag, val, req, err, from_http_json)) {
            if (err && err->empty()) set_err(err, "invalid value for " + flag + ": " + val);
            return false;
        }
    }
    resolve_wave3_defaults(req);
    if (!validate_wave3_guardrails(req, err)) return false;
    out_req = std::move(req); return true;
}

bool parse_parity_cli_argv(int argc, const char* const* argv, ParityCliRequest& out_req, std::string* err) {
    std::vector<std::string> args;
    for (int i = 1; i < argc && argv; ++i) if (argv[i]) args.emplace_back(argv[i]);
    return parse_parity_cli_args(args, out_req, err, false);
}

bool parse_server_parity_request_json(std::string_view json_body, ParityCliRequest& out_req, std::string* err, bool from_http_json) {
    JVal root; JParser jp{json_body, 0};
    if (!jp.val(root, err) || (jp.ws(), jp.p != json_body.size()) || root.k != JVal::Obj) {
        if (err && err->empty()) set_err(err, "invalid JSON request object");
        return false;
    }
    std::vector<std::string> synth;
    auto push_opt = [&](const std::string& f, const std::string& v) { synth.push_back(f); synth.push_back(v); };
    auto to_flag = [](std::string k) {
        if (k == "out_path") return std::string("--out");
        if (k == "dit_model_path") return std::string("--dit-model");
        if (k == "qwen_model_path") return std::string("--qwen-model");
        if (k == "video_vae_path") return std::string("--video-vae");
        if (k == "audio_vae_path") return std::string("--audio-vae");
        if (k == "image_vae_path") return std::string("--image-vae");
        if (k == "upscaler_3d_path") return std::string("--upscaler-3d");
        if (k == "first_frame_path") return std::string("--first-frame");
        if (k == "last_frame_path") return std::string("--last-frame");
        if (k == "controlnet_path") return std::string("--controlnet");
        if (k == "control_video_path") return std::string("--control-video");
        if (k == "control_image_path") return std::string("--control-image");
        if (k == "control_inpaint_mask_path") return std::string("--control-inpaint-mask");
        if (k == "control_source_video_path") return std::string("--control-source-video");
        if (k == "pass2_control_video_path") return std::string("--pass2-control-video");
        if (k == "save_latent_path" || k == "save_latent") return std::string("--save-latent");
        if (k == "from_latent_path" || k == "from_latent") return std::string("--from-latent");
        if (k == "stage_a_batch_path" || k == "stage_a_batch") return std::string("--stage-a-batch");
        if (k == "save_cond_path" || k == "save_cond") return std::string("--save-cond");
        if (k == "from_cond_path" || k == "from_cond") return std::string("--from-cond");
        if (k == "color_anchor_latent_path" || k == "color_anchor_latent") return std::string("--color-anchor-latent");
        if (k == "extend_spec" || k == "extend") return std::string("--extend");
        if (k == "decode_enabled" || k == "decode") return std::string("--decode");
        if (k == "canvas_path" || k == "canvas") return std::string("--canvas");
        if (k == "mask_path" || k == "mask") return std::string("--mask");
        if (k == "mask_feather_px" || k == "mask_feather") return std::string("--mask-feather");
        if (k == "dynamic_shift") return std::string("--dynamic-shift");
        if (k == "allow_aspect_stretch") return std::string("--allow-aspect-stretch");
        for (char& ch : k) if (ch == '_') ch = '-';
        return "--" + k;
    };
    auto double_to_i32 = [&](double d, const std::string& field, int32_t& out) -> bool {
        if (!std::isfinite(d) || std::floor(d) != d ||
            d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
            d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
            set_err(err, field + " must be a finite int32 integer");
            return false;
        }
        out = static_cast<int32_t>(d);
        return true;
    };
    auto double_to_i64 = [&](double d, const std::string& field, int64_t& out) -> bool {
        constexpr double kMinSafeI64 = -9223372036854775808.0;
        constexpr double kMaxSafeI64 = 9223372036854774784.0;
        if (!std::isfinite(d) || std::floor(d) != d || d < kMinSafeI64 || d > kMaxSafeI64) {
            set_err(err, field + " must be a finite int64 integer");
            return false;
        }
        out = static_cast<int64_t>(d);
        return true;
    };
    for (size_t idx = 0; idx < root.keys.size(); ++idx) {
        const std::string& k = root.keys[idx]; const JVal& v = root.vals[idx];
        if (v.k == JVal::Null) continue;
        if (k == "mux_rgb24" || k == "pass2_curvature_grid" || k == "cfg_cache" || k == "dc_fbcache" ||
            k == "dynamic_shift" || k == "allow_aspect_stretch" ||
            k == "unipc_3m" || k == "curvature_grid_v2" || k == "cube_sparse_v2" ||
            k == "layer_adaptive_topk" || k == "b2_windowed_362f" || k == "image_fast" ||
            k == "cn_share_spark_mask" || k == "taylorseer") {
            if (v.k == JVal::Bool) {
                push_opt(to_flag(k), v.b ? "1" : "0");
            } else if (v.k == JVal::Num && (v.n == 0.0 || v.n == 1.0)) {
                push_opt(to_flag(k), v.n != 0.0 ? "1" : "0");
            } else {
                set_err(err, k + " must be bool or 0/1");
                return false;
            }
        } else if (k == "twopass" || k == "two_pass" || k == "lock_audio" || k == "reuse_kv" || k == "ref_video_audio" ||
            k == "pass2_controlnet" || k == "no_prompt_cache" || k == "keep_qwen_pagecache" ||
            k == "cube_sparse" || k == "sink_decouple" || k == "outlier_protect" || k == "fast_master" ||
            k == "plan_only" || k == "dry_run") {
            if (v.k != JVal::Bool) { set_err(err, k + " must be bool"); return false; }
            if (k == "lock_audio" || k == "reuse_kv" || k == "ref_video_audio" ||
                k == "pass2_controlnet" || k == "no_prompt_cache" || k == "keep_qwen_pagecache" ||
                k == "cube_sparse" || k == "sink_decouple" || k == "outlier_protect" || k == "fast_master") {
                push_opt(to_flag(k), v.b ? "1" : "0");
            } else if (v.b) {
                synth.push_back(k == "two_pass" ? "--two-pass" : to_flag(k));
            }
        } else if (k == "ref_image_size") {
            if (v.k == JVal::Num) {
                int32_t px = 0;
                if (!double_to_i32(v.n, k, px)) return false;
                push_opt("--ref-image-size", std::to_string(px));
            }
            else if (v.k == JVal::Str) push_opt("--ref-image-size", v.s);
            else { set_err(err, "bad ref_image_size"); return false; }
        } else if (v.k == JVal::Str) {
            push_opt(to_flag(k), v.s);
        } else if (v.k == JVal::Num) {
            const bool is_i64 = (k == "seed" || k == "pass2_seed");
            const bool is_i32 = (k == "width" || k == "height" || k == "frames" || k == "length" ||
                                 k == "steps" || k == "pass2_steps" || k == "dense_steps" || k == "pass2_dense_steps" ||
                                 k == "pass2_width" || k == "pass2_height" ||
                                 k == "text_len" || k == "neg_text_len" || k == "spark_layer_mask_reuse" ||
                                 k == "mask_feather" || k == "mask_feather_px" ||
                                 k == "b2_window_overlap" || k == "cn_cache_stride");
            if (is_i64) {
                int64_t iv = 0;
                if (!double_to_i64(v.n, k, iv)) return false;
                push_opt(to_flag(k), std::to_string(iv));
            } else if (is_i32) {
                int32_t iv = 0;
                if (!double_to_i32(v.n, k, iv)) return false;
                push_opt(to_flag(k), std::to_string(iv));
            } else {
                push_opt(to_flag(k), std::to_string(v.n));
            }
        } else if (k == "loras" || k == "pass2_loras") {
            if (v.k != JVal::Arr) { set_err(err, k + " must be array"); return false; }
            std::string lf = (k == "loras") ? "--lora" : "--pass2-lora";
            for (const auto& el : v.a) {
                if (el.k == JVal::Str) push_opt(lf, el.s);
                else if (el.k == JVal::Obj && el.get("path") && el.get("path")->k == JVal::Str) {
                    double st = (el.get("strength") && el.get("strength")->k == JVal::Num) ? el.get("strength")->n : 1.0;
                    push_opt(lf, el.get("path")->s + ":" + std::to_string(st));
                } else { set_err(err, "bad lora entry"); return false; }
            }
        } else if (k == "guides") {
            if (v.k != JVal::Arr) { set_err(err, "guides must be array"); return false; }
            for (const auto& el : v.a) {
                if (el.k == JVal::Str) push_opt("--guide", el.s);
                else if (el.k == JVal::Obj && el.get("frame_idx") && el.get("frame_idx")->k == JVal::Num &&
                         el.get("path") && el.get("path")->k == JVal::Str) {
                    int32_t fidx = 0;
                    if (!double_to_i32(el.get("frame_idx")->n, "guides.frame_idx", fidx)) return false;
                    double st = (el.get("strength") && el.get("strength")->k == JVal::Num) ? el.get("strength")->n : 1.0;
                    push_opt("--guide", std::to_string(fidx) + ":" + el.get("path")->s + ":" + std::to_string(st));
                } else { set_err(err, "bad guide entry"); return false; }
            }
        } else if (k == "decode" || k == "decode_enabled") {
            if (v.k == JVal::Bool) push_opt("--decode", v.b ? "on" : "off");
            else if (v.k == JVal::Str) push_opt("--decode", v.s);
            else { set_err(err, k + " must be bool or on/off string"); return false; }
        } else if (k == "ref_images" || k == "refs" || k == "ref_videos" || k == "ref_audios") {
            if (v.k != JVal::Arr) { set_err(err, k + " must be array"); return false; }
            std::string rf = (k == "ref_images" || k == "refs") ? "--ref-image" : (k == "ref_videos" ? "--ref-video" : "--ref-audio");
            for (const auto& el : v.a) { if (el.k != JVal::Str) return false; push_opt(rf, el.s); }
        } else {
            set_err(err, "unsupported JSON field: " + k); return false;
        }
    }
    return parse_parity_cli_args(synth, out_req, err, from_http_json);
}

bool build_full_mode_execution_plan(const ParityCliRequest& in_req, FullModeExecutionPlan& out_plan, std::string* err) {
    ParityCliRequest req = in_req;
    resolve_wave3_defaults(req);
    if (!validate_wave3_guardrails(req, err)) return false;
    if (req.solver != "euler" && req.solver != "abm32" && req.solver != "unipc") {
        set_err(err, "solver must be euler, abm32, unipc, or unipc3m");
        return false;
    }
    if (req.lora_compat != "exact" && req.lora_compat != "comfy-half" && req.lora_compat != "comfy-mmse") {
        set_err(err, "lora_compat must be exact, comfy-half, or comfy-mmse");
        return false;
    }
    if (!std::isfinite(req.tvd_beta) || req.tvd_beta < 0.0f || req.tvd_beta > 2.0f) {
        set_err(err, "tvd_beta must be in [0.0, 2.0]");
        return false;
    }
    if (!std::isfinite(req.color_anchor_beta) || req.color_anchor_beta < 0.0f || req.color_anchor_beta > 1.0f) {
        set_err(err, "color_anchor_beta must be in [0.0, 1.0]");
        return false;
    }
    if (!std::isfinite(req.abm32_gamma) || req.abm32_gamma <= 0.0f || req.abm32_gamma > 10.0f) {
        set_err(err, "abm32_gamma must be in (0.0, 10.0]");
        return false;
    }
    if (!std::isfinite(req.pass2_abm32_gamma) || req.pass2_abm32_gamma <= 0.0f || req.pass2_abm32_gamma > 10.0f) {
        set_err(err, "pass2_abm32_gamma must be in (0.0, 10.0]");
        return false;
    }
    if (!std::isfinite(req.cube_keep) || req.cube_keep < 0.0f || req.cube_keep > 1.0f) {
        set_err(err, "cube_keep must be in [0.0, 1.0]");
        return false;
    }
    const bool from_latent = !req.from_latent_path.empty();
    if (from_latent && !req.from_cond_path.empty()) {
        set_err(err, "cannot mix --from-latent with --from-cond (Stage A is bypassed by --from-latent)");
        return false;
    }
    if (from_latent && !req.stage_a_batch_path.empty()) {
        set_err(err, "cannot mix --from-latent with --stage-a-batch");
        return false;
    }
    H3TwoPassLatentMetadata probed_lmeta{};
    bool has_probed_lmeta = false;
    if (from_latent) {
        req.twopass = true;
        std::error_code fec;
        if (std::filesystem::exists(req.from_latent_path, fec)) {
            if (!H3CondIO::probe_twopass_latent_bundle_meta(req.from_latent_path, probed_lmeta, err)) {
                return false;
            }
            has_probed_lmeta = true;
            if (!req.mode_explicit && !probed_lmeta.mode.empty()) {
                H3GenerationMode parsed_mode = req.mode;
                if (parse_h3_generation_mode(probed_lmeta.mode, parsed_mode)) {
                    req.mode = parsed_mode;
                    req.mode_explicit = true;
                }
            }
            if (!req.width_explicit && probed_lmeta.width > 0) {
                req.width = probed_lmeta.width;
                req.width_explicit = true;
            }
            if (!req.height_explicit && probed_lmeta.height > 0) {
                req.height = probed_lmeta.height;
                req.height_explicit = true;
            }
            if (!req.frames_explicit && probed_lmeta.frames > 0) {
                req.frames = probed_lmeta.frames;
                req.frames_explicit = true;
                if (req.fast_master && !req.b2_window_overlap_explicit && req.frames >= 481) {
                    req.b2_window_overlap = 12;
                }
            }
            if (req.prompt.empty() && !probed_lmeta.prompt.empty()) {
                req.prompt = probed_lmeta.prompt;
            }
            if (req.negative_prompt.empty() && !probed_lmeta.negative_prompt.empty()) {
                req.negative_prompt = probed_lmeta.negative_prompt;
            }
            if (probed_lmeta.text_tokens > 0 && req.text_len == 128) {
                req.text_len = probed_lmeta.text_tokens;
            }
            if (probed_lmeta.neg_text_tokens > 0 && req.neg_text_len == 32) {
                req.neg_text_len = probed_lmeta.neg_text_tokens;
            }
        } else if (!req.plan_only && !req.dry_run) {
            set_err(err, "--from-latent file does not exist: " + req.from_latent_path);
            return false;
        }
    }
    if (req.twopass && !req.width_explicit && !req.height_explicit) { req.width = 960; req.height = 544; }
    bool has_guides = !req.first_frame_path.empty() || !req.last_frame_path.empty() || !req.guides.empty();
    bool has_refs = !req.ref_images.empty() || !req.ref_videos.empty() || !req.ref_audios.empty();
    if (!req.mode_explicit) req.mode = has_guides ? H3GenerationMode::FL2VA : (has_refs ? H3GenerationMode::Ref2VA : H3GenerationMode::T2VA);
    if (req.mode == H3GenerationMode::H3Image) {
        if (!req.width_explicit && !req.height_explicit) { req.width = 1920; req.height = 1088; }
        if (!req.steps_explicit) { req.steps = 6; }
        if (!req.dense_steps_explicit) { req.dense_steps = req.steps; }
        req.frames = 1;
        if (req.ref_images.size() > 3) {
            set_err(err, "H3-Image supports at most 3 --ref images (got " + std::to_string(req.ref_images.size()) + ")");
            return false;
        }
        if (req.canvas_path.empty() != req.mask_path.empty()) {
            set_err(err, "H3-Image masked inpainting requires both --canvas and --mask");
            return false;
        }
        if (!std::isfinite(req.denoise) || req.denoise <= 0.0f || req.denoise > 1.0f) {
            set_err(err, "H3-Image --denoise must be in (0.0, 1.0]");
            return false;
        }
    }
    if (!req.extend_spec.empty()) {
        if (req.mode == H3GenerationMode::H3Image) {
            set_err(err, "--extend is only supported for video generation modes");
            return false;
        }
        ExtendSliceSpec ext_check{};
        if (!parse_extend_slice_spec(req.extend_spec, ext_check, err)) {
            return false;
        }
    }
    if (req.mode != H3GenerationMode::H3Image && !is_strict_h3_video_frame_count(req.frames)) {
        char hint[128];
        if (req.frames < 5) {
            std::snprintf(hint, sizeof(hint), "5 (%.2fs)", 5.0 / 24.0);
        } else {
            const int32_t lo = req.frames - ((req.frames - 5) % 17);
            const int32_t hi = lo + 17;
            std::snprintf(hint, sizeof(hint), "%d (%.2fs) or %d (%.2fs)",
                          lo, static_cast<double>(lo) / 24.0,
                          hi, static_cast<double>(hi) / 24.0);
        }
        set_err(err, "video frames must satisfy 17k + 5 >= 5 (got " + std::to_string(req.frames) +
                         "; nearest valid: " + std::string(hint) + ")");
        return false;
    }
    auto format_nearest_32px = [](int32_t v) -> std::string {
        if (v <= 0) return "32";
        const int32_t lo = std::max<int32_t>(32, (v / 32) * 32);
        const int32_t hi = ((v + 31) / 32) * 32;
        if (lo == hi) return std::to_string(lo);
        const int32_t dlo = v - lo;
        const int32_t dhi = hi - v;
        if (dhi < dlo) return std::to_string(hi);
        if (dlo < dhi) return std::to_string(lo);
        return std::to_string(lo) + " or " + std::to_string(hi);
    };
    if (req.width <= 0 || (req.width % 32) != 0) {
        set_err(err, "width must be a positive multiple of 32 (got " + std::to_string(req.width) +
                         "; nearest valid: " + format_nearest_32px(req.width) + ")");
        return false;
    }
    if (req.height <= 0 || (req.height % 32) != 0) {
        set_err(err, "height must be a positive multiple of 32 (got " + std::to_string(req.height) +
                         "; nearest valid: " + format_nearest_32px(req.height) + ")");
        return false;
    }
    if (req.twopass) {
        if (req.pass2_width > 0 && (req.pass2_width % 32) != 0) {
            set_err(err, "pass2_width must be a multiple of 32 (got " + std::to_string(req.pass2_width) +
                             "; nearest valid: " + format_nearest_32px(req.pass2_width) + ")");
            return false;
        }
        if (req.pass2_height > 0 && (req.pass2_height % 32) != 0) {
            set_err(err, "pass2_height must be a multiple of 32 (got " + std::to_string(req.pass2_height) +
                             "; nearest valid: " + format_nearest_32px(req.pass2_height) + ")");
            return false;
        }
    }
    const bool has_pass2_cn_opts =
        !req.pass2_control_video_path.empty() ||
        req.pass2_control_strength >= 0.0f ||
        req.pass2_control_start >= 0.0f ||
        req.pass2_control_end >= 0.0f;
    if (has_pass2_cn_opts && (!req.pass2_controlnet || !req.twopass)) {
        set_err(err, "--pass2-control-video/--pass2-control-strength/--pass2-control-start/--pass2-control-end "
                     "require both --twopass and --pass2-controlnet 1");
        return false;
    }
    auto clean_p = [&](std::string_view p, const char* tag) -> bool {
        std::string hit;
        if (!p.empty() && contains_forbidden_quant_token(p, &hit)) {
            set_err(err, std::string("forbidden quant '") + hit + "' in " + tag + ": " + std::string(p)); return false;
        }
        return true;
    };
    if (!clean_p(req.models_dir, "models-dir") || !clean_p(req.dit_model_path, "dit-model") ||
        !clean_p(req.qwen_model_path, "qwen-model") || !clean_p(req.video_vae_path, "video-vae") ||
        !clean_p(req.audio_vae_path, "audio-vae") || !clean_p(req.image_vae_path, "image-vae") ||
        !clean_p(req.upscaler_3d_path, "upscaler") || !clean_p(req.controlnet_path, "controlnet") ||
        !clean_p(req.control_video_path, "control-video") || !clean_p(req.control_image_path, "control-image") ||
        !clean_p(req.control_inpaint_mask_path, "control-inpaint-mask") ||
        !clean_p(req.control_source_video_path, "control-source-video") ||
        !clean_p(req.pass2_control_video_path, "pass2-control-video") ||
        !clean_p(req.prompt_cache_dir, "prompt-cache-dir") ||
        !clean_p(req.save_latent_path, "save-latent") ||
        !clean_p(req.from_latent_path, "from-latent") ||
        !clean_p(req.stage_a_batch_path, "stage-a-batch") ||
        !clean_p(req.save_cond_path, "save-cond") ||
        !clean_p(req.from_cond_path, "from-cond") ||
        !clean_p(req.color_anchor_latent_path, "color-anchor-latent")) {
        return false;
    }
    for (const auto& l : req.loras) if (!clean_p(l.path, "lora")) return false;
    for (const auto& l : req.pass2_loras) if (!clean_p(l.path, "pass2-lora")) return false;

    if (!req.controlnet_path.empty()) {
        const bool is_bare_name = (req.controlnet_path.find('/') == std::string::npos &&
                                   req.controlnet_path.find('\\') == std::string::npos &&
                                   !req.controlnet_path.starts_with("synth://"));
        if (is_bare_name) {
            const std::filesystem::path base = req.models_dir.empty()
                ? std::filesystem::path(r9700::default_models_dir())
                : std::filesystem::path(req.models_dir);
            req.controlnet_path = (base / "model_patches" / req.controlnet_path).string();
        }
        const bool has_any_control_media =
            !req.control_video_path.empty() || !req.control_image_path.empty() || !req.pass2_control_video_path.empty();
        if (!from_latent) {
            if (req.control_strength > 0.0f) {
                if (req.control_video_path.empty() && req.control_image_path.empty()) {
                    set_err(err, "--controlnet requires --control-video or --control-image when control_strength > 0");
                    return false;
                }
                if (req.control_mode == H3ControlNetMode::Inpaint && req.control_inpaint_mask_path.empty()) {
                    set_err(err, "--control-mode inpaint requires --control-inpaint-mask");
                    return false;
                }
            }
            if (req.pass2_controlnet && req.effective_pass2_control_strength() > 0.0f && !has_any_control_media) {
                set_err(err, "--pass2-controlnet requires --pass2-control-video, --control-video, or --control-image when pass2 control strength > 0");
                return false;
            }
        }
    }

    H3FullModeSpec sp{};
    sp.mode = req.mode; sp.width = req.width; sp.height = req.height; sp.auto_align_canvas = false;
    sp.length = req.frames; sp.seed = req.seed; sp.steps = req.steps; sp.denoise = req.denoise;
    sp.cfg = req.cfg; sp.prompt = req.prompt; sp.negative_prompt = req.negative_prompt;
    sp.text_len = std::max<int32_t>(1, req.text_len); sp.neg_text_len = std::max<int32_t>(1, req.neg_text_len);
    sp.shift_v = req.shift_v; sp.shift_a = req.shift_a; sp.dense_steps = req.dense_steps;
    sp.spark_topk = req.spark_topk;
    sp.spark_topk_schedule = req.spark_topk_schedule;
    sp.spark_layer_mask_reuse = req.spark_layer_mask_reuse;
    sp.reuse_kv = req.reuse_kv; sp.lock_audio = req.lock_audio;
    sp.solver = req.solver;
    sp.abm32_gamma = req.abm32_gamma;
    sp.pass2_abm32_gamma = req.pass2_abm32_gamma;
    sp.pass2_curvature_grid = req.pass2_curvature_grid;
    sp.tvd_beta = req.tvd_beta;
    sp.cfg_cache = req.cfg_cache;
    sp.dc_fbcache = req.dc_fbcache;
    sp.lora_compat = req.lora_compat;
    sp.mux_rgb24 = req.mux_rgb24;
    sp.cube_sparse = req.cube_sparse;
    sp.sink_decouple = req.sink_decouple;
    sp.outlier_protect = req.outlier_protect;
    sp.fast_master = req.fast_master;
    sp.unipc_3m = req.unipc_3m;
    sp.curvature_grid_v2 = req.curvature_grid_v2;
    sp.cube_sparse_v2 = req.cube_sparse_v2;
    sp.layer_adaptive_topk = req.layer_adaptive_topk;
    sp.b2_windowed_362f = req.b2_windowed_362f;
    sp.b2_window_overlap = req.b2_window_overlap;
    sp.image_fast = req.image_fast;
    sp.cn_cache_stride = req.cn_cache_stride;
    sp.cn_share_spark_mask = req.cn_share_spark_mask;
    sp.taylorseer = req.taylorseer;
    if (req.sink_decouple) {
        H3LayoutConfig lcfg = sp.layout_cfg.value_or(H3LayoutConfig{});
        lcfg.sink_decouple = true;
        sp.layout_cfg = std::move(lcfg);
    }
    sp.loras = (!req.twopass && req.loras.empty()) ? req.pass2_loras : req.loras;
    sp.dit_model_path = req.dit_model_path; sp.qwen_model_path = req.qwen_model_path;
    sp.video_vae_path = req.video_vae_path; sp.audio_vae_path = req.audio_vae_path; sp.image_vae_path = req.image_vae_path;
    sp.ref_image_size = req.ref_image_size_mode;
    if (!req.first_frame_path.empty()) sp.guides.push_back(H3GuideSpec::first_frame());
    if (!req.last_frame_path.empty()) sp.guides.push_back(H3GuideSpec::last_frame());
    for (const auto& g : req.guides) { if (g.media_path.empty()) { set_err(err, "empty guide media_path"); return false; } sp.guides.push_back(H3GuideSpec::add_guide(g.frame_idx, std::max<int32_t>(1, g.pixel_frames), 0)); }
    int32_t iw = req.ref_image_size_px > 0 ? req.ref_image_size_px : (req.width > 0 ? req.width : 1024);
    int32_t ih = req.ref_image_size_px > 0 ? req.ref_image_size_px : (req.height > 0 ? req.height : 1024);
    for (size_t i = 0; i < req.ref_images.size(); ++i) sp.ref_images.push_back({iw, ih, nullptr, 0});
    for (const auto& vd : req.ref_videos) sp.ref_videos.push_back({vd.width > 0 ? vd.width : req.width, vd.height > 0 ? vd.height : req.height, vd.frame_count > 0 ? vd.frame_count : req.frames, vd.has_soundtrack, vd.soundtrack_audio_latent_t, nullptr, 0, nullptr, 0});
    int32_t def_at = temporal_shape(req.frames).audio_latent_t;
    for (const auto& au : req.ref_audios) sp.ref_audios.push_back({au.audio_latent_t > 0 ? au.audio_latent_t : def_at, nullptr, 0});
    if (from_latent && has_probed_lmeta) {
        auto align32 = [](int32_t v, int32_t fallback) -> int32_t {
            int32_t x = v > 0 ? v : fallback;
            x = std::max<int32_t>(32, x);
            return ((x + 31) / 32) * 32;
        };
        if (sp.ref_images.empty() && sp.ref_videos.empty() && sp.ref_audios.empty()) {
            for (const auto& vm : probed_lmeta.mm_video_metas) {
                const int32_t vw = align32(static_cast<int32_t>(vm.shape[4]) * 16, req.width);
                const int32_t vh = align32(static_cast<int32_t>(vm.shape[3]) * 16, req.height);
                const bool is_pic = vm.prompt_tag.starts_with("<Picture") ||
                                    vm.comfy_kind == static_cast<int32_t>(H3ComfySegmentKind::RefImg);
                if (is_pic) {
                    sp.ref_images.push_back({vw, vh, nullptr, 0});
                } else {
                    sp.ref_videos.push_back({vw, vh, req.frames, false, 0, nullptr, 0, nullptr, 0});
                }
            }
            for (const auto& am : probed_lmeta.mm_audio_metas) {
                const int32_t at = am.shape[3] > 0 ? static_cast<int32_t>(am.shape[3]) : def_at;
                sp.ref_audios.push_back({at, nullptr, 0});
            }
        }
        if (sp.mode == H3GenerationMode::FL2VA && sp.guides.empty()) {
            sp.guides.push_back(H3GuideSpec::first_frame());
        }
    }
    if (!req.controlnet_path.empty()) {
        sp.controlnet.enabled = true;
        sp.controlnet.model_patch_path = req.controlnet_path;
        sp.controlnet.mode = req.control_mode;
        sp.controlnet.control_video_path = req.control_video_path;
        sp.controlnet.control_image_path = req.control_image_path;
        sp.controlnet.inpaint_mask_path = req.control_inpaint_mask_path;
        sp.controlnet.source_video_path = req.control_source_video_path;
        sp.controlnet.strength = req.control_strength;
        sp.controlnet.start_percent = req.control_start;
        sp.controlnet.end_percent = req.control_end;
        sp.controlnet.pass2_enabled = req.pass2_controlnet;
        sp.controlnet.pass2_control_video_path = req.pass2_control_video_path;
        sp.controlnet.pass2_strength = req.pass2_control_strength;
        sp.controlnet.pass2_start_percent = req.pass2_control_start;
        sp.controlnet.pass2_end_percent = req.pass2_control_end;
        sp.controlnet.has_control_video = !req.control_video_path.empty() || !req.control_image_path.empty() || !req.pass2_control_video_path.empty();
        sp.controlnet.has_mask = !req.control_inpaint_mask_path.empty();
        sp.controlnet.has_source_video = !req.control_source_video_path.empty();
    }
    if (req.twopass) {
        std::vector<H3LoraSpec> s2_loras = req.pass2_loras;
        sp.twopass = H3TwoPassSpec{};
        sp.twopass.enabled = true;
        sp.twopass.stage2_width = req.pass2_width;
        sp.twopass.stage2_height = req.pass2_height;
        sp.twopass.stage2_steps = req.pass2_steps;
        sp.twopass.stage2_denoise = req.pass2_denoise;
        sp.twopass.stage2_cfg = req.pass2_cfg;
        sp.twopass.stage2_shift_v = req.shift_v;
        sp.twopass.stage2_shift_a = req.shift_a;
        sp.twopass.stage2_dense_steps = req.pass2_dense_steps;
        sp.twopass.stage2_spark_topk = req.spark_topk;
        sp.twopass.stage2_reuse_kv = req.reuse_kv;
        sp.twopass.stage2_lock_audio = true;
        sp.twopass.stage2_seed_override = req.pass2_seed_override;
        sp.twopass.stage2_seed_offset = 0;
        sp.twopass.stage2_loras = std::move(s2_loras);
        sp.twopass.upscaler_3d_path = req.upscaler_3d_path;
        sp.twopass.vram_budget_mib = 32768.0;
        sp.twopass.allow_aspect_stretch = req.allow_aspect_stretch;
        sp.twopass.stage2_spark_topk_schedule = req.pass2_spark_topk_schedule;
        sp.twopass.stage2_spark_layer_mask_reuse = req.spark_layer_mask_reuse;
    }
    H3ValidatedModePlan val{};
    std::string val_err;
    if (!validate_h3_full_mode_spec(sp, val, &val_err)) {
        if (sp.solver == "unipc" && val_err.find("invalid solver") != std::string::npos) {
            // Compatibility fallback until h3_full_modes_plan.cpp natively accepts "unipc";
            // out_plan.full_spec.solver and out_plan.request.solver remain "unipc".
            H3FullModeSpec sp_compat = sp;
            sp_compat.solver = "abm32";
            val_err.clear();
            if (!validate_h3_full_mode_spec(sp_compat, val, &val_err)) {
                set_err(err, std::move(val_err));
                return false;
            }
        } else {
            set_err(err, std::move(val_err));
            return false;
        }
    }
    bool is_tp = val.twopass_plan.has_value();
    const double b2_est_mib = (is_tp && val.twopass_plan->vram_stages.size() > 3)
        ? val.twopass_plan->vram_stages[3].estimated_peak_mib
        : 24500.0;
    out_plan = {std::move(req), std::move(sp), std::move(val), {
        {H3PipelineStageId::StageA_EncodeCond, "A", "StageA_EncodeCond", !from_latent, 11400.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageB1_Pass1DiT, "B1", "StageB1_Pass1DiT", !from_latent, 22900.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageC_LatentUpscale3D, "C", "StageC_LatentUpscale3D", is_tp, 23900.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageB2_Pass2DiT, "B2", "StageB2_Pass2DiT", is_tp, b2_est_mib, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageD_DecodeMux, "D", "StageD_DecodeMux", req.decode_enabled, 7400.0, kParityVmmPostFreeGateMiB},
    }, is_tp};
    return true;
}

bool parse_and_plan_parity_cli(std::span<const std::string> args, FullModeExecutionPlan& out_plan, std::string* err) {
    ParityCliRequest req{}; return parse_parity_cli_args(args, req, err, false) && build_full_mode_execution_plan(req, out_plan, err);
}

bool parse_and_plan_server_parity_json(std::string_view json_body, FullModeExecutionPlan& out_plan, std::string* err, bool from_http_json) {
    ParityCliRequest req{}; return parse_server_parity_request_json(json_body, req, err, from_http_json) && build_full_mode_execution_plan(req, out_plan, err);
}

std::string format_parity_plan_json(const FullModeExecutionPlan& plan) {
    const auto& r = plan.request; const auto& v = plan.validated;
    std::ostringstream os;
    os << "{\"mode\":\"" << to_string(v.mode) << "\",\"width\":" << v.aligned_width << ",\"height\":" << v.aligned_height
       << ",\"frames\":" << v.temporal.frame_count << ",\"video_latent_t\":" << v.temporal.video_latent_t
       << ",\"audio_latent_t\":" << v.temporal.audio_latent_t << ",\"steps\":" << v.sample_cfg.steps
       << ",\"dense_steps\":" << v.sample_cfg.dense_steps
       << ",\"denoise\":" << v.sample_cfg.denoise << ",\"cfg\":" << v.cfg_plan.cfg_scale << ",\"cfg_branches\":" << v.cfg_plan.num_branches
       << ",\"lock_audio\":" << (v.sample_cfg.lock_audio ? "true" : "false") << ",\"twopass\":" << (plan.is_twopass ? "true" : "false")
       << ",\"video_vae_mode\":\"" << json_esc(r.video_vae_mode) << "\""
       << ",\"solver\":\"" << json_esc(r.solver) << "\""
       << ",\"abm32_gamma\":" << r.abm32_gamma
       << ",\"pass2_abm32_gamma\":" << r.pass2_abm32_gamma
       << ",\"lora_compat\":\"" << json_esc(r.lora_compat) << "\""
       << ",\"mux_rgb24\":" << (r.mux_rgb24 ? "true" : "false")
       << ",\"pixel_format\":\"" << (r.mux_rgb24 ? "rgb24" : "yuv420p") << "\""
       << ",\"pass2_curvature_grid\":" << (r.pass2_curvature_grid ? "true" : "false")
       << ",\"tvd_beta\":" << r.tvd_beta
       << ",\"cfg_cache\":" << (r.cfg_cache ? "true" : "false")
       << ",\"dc_fbcache\":" << (r.dc_fbcache ? "true" : "false")
       << ",\"color_anchor_beta\":" << r.color_anchor_beta
       << ",\"spark_topk\":" << v.sample_cfg.spark_topk
       << ",\"cube_sparse\":" << (r.cube_sparse ? "true" : "false")
       << ",\"cube_keep\":" << r.cube_keep
       << ",\"sink_decouple\":" << (r.sink_decouple ? "true" : "false")
       << ",\"outlier_protect\":" << (r.outlier_protect ? "true" : "false")
       << ",\"fast_master\":" << (r.fast_master ? "true" : "false")
       << ",\"unipc_3m\":" << (r.unipc_3m ? "true" : "false")
       << ",\"curvature_grid_v2\":" << (r.curvature_grid_v2 ? "true" : "false")
       << ",\"cube_sparse_v2\":" << (r.cube_sparse_v2 ? "true" : "false")
       << ",\"layer_adaptive_topk\":" << (r.layer_adaptive_topk ? "true" : "false")
       << ",\"b2_windowed_362f\":" << (r.b2_windowed_362f ? "true" : "false")
       << ",\"b2_window_overlap\":" << r.b2_window_overlap
       << ",\"image_fast\":" << (r.image_fast ? "true" : "false")
       << ",\"cn_cache_stride\":" << r.cn_cache_stride
       << ",\"cn_share_spark_mask\":" << (r.cn_share_spark_mask ? "true" : "false")
       << ",\"taylorseer\":" << (r.taylorseer ? "true" : "false")
       << ",\"loras_count\":" << v.loras.size() << ",\"keyframes_count\":" << v.keyframes.size()
       << ",\"refs_count\":" << v.ref_blocks.size() << ",\"out_path\":\"" << json_esc(r.out_path) << "\"";
    if (!r.save_latent_path.empty()) {
        os << ",\"save_latent_path\":\"" << json_esc(resolve_save_latent_output_path(r)) << "\"";
    }
    if (!r.from_latent_path.empty()) {
        os << ",\"from_latent_path\":\"" << json_esc(r.from_latent_path) << "\"";
    }
    if (!r.stage_a_batch_path.empty()) {
        os << ",\"stage_a_batch_path\":\"" << json_esc(r.stage_a_batch_path) << "\"";
    }
    if (!r.save_cond_path.empty()) {
        os << ",\"save_cond_path\":\"" << json_esc(r.save_cond_path) << "\"";
    }
    if (!r.from_cond_path.empty()) {
        os << ",\"from_cond_path\":\"" << json_esc(r.from_cond_path) << "\"";
    }
    if (!r.color_anchor_latent_path.empty()) {
        os << ",\"color_anchor_latent_path\":\"" << json_esc(r.color_anchor_latent_path) << "\"";
    }
    if (!r.extend_spec.empty()) {
        os << ",\"extend_spec\":\"" << json_esc(r.extend_spec) << "\"";
    }
    os << ",\"decode_enabled\":" << (r.decode_enabled ? "true" : "false");
    if (!r.canvas_path.empty()) {
        os << ",\"canvas_path\":\"" << json_esc(r.canvas_path) << "\"";
    }
    if (!r.mask_path.empty()) {
        os << ",\"mask_path\":\"" << json_esc(r.mask_path) << "\",\"mask_feather_px\":" << r.mask_feather_px;
    }
    if (r.dynamic_shift) {
        os << ",\"dynamic_shift\":true";
    }
    if (v.twopass_plan.has_value()) {
        const auto& tp = *v.twopass_plan;
        const bool p2_cn_en = plan.full_spec.controlnet.enabled && plan.full_spec.controlnet.pass2_enabled;
        os << ",\"pass2\":{\"width\":" << tp.stage2_width << ",\"height\":" << tp.stage2_height << ",\"steps\":" << tp.stage2_sample_cfg.steps
           << ",\"dense_steps\":" << tp.stage2_sample_cfg.dense_steps
           << ",\"denoise\":" << tp.stage2_sample_cfg.denoise << ",\"lock_audio\":" << (tp.stage2_sample_cfg.lock_audio ? "true" : "false")
           << ",\"loras_count\":" << tp.stage2_loras.size()
           << ",\"controlnet_enabled\":" << (p2_cn_en ? "true" : "false")
           << ",\"controlnet_strength\":" << tp.stage2_controlnet_strength
           << ",\"controlnet_start\":" << tp.stage2_controlnet_start_percent
           << ",\"controlnet_end\":" << tp.stage2_controlnet_end_percent;
        const std::string& p2_ctrl_vid = plan.full_spec.controlnet.effective_pass2_control_video_path();
        if (p2_cn_en && !p2_ctrl_vid.empty()) {
            os << ",\"control_video\":\"" << json_esc(p2_ctrl_vid) << "\"";
        }
        os << ",\"controlnet_active_steps\":[";
        for (size_t i = 0; i < tp.stage2_controlnet_active_steps.size(); ++i) {
            if (i > 0) os << ",";
            os << static_cast<int>(tp.stage2_controlnet_active_steps[i]);
        }
        os << "]}";
    }
    os << "}"; return os.str();
}

std::string resolve_save_latent_output_path(const ParityCliRequest& req) {
    if (req.save_latent_path.empty()) return {};
    if (req.save_latent_path != "auto") return req.save_latent_path;
    const std::filesystem::path out_p(req.out_path.empty() ? std::string("h3_out.mp4") : req.out_path);
    const std::filesystem::path stem_p = out_p.has_parent_path()
        ? (out_p.parent_path() / out_p.stem())
        : out_p.stem();
    return stem_p.string() + ".latent.safetensors";
}

} // namespace r9700::app

#include "h3/h3_paths.hpp"
#include "app/h3_server_parity_api.hpp"
#include "models/h3/h3_latent_relay.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <sstream>
#include <utility>

namespace r9700::app {
namespace {
namespace fs = std::filesystem;

std::string esc(std::string_view s) {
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

const char* bstr(bool v) noexcept { return v ? "true" : "false"; }

std::string fmt_f64(double v) {
    if (!std::isfinite(v)) return "0.0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

ServerHttpResponse make_error_response(int status, std::string_view code, std::string_view msg) {
    std::ostringstream os;
    os << "{\"ok\":false,\"status\":" << status << ",\"error\":{\"code\":\"" << esc(code)
       << "\",\"message\":\"" << esc(msg) << "\"}}";
    return ServerHttpResponse{status, "application/json", os.str()};
}

std::string strip_query_and_slash(std::string_view path) {
    const size_t q = path.find('?');
    std::string_view clean = (q == std::string_view::npos) ? path : path.substr(0, q);
    while (clean.size() > 1 && clean.back() == '/') clean.remove_suffix(1);
    return std::string(clean);
}

ServerParityModelAssetStatus probe_one_asset(
    std::string role, const std::string& explicit_path, const fs::path& base, std::string_view rel_default) {
    ServerParityModelAssetStatus st{std::move(role), {}, false, true, 0};
    const fs::path p = explicit_path.empty() ? (base / rel_default) : fs::path(explicit_path);
    st.path = p.string();
    st.lossless_allowed = !is_forbidden_lossy_quant_identifier(st.path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec) && !ec) {
        st.exists = true;
        const auto sz = fs::file_size(p, ec);
        if (!ec) st.size_bytes = static_cast<uint64_t>(sz);
    }
    return st;
}

void append_loras_json(std::ostringstream& os, const std::vector<models::h3::H3LoraSpec>& loras) {
    os << "[";
    for (size_t i = 0; i < loras.size(); ++i) {
        if (i) os << ",";
        os << "{\"path\":\"" << esc(loras[i].path) << "\",\"strength\":" << fmt_f64(loras[i].strength)
           << ",\"is_turbo\":" << bstr(loras[i].is_turbo) << "}";
    }
    os << "]";
}

std::string serialize_plan_response_json(const FullModeExecutionPlan& plan) {
    const auto& v = plan.validated;
    std::ostringstream os;
    os << "{\"ok\":true,\"schema_version\":\"h3.server.plan.v1\",\"mode\":\"" << esc(models::h3::to_string(v.mode))
       << "\",\"is_twopass\":" << bstr(plan.is_twopass) << ",\"width\":" << v.aligned_width
       << ",\"height\":" << v.aligned_height << ",\"frames\":" << v.temporal.frame_count
       << ",\"video_latent_t\":" << v.temporal.video_latent_t << ",\"audio_latent_t\":" << v.temporal.audio_latent_t
       << ",\"steps\":" << v.sample_cfg.steps << ",\"denoise\":" << fmt_f64(v.sample_cfg.denoise)
       << ",\"shift_v\":" << fmt_f64(v.sample_cfg.shift_v) << ",\"shift_a\":" << fmt_f64(v.sample_cfg.shift_a)
       << ",\"lock_audio\":" << bstr(v.sample_cfg.lock_audio)
       << ",\"solver\":\"" << esc(plan.request.solver)
       << "\",\"lora_compat\":\"" << esc(plan.request.lora_compat)
       << "\",\"mux_rgb24\":" << bstr(plan.request.mux_rgb24)
       << ",\"pixel_format\":\"" << (plan.request.mux_rgb24 ? "rgb24" : "yuv420p")
       << "\",\"pass2_curvature_grid\":" << bstr(plan.request.pass2_curvature_grid)
       << ",\"tvd_beta\":" << fmt_f64(plan.request.tvd_beta)
       << ",\"cfg_cache\":" << bstr(plan.request.cfg_cache)
       << ",\"dc_fbcache\":" << bstr(plan.request.dc_fbcache)
       << ",\"long_take_windowed\":" << bstr(v.temporal.frame_count > 362)
       << ",\"cfg\":{\"scale\":" << fmt_f64(v.cfg_plan.cfg_scale) << ",\"enabled\":" << bstr(v.cfg_plan.enabled)
       << ",\"branches\":" << v.cfg_plan.num_branches << ",\"negative_prompt\":\"" << esc(v.cfg_plan.negative_prompt)
       << "\"},\"loras_count\":" << v.loras.size() << ",\"loras\":";
    append_loras_json(os, v.loras);
    os << ",\"keyframes_count\":" << v.keyframes.size() << ",\"keyframes\":[";
    for (size_t i = 0; i < v.keyframes.size(); ++i) {
        if (i) os << ",";
        os << "{\"raw_frame_idx\":" << v.keyframes[i].raw_frame_idx
           << ",\"resolved_frame_index\":" << v.keyframes[i].resolved_frame_index
           << ",\"guide_pixel_frames\":" << v.keyframes[i].guide_pixel_frames << "}";
    }
    os << "],\"refs_count\":" << v.ref_blocks.size() << ",\"ref_images_count\":" << plan.request.ref_images.size()
       << ",\"ref_videos_count\":" << plan.request.ref_videos.size()
       << ",\"ref_audios_count\":" << plan.request.ref_audios.size() << ",\"ref_tags\":[";
    for (size_t i = 0; i < v.ref_presentation.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(v.ref_presentation[i].tag) << "\"";
    }
    os << "],\"packed_seq_len\":" << v.pos_layout.packed.seq_len << ",\"stages\":[";
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        if (i) os << ",";
        os << "{\"code\":\"" << esc(plan.stages[i].stage_code) << "\",\"name\":\"" << esc(plan.stages[i].stage_name)
           << "\",\"enabled\":" << bstr(plan.stages[i].enabled)
           << ",\"estimated_peak_mib\":" << fmt_f64(plan.stages[i].estimated_peak_mib)
           << ",\"post_free_gate_mib\":" << plan.stages[i].post_free_gate_mib << "}";
    }
    os << "]";
    if (v.twopass_plan.has_value()) {
        const auto& tp = *v.twopass_plan;
        os << ",\"pass2\":{\"width\":" << tp.stage2_width << ",\"height\":" << tp.stage2_height
           << ",\"steps\":" << tp.stage2_sample_cfg.steps << ",\"denoise\":" << fmt_f64(tp.stage2_sample_cfg.denoise)
           << ",\"cfg_scale\":" << fmt_f64(tp.stage2_cfg_plan.cfg_scale)
           << ",\"shift_v\":" << fmt_f64(tp.stage2_sample_cfg.shift_v)
           << ",\"shift_a\":" << fmt_f64(tp.stage2_sample_cfg.shift_a)
           << ",\"lock_audio\":" << bstr(tp.stage2_sample_cfg.lock_audio)
           << ",\"requires_lora_refold\":" << bstr(tp.requires_lora_refold_before_b2) << ",\"loras\":";
        append_loras_json(os, tp.stage2_loras);
        os << "}";
    }
    os << ",\"canonical_plan\":" << format_parity_plan_json(plan) << "}";
    return os.str();
}

std::string serialize_job_record_json(const ServerParityJobRecord& rec, const Tier1BridgeResult& res) {
    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(rec.job_id) << "\",\"status\":\"" << esc(rec.status)
       << "\",\"mode\":\"" << esc(rec.mode) << "\",\"is_twopass\":" << bstr(rec.is_twopass)
       << ",\"dry_run\":" << bstr(rec.dry_run) << ",\"created_unix_ms\":" << rec.created_unix_ms
       << ",\"total_elapsed_ms\":" << fmt_f64(rec.total_elapsed_ms) << ",\"stage_order\":[";
    for (size_t i = 0; i < res.pipeline_result.stage_order.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(res.pipeline_result.stage_order[i]) << "\"";
    }
    os << "],\"b2_audio_bit_exact_locked\":" << bstr(res.pipeline_result.b2_audio_bit_exact_locked)
       << ",\"encoded_media\":{\"ref_videos\":" << res.encoded_ref_videos
       << ",\"ref_audios\":" << res.encoded_ref_audios << ",\"guide_items\":" << res.encoded_guide_items
       << ",\"upscaler_invoked\":" << bstr(res.upscaler_invoked)
       << ",\"decode_invoked\":" << bstr(res.decode_invoked) << "},\"pass_traces\":[";
    for (size_t i = 0; i < res.pass_traces.size(); ++i) {
        const auto& pt = res.pass_traces[i];
        if (i) os << ",";
        os << "{\"stage_code\":\"" << esc(pt.stage_code) << "\",\"width\":" << pt.width
           << ",\"height\":" << pt.height << ",\"frames\":" << pt.frame_count
           << ",\"denoise\":" << fmt_f64(pt.denoise) << ",\"cfg_scale\":" << fmt_f64(pt.cfg_scale)
           << ",\"lock_audio\":" << bstr(pt.lock_audio) << ",\"model_evals\":" << pt.model_evals
           << ",\"cond_evals\":" << pt.cond_evals << ",\"uncond_evals\":" << pt.uncond_evals
           << ",\"used_video_init\":" << bstr(pt.used_video_init)
           << ",\"used_audio_init\":" << bstr(pt.used_audio_init)
           << ",\"used_reinject_engine\":" << bstr(pt.used_reinject_engine) << "}";
    }
    os << "],\"lora_history\":[";
    for (size_t i = 0; i < res.lora_history.size(); ++i) {
        const auto& lh = res.lora_history[i];
        if (i) os << ",";
        os << "{\"stage_code\":\"" << esc(lh.stage_code) << "\",\"loras_count\":" << lh.active_loras.size()
           << ",\"planned_fold_ops\":" << lh.planned_fold_ops
           << ",\"refolded_from_prev_pass\":" << bstr(lh.refolded_from_prev_pass) << "}";
    }
    const auto& m = rec.release_manifest;
    os << "],\"release_manifest\":{\"schema_version\":\"" << esc(m.schema_version)
       << "\",\"build_version\":\"" << esc(m.build_version) << "\",\"run_id\":\"" << esc(m.run_id)
       << "\",\"output_mp4_path\":\"" << esc(m.output_mp4_path)
       << "\",\"solver\":\"" << esc(m.solver)
       << "\",\"lora_compat\":\"" << esc(m.lora_compat)
       << "\",\"pixel_format\":\"" << esc(m.pixel_format)
       << "\",\"pass2_controlnet\":" << bstr(m.pass2_controlnet)
       << ",\"long_take_windowed\":" << bstr(m.long_take_windowed)
       << ",\"stages_count\":" << m.stages.size()
       << ",\"gate\":{\"passed\":" << bstr(m.gate.passed) << ",\"stages_complete\":" << bstr(m.gate.stages_complete)
       << ",\"zero_int4_verified\":" << bstr(m.gate.zero_int4_verified)
       << ",\"max_vmm_post_free_mib\":" << m.gate.max_vmm_post_free_mib << "}}}";
    return os.str();
}

struct WaveJsonField {
    enum class Kind { Null, Bool, Num, Str, Other } kind = Kind::Null;
    bool b = false;
    double n = 0.0;
    uint64_t u = 0;
    bool is_uint = false;
    std::string s;
};

bool parse_flat_json_object(
    std::string_view src,
    std::unordered_map<std::string, WaveJsonField>& out,
    std::string* err) {
    out.clear();
    size_t p = 0;
    auto ws = [&]() {
        while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
    };
    auto parse_str = [&](std::string& dst) -> bool {
        ws();
        if (p >= src.size() || src[p] != '"') return false;
        ++p;
        dst.clear();
        while (p < src.size()) {
            char c = src[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= src.size()) return false;
                char e = src[p++];
                switch (e) {
                    case '"': dst.push_back('"'); break;
                    case '\\': dst.push_back('\\'); break;
                    case '/': dst.push_back('/'); break;
                    case 'b': dst.push_back('\b'); break;
                    case 'f': dst.push_back('\f'); break;
                    case 'n': dst.push_back('\n'); break;
                    case 'r': dst.push_back('\r'); break;
                    case 't': dst.push_back('\t'); break;
                    case 'u':
                        if (p + 4 > src.size()) return false;
                        p += 4;
                        dst.push_back('?');
                        break;
                    default: return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                return false;
            } else {
                dst.push_back(c);
            }
        }
        return false;
    };
    constexpr int kMaxJsonDepth = 64;
    bool depth_exceeded = false;
    std::function<bool(WaveJsonField&, int)> parse_val;
    parse_val = [&](WaveJsonField& val, int depth) -> bool {
        if (depth > kMaxJsonDepth) {
            depth_exceeded = true;
            return false;
        }
        ws();
        if (p >= src.size()) return false;
        const char c = src[p];
        if (c == '"') {
            val.kind = WaveJsonField::Kind::Str;
            return parse_str(val.s);
        }
        if (c == 't' && src.substr(p, 4) == "true") {
            p += 4; val.kind = WaveJsonField::Kind::Bool; val.b = true; return true;
        }
        if (c == 'f' && src.substr(p, 5) == "false") {
            p += 5; val.kind = WaveJsonField::Kind::Bool; val.b = false; return true;
        }
        if (c == 'n' && src.substr(p, 4) == "null") {
            p += 4; val.kind = WaveJsonField::Kind::Null; return true;
        }
        if (c == '{') {
            if (depth >= kMaxJsonDepth) { depth_exceeded = true; return false; }
            ++p; ws();
            val.kind = WaveJsonField::Kind::Other;
            if (p < src.size() && src[p] == '}') { ++p; return true; }
            while (true) {
                std::string k; WaveJsonField nested;
                if (!parse_str(k)) return false;
                ws(); if (p >= src.size() || src[p] != ':') return false; ++p;
                if (!parse_val(nested, depth + 1)) return false;
                ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == '}') { ++p; return true; }
                return false;
            }
        }
        if (c == '[') {
            if (depth >= kMaxJsonDepth) { depth_exceeded = true; return false; }
            ++p; ws();
            val.kind = WaveJsonField::Kind::Other;
            if (p < src.size() && src[p] == ']') { ++p; return true; }
            while (true) {
                WaveJsonField elem;
                if (!parse_val(elem, depth + 1)) return false;
                ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == ']') { ++p; return true; }
                return false;
            }
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const size_t start = p;
            if (src[p] == '-') ++p;
            if (p >= src.size() || !std::isdigit(static_cast<unsigned char>(src[p]))) return false;
            while (p < src.size() && std::isdigit(static_cast<unsigned char>(src[p]))) ++p;
            bool is_float = false;
            if (p < src.size() && src[p] == '.') {
                is_float = true; ++p;
                if (p >= src.size() || !std::isdigit(static_cast<unsigned char>(src[p]))) return false;
                while (p < src.size() && std::isdigit(static_cast<unsigned char>(src[p]))) ++p;
            }
            if (p < src.size() && (src[p] == 'e' || src[p] == 'E')) {
                is_float = true; ++p;
                if (p < src.size() && (src[p] == '+' || src[p] == '-')) ++p;
                if (p >= src.size() || !std::isdigit(static_cast<unsigned char>(src[p]))) return false;
                while (p < src.size() && std::isdigit(static_cast<unsigned char>(src[p]))) ++p;
            }
            const std::string num_s(src.substr(start, p - start));
            char* ep = nullptr;
            val.n = std::strtod(num_s.c_str(), &ep);
            if (ep == num_s.c_str() || *ep != '\0' || !std::isfinite(val.n)) return false;
            val.kind = WaveJsonField::Kind::Num;
            if (!is_float && num_s[0] != '-') {
                char* uep = nullptr;
                unsigned long long uv = std::strtoull(num_s.c_str(), &uep, 10);
                if (uep && *uep == '\0') {
                    val.u = static_cast<uint64_t>(uv);
                    val.is_uint = true;
                }
            } else if (val.n >= 0.0) {
                val.u = static_cast<uint64_t>(val.n);
                val.is_uint = true;
            }
            return true;
        }
        return false;
    };

    ws();
    if (p >= src.size() || src[p] != '{') {
        if (err) *err = "expected JSON object";
        return false;
    }
    ++p;
    ws();
    if (p < src.size() && src[p] == '}') {
        ++p; ws();
        if (p != src.size()) { if (err) *err = "trailing characters after JSON object"; return false; }
        return true;
    }
    while (true) {
        std::string key;
        WaveJsonField val;
        if (!parse_str(key)) { if (err) *err = "invalid JSON key"; return false; }
        ws();
        if (p >= src.size() || src[p] != ':') { if (err) *err = "expected ':' after key"; return false; }
        ++p;
        if (!parse_val(val, 1)) {
            if (err) {
                *err = depth_exceeded
                    ? "JSON nesting depth exceeded (max 64)"
                    : ("invalid JSON value for key: " + key);
            }
            return false;
        }
        out[std::move(key)] = std::move(val);
        ws();
        if (p < src.size() && src[p] == ',') { ++p; continue; }
        if (p < src.size() && src[p] == '}') {
            ++p; ws();
            if (p != src.size()) { if (err) *err = "trailing characters after JSON object"; return false; }
            return true;
        }
        if (err) *err = "expected ',' or '}' in JSON object";
        return false;
    }
}

std::string serialize_wave_pool_status_fields(const H3ServerParityApi::WavePoolWatermarkStatus& st, size_t active_cond_files, size_t total_shots) {
    std::ostringstream os;
    os << "\"static_cache_bytes\":" << st.static_cache_bytes
       << ",\"dynamic_pool_bytes\":" << st.dynamic_pool_bytes
       << ",\"total_pool_bytes\":" << (st.static_cache_bytes + st.dynamic_pool_bytes)
       << ",\"dynamic_high_water_bytes\":" << st.dynamic_high_water_bytes
       << ",\"hard_cap_bytes\":" << st.hard_cap_bytes
       << ",\"max_pending_shots\":60"
       << ",\"pending_shots\":" << st.pending_shots
       << ",\"approved_shots\":" << st.approved_shots
       << ",\"rejected_shots\":" << st.rejected_shots
       << ",\"total_shots\":" << total_shots
       << ",\"active_cond_files\":" << active_cond_files
       << ",\"backpressure_active\":" << bstr(st.backpressure_active);
    return os.str();
}

bool has_dotdot_or_nul(std::string_view raw) {
    if (raw.find('\0') != std::string_view::npos) return true;
    const fs::path p(raw);
    for (const auto& part : p) {
        if (part == "..") return true;
    }
    return false;
}

bool is_path_strictly_inside(const fs::path& target_canon, const fs::path& base_canon) {
    if (target_canon.empty() || base_canon.empty()) return false;
    const fs::path rel = target_canon.lexically_relative(base_canon);
    if (rel.empty() || rel == ".") return false;
    for (const auto& part : rel) {
        if (part == "..") return false;
    }
    return true;
}

bool has_symlink_component_from(const fs::path& base, const fs::path& rel_or_abs) {
    std::error_code ec;
    if (fs::is_symlink(rel_or_abs, ec)) return true;
    fs::path cur = base;
    const fs::path rel = rel_or_abs.is_absolute() ? rel_or_abs.lexically_relative(base) : rel_or_abs;
    for (const auto& part : rel) {
        if (part.empty() || part == ".") continue;
        if (part == "..") return true;
        cur /= part;
        if (fs::is_symlink(cur, ec)) return true;
    }
    return false;
}

bool confine_wave_path_to_out_dir(
    const std::string& out_dir,
    std::string& p,
    const char* label,
    std::string& err_out) {
    if (p.empty()) return true;
    if (out_dir.empty()) {
        err_out = std::string(label) + " rejected: server out_dir must be configured for wave paths";
        return false;
    }
    if (has_dotdot_or_nul(p)) {
        err_out = std::string(label) + " rejected: path traversal ('..') or NUL is forbidden";
        return false;
    }
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    ec.clear();
    const fs::path base_out = fs::weakly_canonical(fs::path(out_dir), ec);
    if (ec || base_out.empty()) {
        err_out = "failed to canonicalize server out_dir";
        return false;
    }
    const fs::path raw_p(p);
    const fs::path joined = raw_p.is_absolute() ? raw_p : (base_out / raw_p);
    if (fs::is_symlink(joined, ec)) {
        err_out = std::string(label) + " rejected: symlinks are forbidden";
        return false;
    }
    ec.clear();
    const fs::path canon = fs::weakly_canonical(joined, ec);
    if (ec || !is_path_strictly_inside(canon, base_out)) {
        err_out = std::string(label) + " rejected: must reside strictly inside server output directory";
        return false;
    }
    if (has_symlink_component_from(base_out, joined)) {
        err_out = std::string(label) + " rejected: symlinks are forbidden";
        return false;
    }
    p = canon.string();
    return true;
}

bool try_unlink_regular_file(const std::string& p, const std::string& out_dir) {
    if (p.empty() || out_dir.empty()) return false;
    if (has_dotdot_or_nul(p)) return false;
    std::error_code ec;
    const fs::path base_out = fs::weakly_canonical(fs::path(out_dir), ec);
    if (ec || base_out.empty()) return false;
    const fs::path fp(p);
    const fs::path joined = fp.is_absolute() ? fp : (base_out / fp);
    if (has_symlink_component_from(base_out, joined)) return false;
    ec.clear();
    const fs::path canon = fs::weakly_canonical(joined, ec);
    if (ec || !is_path_strictly_inside(canon, base_out)) return false;
    ec.clear();
    if (!fs::exists(canon, ec) || ec) return false;
    if (fs::is_symlink(canon, ec) || !fs::is_regular_file(canon, ec) || ec) return false;
    const bool removed = fs::remove(canon, ec);
    return !ec && removed;
}

uint64_t regular_file_size_or_zero(const std::string& p) {
    if (p.empty()) return 0;
    std::error_code ec;
    const fs::path fp(p);
    if (!fs::is_regular_file(fp, ec) || ec) return 0;
    const auto sz = fs::file_size(fp, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

}  // namespace

H3ServerParityApi::H3ServerParityApi(ServerParityApiConfig cfg) : cfg_(std::move(cfg)) {}

ServerParityCapabilities H3ServerParityApi::probe_capabilities() const {
    ServerParityCapabilities caps;
    caps.models_dir = cfg_.models_dir.empty() ? r9700::models::h3::default_models_dir() : cfg_.models_dir;
    caps.tier1_modes = {"t2va", "ref2va", "twopass_544_1088", "fl2va_guide", "rv2v", "voiceover_lipsync"};
    std::error_code ec;
    const fs::path base(caps.models_dir);
    caps.models_dir_exists = fs::is_directory(base, ec) && !ec;
    caps.assets = {
        probe_one_asset("dit_ref2va", cfg_.dit_model_path, base, "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors"),
        probe_one_asset("dit_fl2va", "", base, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        probe_one_asset("qwen3_vl", cfg_.qwen_model_path, base, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        probe_one_asset("video_vae", cfg_.video_vae_path, base, "vae/minimax_h3_video_vae_fp16.safetensors"),
        probe_one_asset("audio_vae", cfg_.audio_vae_path, base, "vae/minimax_h3_audio_vae_fp32.safetensors"),
        probe_one_asset("image_vae", cfg_.image_vae_path, base, "vae/minimax_h3_image_vae_fp16.safetensors"),
        probe_one_asset("upscaler_3d", cfg_.upscaler_3d_path, base, "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors"),
        probe_one_asset("controlnet_union20", "", base, "model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors")};
    if (cfg_.bridge_config.probe_weights_on_disk && caps.assets[0].exists && caps.assets[0].lossless_allowed) {
        models::h3::H3DitProbeReport rep{};
        if (models::h3::probe_h3_dit_safetensors(caps.assets[0].path, rep, nullptr)) {
            caps.dit_probed = true;
            caps.dit_num_layers = rep.num_layers;
            caps.dit_hidden_size = rep.hidden_size;
            caps.dit_has_int8_convrot = rep.has_int8_convrot;
        }
    }
    return caps;
}

std::string serialize_capabilities_json(const ServerParityCapabilities& caps) {
    std::ostringstream os;
    os << "{\"ok\":true,\"schema_version\":\"" << esc(caps.schema_version) << "\",\"models_dir\":\"" << esc(caps.models_dir)
       << "\",\"models_dir_exists\":" << bstr(caps.models_dir_exists) << ",\"lossless_only\":" << bstr(caps.lossless_only)
       << ",\"reject_int4\":" << bstr(caps.reject_int4) << ",\"reject_awq\":" << bstr(caps.reject_awq)
       << ",\"reject_gptq\":" << bstr(caps.reject_gptq) << ",\"spatial_alignment\":" << caps.spatial_alignment
       << ",\"min_frames\":" << caps.min_frames << ",\"frame_stride\":" << caps.frame_stride
       << ",\"temporal_formula\":\"" << esc(caps.temporal_formula) << "\",\"dit_probed\":" << bstr(caps.dit_probed)
       << ",\"dit_num_layers\":" << caps.dit_num_layers << ",\"dit_hidden_size\":" << caps.dit_hidden_size
       << ",\"dit_has_int8_convrot\":" << bstr(caps.dit_has_int8_convrot) << ",\"tier1_modes\":[";
    for (size_t i = 0; i < caps.tier1_modes.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(caps.tier1_modes[i]) << "\"";
    }
    os << "],\"assets\":[";
    for (size_t i = 0; i < caps.assets.size(); ++i) {
        const auto& a = caps.assets[i];
        if (i) os << ",";
        os << "{\"role\":\"" << esc(a.role) << "\",\"path\":\"" << esc(a.path) << "\",\"exists\":" << bstr(a.exists)
           << ",\"lossless_allowed\":" << bstr(a.lossless_allowed) << ",\"size_bytes\":" << a.size_bytes << "}";
    }
    os << "]}";
    return os.str();
}

void H3ServerParityApi::apply_default_paths(ParityCliRequest& req) const {
    req.models_dir = cfg_.models_dir.empty() ? r9700::models::h3::default_models_dir() : cfg_.models_dir;
    req.tokenizer_dir = cfg_.tokenizer_dir;
    req.dit_model_path = cfg_.dit_model_path;
    req.qwen_model_path = cfg_.qwen_model_path;
    req.video_vae_path = cfg_.video_vae_path;
    req.audio_vae_path = cfg_.audio_vae_path;
    req.image_vae_path = cfg_.image_vae_path;
    req.upscaler_3d_path = cfg_.upscaler_3d_path;
}

bool H3ServerParityApi::validate_and_confine_http_paths(
    ParityCliRequest& req,
    const std::string& default_job_stem,
    std::string* err) const {
    auto fail = [&](std::string msg) {
        if (err) *err = std::move(msg);
        return false;
    };
    std::error_code ec;
    const std::string stem = default_job_stem.empty() ? "h3_out" : default_job_stem;
    if (!cfg_.out_dir.empty()) {
        fs::create_directories(cfg_.out_dir, ec);
        ec.clear();
        const fs::path base_out = fs::weakly_canonical(fs::path(cfg_.out_dir), ec);
        if (ec || base_out.empty()) return fail("failed to canonicalize server out_dir");
        if (req.out_path.empty() || req.out_path == "build/h3_out.mp4") {
            const char* ext = (req.mode == models::h3::H3GenerationMode::H3Image) ? ".png" : ".mp4";
            req.out_path = (base_out / (stem + ext)).string();
        } else {
            if (has_dotdot_or_nul(req.out_path)) {
                return fail("out_path rejected: path traversal ('..') or NUL is forbidden");
            }
            const fs::path raw_p(req.out_path);
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_out / raw_p);
            if (has_symlink_component_from(base_out, joined)) {
                return fail("out_path rejected: symlinks are forbidden");
            }
            const fs::path canon_out = fs::weakly_canonical(joined, ec);
            if (ec || !is_path_strictly_inside(canon_out, base_out)) {
                return fail("out_path rejected: must reside strictly inside server output directory");
            }
            if (fs::exists(canon_out, ec) && !fs::is_regular_file(canon_out, ec)) {
                return fail("out_path rejected: existing destination is not a regular file");
            }
            req.out_path = canon_out.string();
        }
    } else if (!req.out_path.empty()) {
        if (has_dotdot_or_nul(req.out_path) || fs::path(req.out_path).is_absolute() ||
            fs::is_symlink(fs::path(req.out_path), ec)) {
            return fail("out_path rejected: unsafe path without configured server out_dir");
        }
    }

    const bool allow_synth = cfg_.bridge_config.synthetic.allow_synthetic_media;
    fs::path base_in;
    if (!cfg_.input_dir.empty()) {
        base_in = fs::weakly_canonical(fs::path(cfg_.input_dir), ec);
        if (ec || base_in.empty()) return fail("failed to canonicalize server input_dir");
    }

    auto check_media = [&](std::string& p, const char* label) -> bool {
        if (p.empty()) return true;
        if (has_dotdot_or_nul(p)) {
            return fail(std::string(label) + " rejected: path traversal ('..') or NUL is forbidden");
        }
        if (p.starts_with("synth://")) {
            if (!allow_synth) {
                return fail(std::string(label) + " rejected: synthetic media disabled on live server");
            }
            return true;
        }
        const fs::path raw_p(p);
        if (!base_in.empty()) {
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_in / raw_p);
            if (has_symlink_component_from(base_in, joined)) {
                return fail(std::string(label) + " rejected: symlinks are forbidden");
            }
            ec.clear();
            const fs::path canon_in = fs::weakly_canonical(joined, ec);
            if (ec || !is_path_strictly_inside(canon_in, base_in)) {
                return fail(std::string(label) + " rejected: must reside strictly inside --input-dir");
            }
            ec.clear();
            if (!allow_synth) {
                if (!fs::is_regular_file(canon_in, ec) || ec) {
                    return fail(std::string(label) + " rejected: input is not an existing regular file");
                }
            } else if (fs::exists(canon_in, ec) && !fs::is_regular_file(canon_in, ec)) {
                return fail(std::string(label) + " rejected: input is not a regular file");
            }
            p = canon_in.string();
            return true;
        }
        ec.clear();
        if (fs::is_symlink(raw_p, ec)) {
            return fail(std::string(label) + " rejected: symlinks are forbidden");
        }
        ec.clear();
        if (!allow_synth) {
            if (!fs::is_regular_file(raw_p, ec) || ec) {
                return fail(std::string(label) + " rejected: input is not an existing regular file");
            }
        } else if (fs::exists(raw_p, ec) && !fs::is_regular_file(raw_p, ec)) {
            return fail(std::string(label) + " rejected: input is not a regular file");
        }
        return true;
    };

    if (!check_media(req.first_frame_path, "first_frame") ||
        !check_media(req.last_frame_path, "last_frame")) {
        return false;
    }
    for (auto& g : req.guides) {
        if (!check_media(g.media_path, "guide")) return false;
    }
    for (auto& s : req.ref_images) {
        if (!check_media(s, "ref_image")) return false;
    }
    for (auto& v : req.ref_videos) {
        if (!check_media(v.path, "ref_video")) return false;
    }
    for (auto& a : req.ref_audios) {
        if (!check_media(a.path, "ref_audio")) return false;
    }
    if (!check_media(req.control_video_path, "control_video") ||
        !check_media(req.control_image_path, "control_image") ||
        !check_media(req.control_inpaint_mask_path, "control_inpaint_mask") ||
        !check_media(req.control_source_video_path, "control_source_video") ||
        !check_media(req.canvas_path, "canvas_path") ||
        !check_media(req.mask_path, "mask_path")) {
        return false;
    }
    if (!req.controlnet_path.empty()) {
        if (has_dotdot_or_nul(req.controlnet_path)) {
            return fail("controlnet_path rejected: path traversal ('..') or NUL is forbidden");
        }
        if (is_forbidden_lossy_quant_identifier(req.controlnet_path)) {
            return fail("controlnet_path rejected: forbidden lossy quant identifier");
        }
        if (req.controlnet_path.starts_with("synth://")) {
            if (!allow_synth) {
                return fail("controlnet_path rejected: synthetic patch disabled on live server");
            }
        } else {
            const fs::path models_root(req.models_dir.empty() ? r9700::models::h3::default_models_dir() : req.models_dir);
            ec.clear();
            const fs::path base_patches = fs::weakly_canonical(models_root / "model_patches", ec);
            if (ec || base_patches.empty()) {
                return fail("failed to canonicalize server model_patches directory");
            }
            const fs::path raw_p(req.controlnet_path);
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_patches / raw_p);
            ec.clear();
            if (fs::is_symlink(raw_p, ec) || has_symlink_component_from(base_patches, joined)) {
                return fail("controlnet_path rejected: symlinks are forbidden");
            }
            ec.clear();
            const fs::path canon_cn = fs::weakly_canonical(joined, ec);
            if (ec || !is_path_strictly_inside(canon_cn, base_patches)) {
                return fail("controlnet_path rejected: must reside strictly inside <models_dir>/model_patches/");
            }
            ec.clear();
            if (!allow_synth) {
                if (!fs::is_regular_file(canon_cn, ec) || ec) {
                    return fail("controlnet_path rejected: patch is not an existing regular file");
                }
            } else if (fs::exists(canon_cn, ec) && !fs::is_regular_file(canon_cn, ec)) {
                return fail("controlnet_path rejected: patch is not a regular file");
            }
            req.controlnet_path = canon_cn.string();
        }
    }
    if (!req.prompt_cache_dir.empty()) {
        if (has_dotdot_or_nul(req.prompt_cache_dir)) {
            return fail("prompt_cache_dir rejected: path traversal ('..') or NUL is forbidden");
        }
        if (cfg_.out_dir.empty()) {
            return fail("prompt_cache_dir rejected: server out_dir is not configured");
        }
        ec.clear();
        const fs::path base_out = fs::weakly_canonical(fs::path(cfg_.out_dir), ec);
        if (ec || base_out.empty()) return fail("failed to canonicalize server out_dir");
        const fs::path raw_p(req.prompt_cache_dir);
        const fs::path joined = raw_p.is_absolute() ? raw_p : (base_out / raw_p);
        ec.clear();
        if (fs::is_symlink(raw_p, ec) || has_symlink_component_from(base_out, joined)) {
            return fail("prompt_cache_dir rejected: symlinks are forbidden");
        }
        ec.clear();
        const fs::path canon_pc = fs::weakly_canonical(joined, ec);
        if (ec || !is_path_strictly_inside(canon_pc, base_out)) {
            return fail("prompt_cache_dir rejected: must reside strictly inside server output directory");
        }
        req.prompt_cache_dir = canon_pc.string();
    }
    auto check_lora = [&](const std::string& lp, const char* label) -> bool {
        if (lp.empty()) return true;
        if (has_dotdot_or_nul(lp)) {
            return fail(std::string(label) + " rejected: path traversal ('..') or NUL is forbidden");
        }
        ec.clear();
        if (fs::is_symlink(fs::path(lp), ec)) {
            return fail(std::string(label) + " rejected: symlinks are forbidden");
        }
        return true;
    };
    for (const auto& l : req.loras) {
        if (!check_lora(l.path, "lora")) return false;
    }
    for (const auto& l : req.pass2_loras) {
        if (!check_lora(l.path, "pass2_lora")) return false;
    }
    auto check_opt_artifact = [&](std::string& p, const char* label, bool must_be_out_dir) -> bool {
        if (p.empty()) return true;
        if (has_dotdot_or_nul(p)) {
            return fail(std::string(label) + " rejected: path traversal ('..') or NUL is forbidden");
        }
        ec.clear();
        const fs::path raw_p(p);
        if (fs::is_symlink(raw_p, ec)) {
            return fail(std::string(label) + " rejected: symlinks are forbidden");
        }
        if (!cfg_.out_dir.empty()) {
            ec.clear();
            const fs::path base_out = fs::weakly_canonical(fs::path(cfg_.out_dir), ec);
            if (ec || base_out.empty()) return fail("failed to canonicalize server out_dir");
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_out / raw_p);
            if (has_symlink_component_from(base_out, joined)) {
                return fail(std::string(label) + " rejected: symlinks are forbidden");
            }
            ec.clear();
            const fs::path canon_p = fs::weakly_canonical(joined, ec);
            const bool in_out = !ec && is_path_strictly_inside(canon_p, base_out);
            const bool in_in = !must_be_out_dir && !base_in.empty() && !ec && is_path_strictly_inside(canon_p, base_in);
            if (!in_out && !in_in) {
                return fail(std::string(label) + " rejected: path outside configured server directories");
            }
            p = canon_p.string();
        }
        return true;
    };
    if (!check_opt_artifact(req.save_cond_path, "save_cond_path", true) ||
        !check_opt_artifact(req.from_cond_path, "from_cond_path", false) ||
        !check_opt_artifact(req.save_latent_path, "save_latent_path", true) ||
        !check_opt_artifact(req.from_latent_path, "from_latent_path", false) ||
        !check_opt_artifact(req.color_anchor_latent_path, "color_anchor_latent_path", false)) {
        return false;
    }
    if (!req.extend_spec.empty()) {
        models::h3::ExtendSliceSpec parsed_ext{};
        std::string parse_err;
        if (!models::h3::parse_extend_slice_spec(req.extend_spec, parsed_ext, &parse_err)) {
            return fail("extend_spec rejected: " + parse_err);
        }
        const std::string raw_prefix = parsed_ext.path;
        const std::string suffix = req.extend_spec.substr(raw_prefix.size());
        std::string checked_path = raw_prefix;
        if (!check_opt_artifact(checked_path, "extend_spec", false)) {
            return false;
        }
        req.extend_spec = checked_path + suffix;
    }
    return true;
}

bool H3ServerParityApi::prepare_http_plan(
    std::string_view json_body,
    const std::string& default_job_stem,
    FullModeExecutionPlan& out_plan,
    std::string* err) const {
    ParityCliRequest req{};
    if (!parse_server_parity_request_json(json_body, req, err, true)) return false;
    apply_default_paths(req);
    if (!validate_and_confine_http_paths(req, default_job_stem, err)) return false;
    Tier1ParityBridge bridge(cfg_.bridge_config);
    return bridge.build_and_validate_plan(req, out_plan, err);
}

ReleaseManifest H3ServerParityApi::build_release_manifest_summary(
    const std::string& job_id, const FullModeExecutionPlan& plan, const Tier1BridgeResult& bridge_res) {
    ReleaseManifest m;
    m.run_id = job_id;
    m.output_mp4_path = plan.request.out_path;
    m.solver = plan.request.solver;
    m.lora_compat = plan.request.lora_compat;
    m.pixel_format = plan.request.mux_rgb24 ? "rgb24" : "yuv420p";
    m.pass2_controlnet = plan.request.pass2_controlnet ||
                         (plan.full_spec.controlnet.enabled && plan.full_spec.controlnet.pass2_enabled);
    m.long_take_windowed = (plan.validated.temporal.frame_count > 362) || (plan.request.frames > 362);
    uint64_t max_pf = 0;
    double total_ms = 0.0;
    bool all_ok = bridge_res.pipeline_result.completed && !bridge_res.pipeline_result.stage_metrics.empty();
    for (const auto& sm : bridge_res.pipeline_result.stage_metrics) {
        const bool en = plan.is_twopass || (sm.stage_code != "C" && sm.stage_code != "B2");
        StageGateMetrics gm;
        gm.stage_id = sm.stage_code;
        gm.stage_name = sm.stage_name;
        gm.precision_tag = "bf16_fp16_int8_lossless";
        gm.enabled = en;
        gm.executed = sm.executed;
        gm.succeeded = !en || (sm.executed && sm.vmm_released);
        gm.vmm_released = sm.vmm_released;
        gm.used_int4 = false;
        gm.elapsed_ms = sm.elapsed_ms;
        gm.vmm_post_free_mib = sm.post_free_delta_mib;
        if (en && (!gm.succeeded || gm.vmm_post_free_mib > kParityVmmPostFreeGateMiB)) all_ok = false;
        if (gm.vmm_post_free_mib > max_pf) max_pf = gm.vmm_post_free_mib;
        total_ms += sm.elapsed_ms;
        m.stages.push_back(std::move(gm));
    }
    m.gate.stages_complete = all_ok;
    m.gate.zero_int4_verified = true;
    m.gate.total_elapsed_ms = total_ms;
    m.gate.max_vmm_post_free_mib = max_pf;
    m.gate.passed = all_ok;
    return m;
}

ServerHttpResponse H3ServerParityApi::handle_get_capabilities() const {
    return ServerHttpResponse{200, "application/json", serialize_capabilities_json(probe_capabilities())};
}

ServerHttpResponse H3ServerParityApi::handle_post_plan(std::string_view json_body) const {
    ParityCliRequest req{};
    std::string err;
    if (!parse_server_parity_request_json(json_body, req, &err, true)) return make_error_response(400, "invalid_request_json", err);
    apply_default_paths(req);
    if (!validate_and_confine_http_paths(req, "plan_preview", &err)) return make_error_response(400, "invalid_request_path", err);
    Tier1ParityBridge bridge(cfg_.bridge_config);
    FullModeExecutionPlan plan{};
    if (!bridge.build_and_validate_plan(req, plan, &err)) return make_error_response(400, "plan_validation_failed", err);
    return ServerHttpResponse{200, "application/json", serialize_plan_response_json(plan)};
}

ServerHttpResponse H3ServerParityApi::handle_post_render(std::string_view json_body) {
    ParityCliRequest req{};
    std::string err;
    if (!parse_server_parity_request_json(json_body, req, &err, true)) return make_error_response(400, "invalid_request_json", err);
    apply_default_paths(req);
    std::string assigned_id;
    {
        std::lock_guard<std::mutex> lk(mu_);
        assigned_id = "h3_job_" + std::to_string(next_job_seq_++);
    }
    if (!validate_and_confine_http_paths(req, assigned_id, &err)) return make_error_response(400, "invalid_request_path", err);
    Tier1ParityBridge bridge(cfg_.bridge_config);
    FullModeExecutionPlan plan{};
    if (!bridge.build_and_validate_plan(req, plan, &err)) return make_error_response(400, "plan_validation_failed", err);
    Tier1BridgeResult res{};
    if (!bridge.execute_plan(plan, res, &err)) return make_error_response(400, "render_execution_failed", err);
    ServerParityJobRecord rec;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    rec.created_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    rec.job_id = std::move(assigned_id);
    rec.status = "succeeded";
    rec.mode = models::h3::to_string(plan.validated.mode);
    rec.is_twopass = plan.is_twopass;
    rec.dry_run = req.dry_run || cfg_.bridge_config.synthetic.allow_synthetic_weights;
    rec.release_manifest = build_release_manifest_summary(rec.job_id, plan, res);
    rec.total_elapsed_ms = rec.release_manifest.gate.total_elapsed_ms;
    rec.job_json = serialize_job_record_json(rec, res);
    std::string resp_body = rec.job_json;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string jid = rec.job_id;
        jobs_[jid] = std::move(rec);
        job_order_.push_back(jid);
        const size_t cap = std::max<size_t>(1, cfg_.max_retained_jobs);
        while (job_order_.size() > cap) {
            jobs_.erase(job_order_.front());
            job_order_.pop_front();
        }
    }
    return ServerHttpResponse{200, "application/json", std::move(resp_body)};
}

ServerHttpResponse H3ServerParityApi::handle_get_job(std::string_view job_id) const {
    ServerParityJobRecord rec;
    if (!get_job_record(job_id, rec)) return make_error_response(404, "job_not_found", "Unknown job_id: " + std::string(job_id));
    return ServerHttpResponse{200, "application/json", rec.job_json};
}

H3ServerParityApi::WavePoolWatermarkStatus H3ServerParityApi::wave_pool_status() const {
    std::lock_guard<std::mutex> lk(mu_);
    WavePoolWatermarkStatus st{};
    st.static_cache_bytes = static_cache_bytes_;
    uint64_t dyn_bytes = 0;
    for (const auto& kv : cond_ref_counts_) {
        if (kv.second > 0) {
            const auto bit = cond_file_bytes_.find(kv.first);
            if (bit != cond_file_bytes_.end()) dyn_bytes += bit->second;
        }
    }
    for (const auto& kv : wave_shots_) {
        const auto& rec = kv.second;
        if (rec.wave_state == "wave_a_pending" || rec.wave_state == "wave_b1_preview") {
            ++st.pending_shots;
        } else if (rec.wave_state == "approved") {
            ++st.approved_shots;
        } else if (rec.wave_state == "rejected") {
            ++st.rejected_shots;
        }
        if (rec.wave_state != "rejected" && rec.wave_state != "completed") {
            dyn_bytes += rec.b1_bytes;
            if (rec.cond_path.empty()) dyn_bytes += rec.cond_bytes;
        }
    }
    st.dynamic_pool_bytes = dyn_bytes;
    constexpr size_t kMaxPendingShots = 60;
    st.backpressure_active =
        (st.dynamic_pool_bytes >= st.dynamic_high_water_bytes) ||
        (st.static_cache_bytes + st.dynamic_pool_bytes >= st.hard_cap_bytes) ||
        (st.pending_shots >= kMaxPendingShots);
    return st;
}

ServerHttpResponse H3ServerParityApi::handle_get_wave_status() const {
    const WavePoolWatermarkStatus st = wave_pool_status();
    size_t active_cond_files = 0;
    size_t total_shots = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_shots = wave_shots_.size();
        for (const auto& kv : cond_ref_counts_) {
            if (kv.second > 0) ++active_cond_files;
        }
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"schema_version\":\"h3.server.waves.v1\","
       << serialize_wave_pool_status_fields(st, active_cond_files, total_shots) << "}";
    return ServerHttpResponse{200, "application/json", os.str()};
}

ServerHttpResponse H3ServerParityApi::handle_post_wave_submit(std::string_view json_body) {
    std::unordered_map<std::string, WaveJsonField> fields;
    std::string parse_err;
    if (!parse_flat_json_object(json_body, fields, &parse_err)) {
        return make_error_response(400, "invalid_request_json", parse_err);
    }
    auto get_str = [&](const char* k, std::string& dst) -> bool {
        const auto it = fields.find(k);
        if (it == fields.end() || it->second.kind == WaveJsonField::Kind::Null) return true;
        if (it->second.kind != WaveJsonField::Kind::Str) return false;
        dst = it->second.s;
        return true;
    };
    auto get_u64 = [&](const char* k, uint64_t& dst, bool* present = nullptr) -> bool {
        const auto it = fields.find(k);
        if (it == fields.end() || it->second.kind == WaveJsonField::Kind::Null) return true;
        if (it->second.kind != WaveJsonField::Kind::Num || !it->second.is_uint) return false;
        dst = it->second.u;
        if (present) *present = true;
        return true;
    };

    WaveShotRecord rec{};
    std::string explicit_job_id;
    if (!get_str("shot_id", rec.shot_id) || !get_str("job_id", explicit_job_id) ||
        !get_str("wave_state", rec.wave_state) || !get_str("cond_path", rec.cond_path) ||
        !get_str("b1_latent_path", rec.b1_latent_path) || !get_str("preview_mp4_path", rec.preview_mp4_path) ||
        !get_str("final_mp4_path", rec.final_mp4_path)) {
        return make_error_response(400, "invalid_request_json", "wave string field must be string");
    }
    if (rec.shot_id.empty()) rec.shot_id = std::move(explicit_job_id);
    if (fields.find("wave_state") == fields.end()) {
        rec.wave_state = (!rec.b1_latent_path.empty() || !rec.preview_mp4_path.empty())
            ? "wave_b1_preview"
            : "wave_a_pending";
    }
    if (rec.wave_state != "wave_a_pending" && rec.wave_state != "wave_b1_preview" &&
        rec.wave_state != "approved" && rec.wave_state != "rejected" && rec.wave_state != "completed") {
        return make_error_response(400, "invalid_wave_state", "unsupported wave_state: " + rec.wave_state);
    }

    bool has_cond_bytes = false, has_b1_bytes = false, has_static_bytes = false;
    uint64_t req_static_bytes = 0;
    if (!get_u64("cond_bytes", rec.cond_bytes, &has_cond_bytes) ||
        !get_u64("b1_bytes", rec.b1_bytes, &has_b1_bytes) ||
        !get_u64("static_cache_bytes", req_static_bytes, &has_static_bytes)) {
        return make_error_response(400, "invalid_request_json", "wave byte fields must be non-negative integers");
    }

    for (const auto& pair : std::vector<std::pair<std::string*, const char*>>{
             {&rec.cond_path, "cond_path"},
             {&rec.b1_latent_path, "b1_latent_path"},
             {&rec.preview_mp4_path, "preview_mp4_path"},
             {&rec.final_mp4_path, "final_mp4_path"}}) {
        std::string perr;
        if (!confine_wave_path_to_out_dir(cfg_.out_dir, *pair.first, pair.second, perr)) {
            return make_error_response(400, "invalid_request_path", perr);
        }
    }

    if (!has_cond_bytes && !rec.cond_path.empty()) {
        rec.cond_bytes = regular_file_size_or_zero(rec.cond_path);
    }
    if (!has_b1_bytes) {
        rec.b1_bytes = regular_file_size_or_zero(rec.b1_latent_path) + regular_file_size_or_zero(rec.preview_mp4_path);
    }

    WavePoolWatermarkStatus post_st{};
    size_t active_cond_files = 0;
    size_t total_shots = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (rec.shot_id.empty()) {
            rec.shot_id = "h3_wave_" + std::to_string(next_job_seq_++);
        }
        if (wave_shots_.find(rec.shot_id) != wave_shots_.end()) {
            return make_error_response(409, "duplicate_shot_id", "shot_id already registered: " + rec.shot_id);
        }

        // P1-4: static_cache_bytes_ is strictly server-owned; ignore client static_cache_bytes.
        (void)has_static_bytes;
        (void)req_static_bytes;
        const uint64_t eff_static = static_cache_bytes_;
        uint64_t cur_dyn = 0;
        size_t cur_pending = 0;
        size_t cur_approved = 0;
        size_t cur_rejected = 0;
        for (const auto& kv : cond_ref_counts_) {
            if (kv.second > 0) {
                const auto bit = cond_file_bytes_.find(kv.first);
                if (bit != cond_file_bytes_.end()) cur_dyn += bit->second;
            }
        }
        for (const auto& kv : wave_shots_) {
            const auto& ex = kv.second;
            if (ex.wave_state == "wave_a_pending" || ex.wave_state == "wave_b1_preview") ++cur_pending;
            else if (ex.wave_state == "approved") ++cur_approved;
            else if (ex.wave_state == "rejected") ++cur_rejected;
            if (ex.wave_state != "rejected" && ex.wave_state != "completed") {
                cur_dyn += ex.b1_bytes;
                if (ex.cond_path.empty()) cur_dyn += ex.cond_bytes;
            }
        }

        const bool is_pending = (rec.wave_state == "wave_a_pending" || rec.wave_state == "wave_b1_preview");
        const bool is_active = (rec.wave_state != "rejected" && rec.wave_state != "completed");
        uint64_t added_cond = 0;
        if (is_active) {
            if (!rec.cond_path.empty()) {
                const auto rit = cond_ref_counts_.find(rec.cond_path);
                const bool already_ref = (rit != cond_ref_counts_.end() && rit->second > 0);
                if (!already_ref) {
                    added_cond = rec.cond_bytes;
                } else {
                    const auto bit = cond_file_bytes_.find(rec.cond_path);
                    if ((bit == cond_file_bytes_.end() || bit->second == 0) && rec.cond_bytes > 0) {
                        added_cond = rec.cond_bytes;
                    }
                }
            } else {
                added_cond = rec.cond_bytes;
            }
        }
        const uint64_t added_b1 = is_active ? rec.b1_bytes : 0ULL;
        const uint64_t proj_dyn = cur_dyn + added_cond + added_b1;
        const uint64_t proj_total = eff_static + proj_dyn;
        const size_t proj_pending = cur_pending + (is_pending ? 1 : 0);

        WavePoolWatermarkStatus limits{};
        constexpr size_t kMaxPendingShots = 60;
        std::string bp_reason;
        if (proj_pending > kMaxPendingShots) {
            bp_reason = "pending shots limit exceeded (max 60)";
        } else if (proj_total >= limits.hard_cap_bytes) {
            bp_reason = "wave pool hard cap exceeded (<8.0 GiB required)";
        } else if (proj_dyn > limits.dynamic_high_water_bytes) {
            bp_reason = "wave dynamic pool high watermark exceeded (5.2 GiB backpressure)";
        }
        if (!bp_reason.empty()) {
            WavePoolWatermarkStatus cur_st{};
            cur_st.static_cache_bytes = eff_static;
            cur_st.dynamic_pool_bytes = cur_dyn;
            cur_st.pending_shots = cur_pending;
            cur_st.approved_shots = cur_approved;
            cur_st.rejected_shots = cur_rejected;
            cur_st.backpressure_active = true;
            for (const auto& kv : cond_ref_counts_) if (kv.second > 0) ++active_cond_files;
            std::ostringstream os;
            os << "{\"ok\":false,\"status\":429,\"error\":{\"code\":\"wave_pool_backpressure\",\"message\":\""
               << esc(bp_reason) << "\"},\"pool\":{" 
               << serialize_wave_pool_status_fields(cur_st, active_cond_files, wave_shots_.size()) << "}}";
            return ServerHttpResponse{429, "application/json", os.str()};
        }

        // Server-owned static_cache_bytes_ is never overwritten by client submit JSON.
        if (!rec.cond_path.empty() && is_active) {
            int32_t& rc = cond_ref_counts_[rec.cond_path];
            ++rc;
            if (rec.cond_bytes > 0 && cond_file_bytes_[rec.cond_path] == 0) {
                cond_file_bytes_[rec.cond_path] = rec.cond_bytes;
            }
            rec.cond_ref_count = rc;
        }
        const std::string sid = rec.shot_id;
        wave_shots_[sid] = rec;

        post_st.static_cache_bytes = static_cache_bytes_;
        post_st.dynamic_pool_bytes = proj_dyn;
        post_st.pending_shots = proj_pending;
        post_st.approved_shots = cur_approved + (rec.wave_state == "approved" ? 1 : 0);
        post_st.rejected_shots = cur_rejected + (rec.wave_state == "rejected" ? 1 : 0);
        post_st.backpressure_active =
            (post_st.dynamic_pool_bytes >= post_st.dynamic_high_water_bytes) ||
            (post_st.static_cache_bytes + post_st.dynamic_pool_bytes >= post_st.hard_cap_bytes) ||
            (post_st.pending_shots >= kMaxPendingShots);
        total_shots = wave_shots_.size();
        for (const auto& kv : cond_ref_counts_) if (kv.second > 0) ++active_cond_files;
    }

    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(rec.shot_id)
       << "\",\"shot_id\":\"" << esc(rec.shot_id)
       << "\",\"wave_state\":\"" << esc(rec.wave_state)
       << "\",\"cond_path\":\"" << esc(rec.cond_path)
       << "\",\"b1_latent_path\":\"" << esc(rec.b1_latent_path)
       << "\",\"preview_mp4_path\":\"" << esc(rec.preview_mp4_path)
       << "\",\"cond_bytes\":" << rec.cond_bytes
       << ",\"b1_bytes\":" << rec.b1_bytes
       << ",\"cond_ref_count\":" << rec.cond_ref_count
       << ",\"pool\":{" << serialize_wave_pool_status_fields(post_st, active_cond_files, total_shots) << "}}";
    return ServerHttpResponse{200, "application/json", os.str()};
}

ServerHttpResponse H3ServerParityApi::handle_post_job_approve(
    std::string_view job_id, std::string_view json_body) {
    std::string final_mp4;
    if (!json_body.empty()) {
        std::unordered_map<std::string, WaveJsonField> fields;
        std::string parse_err;
        if (!parse_flat_json_object(json_body, fields, &parse_err)) {
            return make_error_response(400, "invalid_request_json", parse_err);
        }
        const auto it = fields.find("final_mp4_path");
        if (it != fields.end() && it->second.kind != WaveJsonField::Kind::Null) {
            if (it->second.kind != WaveJsonField::Kind::Str) {
                return make_error_response(400, "invalid_request_json", "final_mp4_path must be string");
            }
            std::string cand_final = it->second.s;
            std::string perr;
            if (!confine_wave_path_to_out_dir(cfg_.out_dir, cand_final, "final_mp4_path", perr)) {
                return make_error_response(400, "invalid_request_path", perr);
            }
            final_mp4 = std::move(cand_final);
        }
    }

    WaveShotRecord snap{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = wave_shots_.find(std::string(job_id));
        if (it == wave_shots_.end()) {
            return make_error_response(404, "shot_not_found", "Unknown wave job_id: " + std::string(job_id));
        }
        if (it->second.wave_state == "rejected") {
            return make_error_response(409, "shot_already_rejected", "Cannot approve rejected shot: " + std::string(job_id));
        }
        if (it->second.wave_state == "completed") {
            return make_error_response(409, "shot_already_completed", "Cannot approve completed shot: " + std::string(job_id));
        }
        it->second.wave_state = "approved";
        if (!final_mp4.empty()) it->second.final_mp4_path = final_mp4;
        if (!it->second.cond_path.empty()) {
            const auto rit = cond_ref_counts_.find(it->second.cond_path);
            it->second.cond_ref_count = (rit != cond_ref_counts_.end()) ? rit->second : 0;
        }
        snap = it->second;
    }
    const WavePoolWatermarkStatus st = wave_pool_status();
    size_t active_cond_files = 0, total_shots = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_shots = wave_shots_.size();
        for (const auto& kv : cond_ref_counts_) if (kv.second > 0) ++active_cond_files;
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(snap.shot_id)
       << "\",\"shot_id\":\"" << esc(snap.shot_id)
       << "\",\"wave_state\":\"approved\",\"ready_for_wave_c_b2_d\":true"
       << ",\"cond_path\":\"" << esc(snap.cond_path)
       << "\",\"b1_latent_path\":\"" << esc(snap.b1_latent_path)
       << "\",\"final_mp4_path\":\"" << esc(snap.final_mp4_path)
       << "\",\"cond_ref_count\":" << snap.cond_ref_count
       << ",\"pool\":{" << serialize_wave_pool_status_fields(st, active_cond_files, total_shots) << "}}";
    return ServerHttpResponse{200, "application/json", os.str()};
}

ServerHttpResponse H3ServerParityApi::handle_post_job_reject(
    std::string_view job_id, std::string_view json_body) {
    if (!json_body.empty()) {
        std::unordered_map<std::string, WaveJsonField> fields;
        std::string parse_err;
        if (!parse_flat_json_object(json_body, fields, &parse_err)) {
            return make_error_response(400, "invalid_request_json", parse_err);
        }
    }

    WaveShotRecord snap{};
    bool unlinked_b1 = false;
    bool unlinked_preview = false;
    bool unlinked_cond = false;
    int32_t remaining_cond_refs = 0;
    uint64_t freed_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = wave_shots_.find(std::string(job_id));
        if (it == wave_shots_.end()) {
            return make_error_response(404, "shot_not_found", "Unknown wave job_id: " + std::string(job_id));
        }
        auto& rec = it->second;
        if (rec.wave_state == "completed") {
            return make_error_response(409, "shot_already_completed", "Cannot reject completed shot: " + std::string(job_id));
        }
        if (rec.wave_state != "rejected") {
            rec.wave_state = "rejected";
            unlinked_b1 = try_unlink_regular_file(rec.b1_latent_path, cfg_.out_dir);
            unlinked_preview = try_unlink_regular_file(rec.preview_mp4_path, cfg_.out_dir);
            freed_bytes += rec.b1_bytes;
            rec.b1_bytes = 0;
            if (!rec.cond_path.empty()) {
                auto rit = cond_ref_counts_.find(rec.cond_path);
                if (rit != cond_ref_counts_.end()) {
                    if (rit->second > 0) --rit->second;
                    remaining_cond_refs = rit->second;
                    if (rit->second <= 0) {
                        unlinked_cond = try_unlink_regular_file(rec.cond_path, cfg_.out_dir);
                        auto bit = cond_file_bytes_.find(rec.cond_path);
                        if (bit != cond_file_bytes_.end()) {
                            freed_bytes += bit->second;
                            cond_file_bytes_.erase(bit);
                        }
                        cond_ref_counts_.erase(rit);
                        remaining_cond_refs = 0;
                    }
                }
                for (auto& kv : wave_shots_) {
                    if (kv.second.cond_path == rec.cond_path) {
                        kv.second.cond_ref_count = remaining_cond_refs;
                    }
                }
            } else if (rec.cond_bytes > 0) {
                freed_bytes += rec.cond_bytes;
            }
            rec.cond_bytes = 0;
        } else if (!rec.cond_path.empty()) {
            const auto rit = cond_ref_counts_.find(rec.cond_path);
            remaining_cond_refs = (rit != cond_ref_counts_.end()) ? rit->second : 0;
        }
        snap = rec;
    }
    const WavePoolWatermarkStatus st = wave_pool_status();
    size_t active_cond_files = 0, total_shots = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_shots = wave_shots_.size();
        for (const auto& kv : cond_ref_counts_) if (kv.second > 0) ++active_cond_files;
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(snap.shot_id)
       << "\",\"shot_id\":\"" << esc(snap.shot_id)
       << "\",\"wave_state\":\"rejected\",\"unlinked_b1\":" << bstr(unlinked_b1)
       << ",\"unlinked_preview\":" << bstr(unlinked_preview)
       << ",\"unlinked_cond\":" << bstr(unlinked_cond)
       << ",\"remaining_cond_ref_count\":" << remaining_cond_refs
       << ",\"freed_bytes\":" << freed_bytes
       << ",\"pool\":{" << serialize_wave_pool_status_fields(st, active_cond_files, total_shots) << "}}";
    return ServerHttpResponse{200, "application/json", os.str()};
}

ServerHttpResponse H3ServerParityApi::handle_post_job_complete(
    std::string_view job_id, std::string_view json_body) {
    std::string final_mp4;
    if (!json_body.empty()) {
        std::unordered_map<std::string, WaveJsonField> fields;
        std::string parse_err;
        if (!parse_flat_json_object(json_body, fields, &parse_err)) {
            return make_error_response(400, "invalid_request_json", parse_err);
        }
        const auto it = fields.find("final_mp4_path");
        if (it != fields.end() && it->second.kind != WaveJsonField::Kind::Null) {
            if (it->second.kind != WaveJsonField::Kind::Str) {
                return make_error_response(400, "invalid_request_json", "final_mp4_path must be string");
            }
            std::string cand_final = it->second.s;
            std::string perr;
            if (!confine_wave_path_to_out_dir(cfg_.out_dir, cand_final, "final_mp4_path", perr)) {
                return make_error_response(400, "invalid_request_path", perr);
            }
            final_mp4 = std::move(cand_final);
        }
    }

    WaveShotRecord snap{};
    int32_t remaining_cond_refs = 0;
    uint64_t freed_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = wave_shots_.find(std::string(job_id));
        if (it == wave_shots_.end()) {
            return make_error_response(404, "shot_not_found", "Unknown wave job_id: " + std::string(job_id));
        }
        auto& rec = it->second;
        if (rec.wave_state != "approved" && rec.wave_state != "completed") {
            return make_error_response(
                409,
                "invalid_wave_state_transition",
                "Cannot complete shot in state '" + rec.wave_state + "' (must be 'approved'): " + std::string(job_id));
        }
        if (!final_mp4.empty()) rec.final_mp4_path = final_mp4;
        if (rec.wave_state == "approved") {
            rec.wave_state = "completed";
            freed_bytes += rec.b1_bytes;
            rec.b1_bytes = 0;
            if (!rec.cond_path.empty()) {
                auto rit = cond_ref_counts_.find(rec.cond_path);
                if (rit != cond_ref_counts_.end()) {
                    if (rit->second > 0) --rit->second;
                    remaining_cond_refs = rit->second;
                    if (rit->second <= 0) {
                        auto bit = cond_file_bytes_.find(rec.cond_path);
                        if (bit != cond_file_bytes_.end()) {
                            freed_bytes += bit->second;
                            cond_file_bytes_.erase(bit);
                        }
                        cond_ref_counts_.erase(rit);
                        remaining_cond_refs = 0;
                    }
                }
                for (auto& kv : wave_shots_) {
                    if (kv.second.cond_path == rec.cond_path) {
                        kv.second.cond_ref_count = remaining_cond_refs;
                    }
                }
            } else if (rec.cond_bytes > 0) {
                freed_bytes += rec.cond_bytes;
            }
            rec.cond_bytes = 0;
        } else if (!rec.cond_path.empty()) {
            const auto rit = cond_ref_counts_.find(rec.cond_path);
            remaining_cond_refs = (rit != cond_ref_counts_.end()) ? rit->second : 0;
        }
        snap = rec;
    }
    const WavePoolWatermarkStatus st = wave_pool_status();
    size_t active_cond_files = 0, total_shots = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_shots = wave_shots_.size();
        for (const auto& kv : cond_ref_counts_) if (kv.second > 0) ++active_cond_files;
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(snap.shot_id)
       << "\",\"shot_id\":\"" << esc(snap.shot_id)
       << "\",\"wave_state\":\"completed\""
       << ",\"final_mp4_path\":\"" << esc(snap.final_mp4_path)
       << "\",\"remaining_cond_ref_count\":" << remaining_cond_refs
       << ",\"freed_bytes\":" << freed_bytes
       << ",\"pool\":{" << serialize_wave_pool_status_fields(st, active_cond_files, total_shots) << "}}";
    return ServerHttpResponse{200, "application/json", os.str()};
}

ServerHttpResponse H3ServerParityApi::handle_request(const ServerHttpRequest& req) {
    return handle(req.method, req.path, req.body);
}

ServerHttpResponse H3ServerParityApi::handle(std::string_view method, std::string_view path, std::string_view body) {
    const std::string clean = strip_query_and_slash(path);
    if (method == "GET" && (clean == "/v1/h3/capabilities" || clean == "/v1/capabilities")) return handle_get_capabilities();
    if (method == "POST" && (clean == "/v1/h3/plan" || clean == "/v1/plan")) return handle_post_plan(body);
    if (method == "POST" && clean == "/v1/h3/render") return handle_post_render(body);
    if (method == "POST" && (clean == "/v1/waves/submit" || clean == "/v1/h3/waves/submit")) return handle_post_wave_submit(body);
    if (method == "GET" && (clean == "/v1/waves/status" || clean == "/v1/h3/waves/status")) return handle_get_wave_status();
    for (std::string_view pfx : {"/v1/jobs/", "/v1/h3/jobs/"}) {
        if (clean.starts_with(pfx) && clean.size() > pfx.size()) {
            const std::string_view tail = std::string_view(clean).substr(pfx.size());
            constexpr std::string_view kApproveSfx = "/approve";
            constexpr std::string_view kRejectSfx = "/reject";
            constexpr std::string_view kCompleteSfx = "/complete";
            if (method == "POST" && tail.ends_with(kApproveSfx) && tail.size() > kApproveSfx.size()) {
                return handle_post_job_approve(tail.substr(0, tail.size() - kApproveSfx.size()), body);
            }
            if (method == "POST" && tail.ends_with(kRejectSfx) && tail.size() > kRejectSfx.size()) {
                return handle_post_job_reject(tail.substr(0, tail.size() - kRejectSfx.size()), body);
            }
            if (method == "POST" && tail.ends_with(kCompleteSfx) && tail.size() > kCompleteSfx.size()) {
                return handle_post_job_complete(tail.substr(0, tail.size() - kCompleteSfx.size()), body);
            }
            if (method == "GET" && pfx == "/v1/h3/jobs/") {
                return handle_get_job(tail);
            }
        }
    }
    return make_error_response(404, "not_found", "Unknown route: " + std::string(method) + " " + clean);
}

bool H3ServerParityApi::get_job_record(std::string_view job_id, ServerParityJobRecord& out_record) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = jobs_.find(std::string(job_id));
    if (it == jobs_.end()) return false;
    out_record = it->second;
    return true;
}

size_t H3ServerParityApi::job_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return jobs_.size();
}

}  // namespace r9700::app

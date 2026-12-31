#include "models/h3/h3_full_modes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

std::string lower_trim(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    std::string s;
    s.reserve(e - b);
    for (size_t i = b; i < e; ++i) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i]))));
    return s;
}

int32_t pad_mult(int32_t v, int32_t p) {
    int32_t r = v % p;
    return r == 0 ? v : (v + (p - r));
}

H3TemporalShape calc_temporal(int32_t length, const H3TemporalConfig& cfg) {
    int32_t n = std::max(cfg.min_frames, length);
    int32_t rem = (n - cfg.min_frames) % cfg.frame_stride;
    if (rem != 0) n += (cfg.frame_stride - rem);
    int32_t vt = cfg.base_latent_tokens + ((n - cfg.min_frames) / cfg.frame_stride) * cfg.latent_tokens_per_stride;
    int32_t at = static_cast<int32_t>(std::llrint(static_cast<double>(n) * cfg.audio_latent_fps / cfg.video_fps));
    return {n, vt, std::max<int32_t>(1, at)};
}

double shift_sig(double s, double fs, double ts) {
    if (s <= 0.0) return 0.0;
    if (s >= 1.0) return 1.0;
    double d = fs + (ts - fs) * s;
    return d > 0.0 ? std::clamp((ts * s) / d, 0.0, 1.0) : s;
}

std::vector<float> plan_sigmas(int32_t steps, float denoise, float shift_v) {
    if (steps <= 0 || denoise <= 0.0f) return {0.0f};
    std::vector<float> sv = build_simple_sigmas(steps, denoise, shift_v);
    return sv.empty() ? std::vector<float>{0.0f} : sv;
}

H3TimestepSchedule calc_sched(const std::vector<float>& sv, float shv, float sha, bool lock_a, bool has_vc, bool has_ac) {
    H3TimestepSchedule sc{sv, std::vector<float>(sv.size(), 0.0f), {}, {}};
    for (size_t i = 0; i < sv.size(); ++i) sc.sigmas_a[i] = static_cast<float>(shift_sig(sv[i], shv, sha));
    int32_t n = std::max<int32_t>(0, static_cast<int32_t>(sv.size()) - 1);
    sc.step_maps.resize(n);
    for (int32_t i = 0; i < n; ++i) {
        auto& m = sc.step_maps[i];
        m = {i, sv[i], sv[i + 1], sc.sigmas_a[i], sc.sigmas_a[i + 1], 0.0f, 0.0f, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP, -1, -1, -1, -1};
        m.t_v = 1.0f - std::max(m.sigma_v, MIN_SIGMA_CLAMP);
        m.t_a = lock_a ? AUDIO_COND_TIMESTEP : (1.0f - std::max(m.sigma_a, MIN_SIGMA_CLAMP));
        m.t_vcond = std::max(m.t_v, VISUAL_COND_TIMESTEP);
        m.t_acond = std::max(m.t_a, AUDIO_COND_TIMESTEP);
        sc.unique_t.insert(sc.unique_t.end(), {m.t_v, m.t_a});
        if (has_vc) sc.unique_t.push_back(m.t_vcond);
        if (has_ac) sc.unique_t.push_back(m.t_acond);
    }
    std::sort(sc.unique_t.begin(), sc.unique_t.end());
    sc.unique_t.erase(std::unique(sc.unique_t.begin(), sc.unique_t.end()), sc.unique_t.end());
    auto idx_of = [&](float v) { return static_cast<int32_t>(std::lower_bound(sc.unique_t.begin(), sc.unique_t.end(), v) - sc.unique_t.begin()); };
    for (auto& m : sc.step_maps) {
        m.idx_v = idx_of(m.t_v); m.idx_a = idx_of(m.t_a);
        if (has_vc) m.idx_vcond = idx_of(m.t_vcond);
        if (has_ac) m.idx_acond = idx_of(m.t_acond);
    }
    return sc;
}

std::vector<double> make_axis(int32_t dim_pad, int32_t p, double sq, double scale) {
    int32_t n = dim_pad / p;
    double r = dim_pad / sq, step = r / n, off = (1.0 - r) * 0.5;
    std::vector<double> ax(n);
    for (int32_t i = 0; i < n; ++i) ax[i] = (i * step + off) * scale;
    return ax;
}

void append_vseg(H3MultimodalPackedLayout& out, H3ComfySegmentKind ck, int32_t sub, int32_t vt, int32_t vh, int32_t vw, double bt, uint8_t upd, const H3LayoutConfig& cfg) {
    int32_t p = std::max<int32_t>(1, cfg.spatial_patch), hp = pad_mult(vh, p), wp = pad_mult(vw, p);
    double sq = std::sqrt(static_cast<double>(hp) * wp);
    auto ha = make_axis(hp, p, sq, cfg.coord_scale), wa = make_axis(wp, p, sq, cfg.coord_scale);
    auto st = latent_pixel_frame_starts(vt, cfg);
    int32_t s0 = out.packed.seq_len;
    for (int32_t t = 0; t < vt; ++t) {
        double tc = bt + (vt == 1 && ck == H3ComfySegmentKind::RefImg ? 0.0 : cfg.frame_rescale * st[t]);
        for (double yc : ha) for (double xc : wa) {
            out.packed.position_ids.insert(out.packed.position_ids.end(), {tc, yc, xc});
            out.img_pos.push_back(out.packed.seq_len++); out.img_update.push_back(upd);
        }
    }
    out.comfy_segment_kinds.push_back(ck);
    out.packed.segments.push_back({s0, out.packed.seq_len, static_cast<int32_t>(to_engine_segment_kind(ck)), sub});
    out.cube_seg_geoms.push_back(H3CubeSegGeom{s0, out.packed.seq_len, vt, hp / p, wp / p, ck == H3ComfySegmentKind::Video});
}

void append_aseg(H3MultimodalPackedLayout& out, H3ComfySegmentKind ck, int32_t sub, int32_t at, double bt, uint8_t upd, double wl, double wh, const H3LayoutConfig& cfg) {
    int32_t s0 = out.packed.seq_len, trs = std::max<int32_t>(1, cfg.audio_tracks_per_step);
    for (int32_t tr = 0; tr < trs; ++tr) {
        double wv = trs == 1 ? wl : (trs == 2 ? (tr == 0 ? wl : wh) : wl + (wh - wl) * (static_cast<double>(tr) / (trs - 1)));
        for (int32_t t = 0; t < at; ++t) {
            out.packed.position_ids.insert(out.packed.position_ids.end(), {bt + t, 0.0, wv});
            out.audio_pos.push_back(out.packed.seq_len++); out.audio_update.push_back(upd);
        }
    }
    out.comfy_segment_kinds.push_back(ck);
    out.packed.segments.push_back({s0, out.packed.seq_len, static_cast<int32_t>(to_engine_segment_kind(ck)), sub});
}

} // namespace

const char* to_string(H3GenerationMode m) {
    static constexpr const char* kNames[] = {"t2va", "fl2va", "ref2va", "h3_image"};
    int32_t i = static_cast<int32_t>(m);
    return (i >= 0 && i < 4) ? kNames[i] : "t2va";
}
bool parse_h3_generation_mode(std::string_view text, H3GenerationMode& out, std::string* err) {
    std::string s = lower_trim(text);
    if (s == "t2va" || s == "t2v") { out = H3GenerationMode::T2VA; return true; }
    if (s == "fl2va" || s == "fl2v" || s == "i2va" || s == "i2v") { out = H3GenerationMode::FL2VA; return true; }
    if (s == "ref2va" || s == "ref2v" || s == "r2va" || s == "rv2v" || s == "rv2va" ||
        s == "voiceover_lipsync" || s == "audio_lipsync" || s == "audio-lipsync") {
        out = H3GenerationMode::Ref2VA;
        return true;
    }
    if (s == "h3_image" || s == "h3-image" || s == "image" || s == "t2i" || s == "i2i") { out = H3GenerationMode::H3Image; return true; }
    set_err(err, "unknown mode: " + std::string(text)); return false;
}
const char* to_string(H3RefImageSizeMode m) { return m == H3RefImageSizeMode::Max ? "max" : "match"; }
bool parse_h3_ref_image_size_mode(std::string_view text, H3RefImageSizeMode& out, std::string* err) {
    std::string s = lower_trim(text);
    if (s == "match" || s == "max") { out = (s == "max") ? H3RefImageSizeMode::Max : H3RefImageSizeMode::Match; return true; }
    set_err(err, "unknown ref_image_size: " + std::string(text)); return false;
}
const char* to_comfy_kind_name(H3ComfySegmentKind k) {
    static constexpr const char* kN[] = {"text", "cond", "cond_audio", "ref_img", "ref_audio", "audio", "video"};
    uint8_t i = static_cast<uint8_t>(k);
    return i < 7 ? kN[i] : "text";
}
H3SegmentKind to_engine_segment_kind(H3ComfySegmentKind k) {
    static constexpr H3SegmentKind kM[] = {H3SegmentKind::Text, H3SegmentKind::CondVideo, H3SegmentKind::RefAudio, H3SegmentKind::CondVideo, H3SegmentKind::RefAudio, H3SegmentKind::Audio, H3SegmentKind::Video};
    uint8_t i = static_cast<uint8_t>(k);
    return i < 7 ? kM[i] : H3SegmentKind::Text;
}

bool parse_h3_lora_spec(std::string_view raw, H3LoraSpec& out, std::string* err) {
    std::string s(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.rfind("--lora", 0) == 0) { s.erase(0, 6); while (!s.empty() && (std::isspace(static_cast<unsigned char>(s.front())) || s.front() == '=')) s.erase(s.begin()); }
    float st = 1.0f;
    size_t c = s.rfind(':');
    if (c != std::string::npos && c > 0 && c + 1 < s.size()) {
        char* ep = nullptr; float v = std::strtof(s.c_str() + c + 1, &ep);
        if (ep != s.c_str() + c + 1 && *ep == '\0' && std::isfinite(v)) { st = v; s.resize(c); }
    }
    std::string tok;
    if (s.empty() || contains_forbidden_quant_token(s, &tok)) { set_err(err, "invalid/forbidden LoRA: " + s); return false; }
    std::string lw = lower_trim(s);
    out = {s, st, lw.find("turbo") != std::string::npos || lw.find("4step") != std::string::npos};
    return true;
}
bool parse_h3_lora_specs(std::span<const std::string> raw, std::vector<H3LoraSpec>& out, std::string* err) {
    out.clear();
    for (const auto& r : raw) { H3LoraSpec sp; if (!parse_h3_lora_spec(r, sp, err)) return false; out.push_back(std::move(sp)); }
    return true;
}
bool build_h3_cfg_plan(float cfg, const std::string& neg, H3CfgPlan& out, std::string* err) {
    if (!std::isfinite(cfg) || cfg < 1.0f) { set_err(err, "cfg_scale < 1.0"); return false; }
    bool en = cfg > 1.00001f;
    out = {cfg, en, en ? 2 : 1, en, neg}; return true;
}
void combine_h3_cfg_velocity_av(const float* vc, const float* vu, float* vo, size_t vn, const float* ac, const float* au, float* ao, size_t an, float cfg, bool lock_a) {
    if (vo && vc) for (size_t i = 0; i < vn; ++i) vo[i] = (vu && cfg > 1.00001f) ? (vu[i] + cfg * (vc[i] - vu[i])) : vc[i];
    if (ao) { if (lock_a || !ac) std::fill_n(ao, an, 0.0f); else for (size_t i = 0; i < an; ++i) ao[i] = (au && cfg > 1.00001f) ? (au[i] + cfg * (ac[i] - au[i])) : ac[i]; }
}
int32_t align_h3_canvas_dim(int32_t d, int32_t m) { int32_t k = std::max<int32_t>(1, m); return std::max(k, ((std::max<int32_t>(1, d) + k / 2) / k) * k); }
std::pair<int32_t, int32_t> adapt_h3_canvas(int32_t w, int32_t h, int32_t m) {
    double s = (w > 0 && h > 0 && 1.0 * w * h > H3_MAX_ADAPT_PIXELS) ? std::sqrt(double(H3_MAX_ADAPT_PIXELS) / (1.0 * w * h)) : 1.0;
    return {align_h3_canvas_dim(static_cast<int32_t>(std::llround(w * s)), m), align_h3_canvas_dim(static_cast<int32_t>(std::llround(h * s)), m)};
}

H3GuideSpec H3GuideSpec::first_frame(const float* l, size_t n) { return {0, true, 1, H3ResizeCropMode::Disabled, l, n, false, 0, nullptr, 0}; }
H3GuideSpec H3GuideSpec::last_frame(const float* l, size_t n) { return {-1, true, 1, H3ResizeCropMode::Center, l, n, false, 0, nullptr, 0}; }
H3GuideSpec H3GuideSpec::add_guide(int32_t idx, int32_t rf, int32_t ra, const float* vl, size_t vn, const float* al, size_t an) {
    return {idx, rf > 0, rf, H3ResizeCropMode::Center, vl, vn, ra > 0, ra, al, an};
}
int32_t frame_count_from_video_latent_t(int32_t vt, const H3LayoutConfig& cfg) {
    int32_t s = 0, m = static_cast<int32_t>(cfg.frame_per_token.size());
    for (int32_t t = 0; t < vt && m > 0; ++t) s += cfg.frame_per_token[t % m];
    return s;
}
std::vector<int32_t> latent_pixel_frame_starts(int32_t vt, const H3LayoutConfig& cfg) {
    std::vector<int32_t> st(std::max<int32_t>(0, vt), 0);
    int32_t acc = 0, m = static_cast<int32_t>(cfg.frame_per_token.size());
    for (int32_t t = 0; t < vt && m > 0; ++t) { st[t] = acc; acc += cfg.frame_per_token[t % m]; }
    return st;
}

bool resolve_h3_keyframes_and_guides(int32_t tvt, int32_t tlh, int32_t tlw, int32_t tat, std::span<const H3GuideSpec> gs,
                                     std::vector<H3ResolvedKeyframe>& out, const H3LayoutConfig& cfg, std::string* err) {
    out.clear(); int32_t tf = frame_count_from_video_latent_t(tvt, cfg);
    for (const auto& g : gs) {
        int32_t ridx = g.frame_idx < 0 ? (tf + g.frame_idx) : g.frame_idx;
        if ((!g.has_image && !g.has_audio) || ridx < 0 || ridx >= tf) { set_err(err, "invalid guide spec/frame_idx"); return false; }
        H3ResolvedKeyframe kf{g.frame_idx, ridx, cfg.frame_rescale * ridx, g.crop_mode, false, 0, 0, 0, 0, {}, false, 0, 0, {}};
        if (g.has_image) {
            int32_t rem = std::min(g.raw_image_frames, tf - ridx);
            if (rem <= 0) { set_err(err, "guide image frames <= 0"); return false; }
            kf.has_video = true; int32_t k = rem < 5 ? 0 : (rem - 5) / 17;
            kf.guide_pixel_frames = rem < 5 ? 1 : (17 * k + 5); kf.video_latent_t = rem < 5 ? 1 : (2 + 5 * k);
            kf.video_latent_h = tlh; kf.video_latent_w = tlw;
            size_t pl = size_t(tlh) * tlw, need = 24ULL * kf.video_latent_t * pl;
            if (g.video_latent_data) {
                if (g.video_latent_numel < need) { set_err(err, "guide video numel short"); return false; }
                kf.video_latent.resize(need); size_t ivt = g.video_latent_numel / (24ULL * pl);
                for (size_t c = 0; c < 24; ++c) std::memcpy(&kf.video_latent[c * kf.video_latent_t * pl], &g.video_latent_data[c * ivt * pl], kf.video_latent_t * pl * sizeof(float));
            }
        }
        if (g.has_audio) {
            kf.has_audio = true;
            kf.max_audio_latent_t = std::max<int32_t>(0, static_cast<int32_t>(std::floor(tat - kf.timeline_offset_t + 1e-9)));
            kf.cropped_audio_latent_t = std::clamp(g.raw_audio_latent_t, 0, kf.max_audio_latent_t);
            if (kf.cropped_audio_latent_t > 0 && g.audio_latent_data) {
                size_t na = 64ULL * kf.cropped_audio_latent_t, iat = g.audio_latent_numel / 64ULL;
                if (g.audio_latent_numel < na) { set_err(err, "guide audio numel short"); return false; }
                kf.audio_latent.resize(na);
                for (size_t c = 0; c < 64; ++c) std::memcpy(&kf.audio_latent[c * kf.cropped_audio_latent_t], &g.audio_latent_data[c * iat], kf.cropped_audio_latent_t * sizeof(float));
            }
        }
        out.push_back(std::move(kf));
    }
    return true;
}

bool compute_h3_mask_row_values(const float* m, int32_t lt, int32_t mh, int32_t mw, int32_t lhp, int32_t lwp, std::vector<float>& out) {
    int32_t hp = std::max<int32_t>(1, lhp / 2), wp = std::max<int32_t>(1, lwp / 2); bool act = false;
    out.assign(size_t(lt) * hp * wp, 1.0f);
    for (int32_t t = 0; t < lt; ++t) for (int32_t y = 0; y < hp; ++y) for (int32_t x = 0; x < wp; ++x) {
        float mx = 0.0f;
        for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) mx = std::max(mx, m[(t * mh + std::min(2 * y + dy, mh - 1)) * mw + std::min(2 * x + dx, mw - 1)]);
        float q = std::clamp(std::ceil(mx * 256.0f) / 256.0f, 0.0f, 1.0f);
        out[(t * hp + y) * wp + x] = q; act = act || (q < 1.0f - 1e-3f);
    }
    if (!act) out.clear();
    return act;
}

bool build_h3_keyframe_reinject_state(int32_t vt, int32_t lh, int32_t lw, int32_t at, std::span<const H3ResolvedKeyframe> kfs,
                                      H3KeyframeReinjectState& st, const H3LayoutConfig& cfg, std::string* err) {
    if (vt <= 0 || lh <= 0 || lw <= 0 || at < 0) { set_err(err, "invalid reinject shape"); return false; }
    st = H3KeyframeReinjectState{{1, 24, vt, lh, lw}, {1, 32, 2, at}, {}, {}, {}, {}, {}, {}, {}, {}, false, false};
    size_t vp = size_t(lh) * lw;
    st.video_clean_latent.assign(24ULL * vt * vp, 0.0f); st.video_denoise_mask.assign(size_t(vt) * vp, 1.0f);
    st.audio_clean_latent.assign(64ULL * at, 0.0f); st.audio_denoise_mask.assign(2ULL * at, 1.0f);
    auto starts = latent_pixel_frame_starts(vt, cfg);
    for (const auto& kf : kfs) {
        if (kf.has_video && kf.video_latent_t > 0) {
            int32_t t0 = 0; for (int32_t t = 0; t < vt; ++t) if (starts[t] <= kf.resolved_frame_index) t0 = t;
            for (int32_t dt = 0; dt < std::min(kf.video_latent_t, vt - t0); ++dt) {
                std::fill_n(&st.video_denoise_mask[(t0 + dt) * vp], vp, 0.0f);
                if (!kf.video_latent.empty()) for (size_t c = 0; c < 24; ++c) std::memcpy(&st.video_clean_latent[(c * vt + t0 + dt) * vp], &kf.video_latent[(c * kf.video_latent_t + dt) * vp], vp * sizeof(float));
            }
        }
        if (kf.has_audio && kf.cropped_audio_latent_t > 0 && at > 0) {
            int32_t a0 = std::clamp(static_cast<int32_t>(std::llround(kf.timeline_offset_t)), 0, at - 1), na = std::min(kf.cropped_audio_latent_t, at - a0);
            for (int ch = 0; ch < 2; ++ch) std::fill_n(&st.audio_denoise_mask[ch * at + a0], na, 0.0f);
            if (!kf.audio_latent.empty()) for (size_t c = 0; c < 64; ++c) std::memcpy(&st.audio_clean_latent[c * at + a0], &kf.audio_latent[c * kf.cropped_audio_latent_t], na * sizeof(float));
        }
    }
    st.has_masked_video = compute_h3_mask_row_values(st.video_denoise_mask.data(), vt, lh, lw, pad_mult(lh, 2), pad_mult(lw, 2), st.video_patch_row_mask);
    st.video_token_grid_mask = st.video_denoise_mask; st.audio_token_grid_mask = st.audio_denoise_mask;
    if (at > 0) {
        std::vector<float> arm(2ULL * at, 1.0f);
        for (int32_t i = 0; i < at; ++i) {
            float q = std::ceil(std::max(st.audio_denoise_mask[i], st.audio_denoise_mask[at + i]) * 256.0f) / 256.0f;
            arm[2 * i] = arm[2 * i + 1] = st.audio_token_grid_mask[i] = st.audio_token_grid_mask[at + i] = q;
            if (q < 1.0f - 1e-3f) st.has_masked_audio = true;
        }
        if (st.has_masked_audio) st.audio_row_mask = std::move(arm);
    }
    return true;
}

bool reinject_h3_keyframe_latents_step(const H3KeyframeReinjectState& st, float sv, float shv, float sha, const float* vn, float* vx,
                                       const float* an, float* ax, bool carry, float asc, float vct, float act, std::string* err) {
    if (st.has_masked_video) {
        if (!vn || !vx) { set_err(err, "null video reinject ptr"); return false; }
        float sve = std::max(sv, 1.0f - vct); size_t vp = st.video_token_grid_mask.size();
        for (size_t c = 0; c < 24; ++c) for (size_t i = 0; i < vp; ++i) if (float m = st.video_token_grid_mask[i]; m < 1.0f) {
            size_t k = c * vp + i; vx[k] = m * vx[k] + (1.0f - m) * ((1.0f - sve) * st.video_clean_latent[k] + sve * vn[k]);
        }
    }
    if (st.has_masked_audio && st.audio_shape[3] > 0) {
        if (!an || !ax) { set_err(err, "null audio reinject ptr"); return false; }
        float sae = std::max(static_cast<float>(shift_sig(sv, shv, sha)), 1.0f - act), sc = carry ? asc : 1.0f;
        size_t ap = st.audio_token_grid_mask.size();
        for (size_t c = 0; c < 32; ++c) for (size_t i = 0; i < ap; ++i) if (float m = st.audio_token_grid_mask[i]; m < 1.0f) {
            size_t k = c * ap + i; ax[k] = m * ax[k] + (1.0f - m) * (((1.0f - sae) * st.audio_clean_latent[k] + sae * an[k]) * sc);
        }
    }
    return true;
}

bool pack_h3_rows_with_cond_mask(const float* tr, size_t ntr, const float* cr, size_t ncr, std::span<const uint8_t> um, int32_t fd, std::vector<float>& out, std::string* err) {
    if (ntr + ncr != um.size() || fd <= 0) { set_err(err, "pack_h3_rows mismatch"); return false; }
    out.resize(um.size() * size_t(fd)); size_t ti = 0, ci = 0;
    for (size_t i = 0; i < um.size(); ++i) {
        const float* s = um[i] ? (ti < ntr ? tr + (ti++) * fd : nullptr) : (ci < ncr ? cr + (ci++) * fd : nullptr);
        if (!s) { set_err(err, "pack_h3_rows count mismatch"); return false; }
        std::memcpy(&out[i * fd], s, size_t(fd) * sizeof(float));
    }
    return ti == ntr && ci == ncr;
}

std::pair<int32_t, int32_t> compute_h3_ref_image_size(int32_t iw, int32_t ih, int32_t tw, int32_t th, H3RefImageSizeMode mode, int32_t m) {
    double s = mode == H3RefImageSizeMode::Max ? std::min(1.0, double(H3_REF_IMAGE_MAX_SHORT_EDGE) / std::max(1, std::min(iw, ih)))
                                               : std::min(1.0, std::sqrt((1.0 * tw * th) / std::max(1.0, 1.0 * iw * ih)));
    return {align_h3_canvas_dim(static_cast<int32_t>(std::llround(iw * s)), m), align_h3_canvas_dim(static_cast<int32_t>(std::llround(ih * s)), m)};
}
std::pair<int32_t, int32_t> compute_h3_image_edit_ref_size(int32_t iw, int32_t ih, bool vae, int32_t m) {
    double s = std::min(1.0, double(vae ? H3_IMAGE_REF_VAE_MAX_SHORT_EDGE : H3_IMAGE_REF_SHORT_EDGE) / std::max(1, std::min(iw, ih)));
    return {align_h3_canvas_dim(static_cast<int32_t>(std::llround(iw * s)), m), align_h3_canvas_dim(static_cast<int32_t>(std::llround(ih * s)), m)};
}
std::pair<int32_t, int32_t> compute_h3_ref_video_size(int32_t vw, int32_t vh, int32_t m) {
    double s = std::min({1.0, double(H3_BASE_SHORT_EDGE) / std::max(1, std::min(vw, vh)), std::sqrt(double(H3_MAX_ADAPT_PIXELS) / std::max(1.0, 1.0 * vw * vh))});
    return {align_h3_canvas_dim(static_cast<int32_t>(std::llround(vw * s)), m), align_h3_canvas_dim(static_cast<int32_t>(std::llround(vh * s)), m)};
}

bool resolve_h3_multimodal_refs(int32_t tw, int32_t th, int32_t tfc, H3RefImageSizeMode rmode, std::span<const H3RefImageSpec> imgs,
                                std::span<const H3RefVideoSpec> vids, std::span<const H3RefAudioSpec> auds, std::vector<H3RefPresentationItem>& pres,
                                std::vector<H3ResolvedRefBlock>& blks, bool inc_vae, std::string* err) {
    pres.clear(); blks.clear(); int32_t pi = 1, vi = 1, ai = 1;
    for (const auto& im : imgs) {
        if (im.width <= 0 || im.height <= 0) { set_err(err, "bad ref image"); return false; }
        auto [sw, sh] = compute_h3_ref_image_size(im.width, im.height, tw, th, rmode);
        pres.push_back({H3RefPresentationKind::Picture, pi, "<Picture " + std::to_string(pi) + ">", sw, sh, 1, {}}); ++pi;
        if (inc_vae) blks.push_back({H3RefBlockKind::Image, 1, sh / 16, sw / 16, 0, im.latent_data, im.latent_numel, nullptr, 0});
    }
    for (const auto& vd : vids) {
        if (vd.width <= 0 || vd.height <= 0 || vd.frame_count <= 0) { set_err(err, "bad ref video"); return false; }
        auto [sw, sh] = compute_h3_ref_video_size(vd.width, vd.height);
        int32_t rf = std::min(vd.frame_count, std::max(1, tfc)), cf = rf < 5 ? 1 : (17 * ((rf - 5) / 17) + 5), vt = rf < 5 ? 1 : (2 + 5 * ((rf - 5) / 17));
        std::vector<double> ts; for (double sc = 0.0; sc < cf / 24.0 - 1e-9 || ts.empty(); sc += 0.5) ts.push_back(sc);
        int32_t at = 0;
        if (vd.has_soundtrack) {
            at = vd.soundtrack_audio_latent_t > 0 ? vd.soundtrack_audio_latent_t : static_cast<int32_t>(std::ceil(cf * H3_FRAME_RESCALE - 1e-9));
            pres.push_back({H3RefPresentationKind::Audio, ai, "<Audio " + std::to_string(ai) + ">", 0, 0, 0, {}}); ++ai;
        }
        pres.push_back({H3RefPresentationKind::Video, vi, "<Video " + std::to_string(vi) + ">", sw, sh, cf, std::move(ts)}); ++vi;
        if (inc_vae) blks.push_back({vd.has_soundtrack ? H3RefBlockKind::VideoAudio : H3RefBlockKind::Video, vt, sh / 16, sw / 16, at, vd.video_latent_data, vd.video_latent_numel, vd.audio_latent_data, vd.audio_latent_numel});
    }
    for (const auto& au : auds) {
        if (au.audio_latent_t <= 0) { set_err(err, "bad ref audio"); return false; }
        pres.push_back({H3RefPresentationKind::Audio, ai, "<Audio " + std::to_string(ai) + ">", 0, 0, 0, {}}); ++ai;
        blks.push_back({H3RefBlockKind::Audio, 0, 0, 0, au.audio_latent_t, nullptr, 0, au.audio_latent_data, au.audio_latent_numel});
    }
    return true;
}

bool validate_h3_multimodal_prompt_tags(const std::string& p, int32_t np, int32_t nv, int32_t na, std::string* err) {
    auto chk = [&](std::string_view pfx, char ec, int32_t lim) {
        for (size_t pos = 0; (pos = p.find(pfx, pos)) != std::string::npos;) {
            pos += pfx.size(); size_t d0 = pos;
            while (pos < p.size() && std::isdigit(static_cast<unsigned char>(p[pos]))) ++pos;
            if (pos == d0 || (ec != '\0' && (pos >= p.size() || p[pos] != ec))) { set_err(err, "malformed tag"); return false; }
            int32_t v = std::atoi(p.substr(d0, pos - d0).c_str());
            if (v < 1 || v > lim) { set_err(err, "tag index out of range"); return false; }
        }
        return true;
    };
    return chk("<Picture ", '>', np) && chk("<Video ", '>', nv) && chk("<Audio ", '>', na) && chk("@image_", '\0', np) && chk("@video_", '\0', nv) && chk("@audio_", '\0', na);
}

double compute_h3_ref_t_span(const H3ResolvedRefBlock& b, const H3LayoutConfig& cfg) {
    double vs = b.latent_t <= 0 ? 0.0 : (b.kind == H3RefBlockKind::Image ? 1.0 : cfg.frame_rescale * frame_count_from_video_latent_t(b.latent_t, cfg));
    return std::max(vs, static_cast<double>(std::max<int32_t>(0, b.ref_audio_t)));
}

bool build_h3_multimodal_packed_layout(int32_t tl, std::span<const H3ResolvedKeyframe> kfs, std::span<const H3ResolvedRefBlock> refs,
                                       int32_t at, const std::array<int32_t, 3>& vs, H3MultimodalPackedLayout& out, const H3LayoutConfig& cfg, std::string* err) {
    if (tl <= 0 || vs[0] <= 0 || vs[1] <= 0 || vs[2] <= 0 || at < 0) { set_err(err, "bad layout dims"); return false; }
    out = H3MultimodalPackedLayout{};
    for (int32_t i = 0; i < tl; ++i) out.packed.position_ids.insert(out.packed.position_ids.end(), {double(i), 0.0, 0.0});
    out.packed.seq_len = tl; out.comfy_segment_kinds.push_back(H3ComfySegmentKind::Text);
    out.packed.segments.push_back({0, tl, static_cast<int32_t>(H3SegmentKind::Text), 0});
    int32_t p = std::max(1, cfg.spatial_patch), hp = pad_mult(vs[1], p), wp = pad_mult(vs[2], p);
    auto wa = make_axis(wp, p, std::sqrt(1.0 * hp * wp), cfg.coord_scale);
    double wl = wa.front(), wh = wa.back(), cur = tl;
    int32_t cv = 0, ca = 0;
    if (!cfg.sink_decouple) {
        // Default ComfyUI segment order: [Text | RefImg/RefAudio/VideoAudio... | Cond/CondAudio... | Audio | Video]
        for (const auto& r : refs) {
            if (r.kind == H3RefBlockKind::Image) {
                if (r.latent_t > 0) append_vseg(out, H3ComfySegmentKind::RefImg, cv++, r.latent_t, r.latent_h, r.latent_w, cur, 0, cfg);
            } else if (r.kind == H3RefBlockKind::Audio) {
                if (r.ref_audio_t > 0) append_aseg(out, H3ComfySegmentKind::RefAudio, ca++, r.ref_audio_t, cur, 0, wl, wh, cfg);
            } else {
                double rwl = wl, rwh = wh;
                if (r.latent_h > 0 && r.latent_w > 0) {
                    int32_t rhp = pad_mult(r.latent_h, p), rwp = pad_mult(r.latent_w, p);
                    auto rwa = make_axis(rwp, p, std::sqrt(1.0 * rhp * rwp), cfg.coord_scale);
                    rwl = rwa.front();
                    rwh = rwa.back();
                }
                if (r.ref_audio_t > 0) append_aseg(out, H3ComfySegmentKind::RefAudio, ca++, r.ref_audio_t, cur, 0, rwl, rwh, cfg);
                if (r.latent_t > 0) append_vseg(out, H3ComfySegmentKind::RefImg, cv++, r.latent_t, r.latent_h, r.latent_w, cur, 0, cfg);
            }
            cur += compute_h3_ref_t_span(r, cfg);
        }
        out.target_origin_t = cur;
        for (const auto& kf : kfs) {
            double kt = cur + kf.timeline_offset_t;
            if (kf.has_video && kf.video_latent_t > 0) append_vseg(out, H3ComfySegmentKind::Cond, cv++, kf.video_latent_t, kf.video_latent_h, kf.video_latent_w, kt, 0, cfg);
            if (kf.has_audio && kf.cropped_audio_latent_t > 0) append_aseg(out, H3ComfySegmentKind::CondAudio, ca++, kf.cropped_audio_latent_t, kt, 0, wl, wh, cfg);
        }
        if (at > 0) append_aseg(out, H3ComfySegmentKind::Audio, 0, at, cur, 1, wl, wh, cfg);
        append_vseg(out, H3ComfySegmentKind::Video, 0, vs[0], vs[1], vs[2], cur, 1, cfg);
    } else {
        // Decoupled order: [Text | RefAudio (RefAudio+CondAudio) | Audio | CondVideo (RefImg+Cond) | Video]
        // Compute exact cursors, w-bounds, and sub_index in canonical ComfyUI order so every token's
        // RoPE (t, h, w), sub_index, and update mask are 100% mathematically identical.
        struct PendingVSeg {
            H3ComfySegmentKind ck;
            int32_t sub;
            int32_t vt, vh, vw;
            double bt;
            uint8_t upd;
        };
        struct PendingASeg {
            H3ComfySegmentKind ck;
            int32_t sub;
            int32_t at;
            double bt;
            uint8_t upd;
            double wl, wh;
        };
        std::vector<PendingASeg> pending_ref_audio;
        std::vector<PendingVSeg> pending_cond_video;
        for (const auto& r : refs) {
            if (r.kind == H3RefBlockKind::Image) {
                if (r.latent_t > 0) pending_cond_video.push_back({H3ComfySegmentKind::RefImg, cv++, r.latent_t, r.latent_h, r.latent_w, cur, 0});
            } else if (r.kind == H3RefBlockKind::Audio) {
                if (r.ref_audio_t > 0) pending_ref_audio.push_back({H3ComfySegmentKind::RefAudio, ca++, r.ref_audio_t, cur, 0, wl, wh});
            } else {
                double rwl = wl, rwh = wh;
                if (r.latent_h > 0 && r.latent_w > 0) {
                    int32_t rhp = pad_mult(r.latent_h, p), rwp = pad_mult(r.latent_w, p);
                    auto rwa = make_axis(rwp, p, std::sqrt(1.0 * rhp * rwp), cfg.coord_scale);
                    rwl = rwa.front();
                    rwh = rwa.back();
                }
                if (r.ref_audio_t > 0) pending_ref_audio.push_back({H3ComfySegmentKind::RefAudio, ca++, r.ref_audio_t, cur, 0, rwl, rwh});
                if (r.latent_t > 0) pending_cond_video.push_back({H3ComfySegmentKind::RefImg, cv++, r.latent_t, r.latent_h, r.latent_w, cur, 0});
            }
            cur += compute_h3_ref_t_span(r, cfg);
        }
        out.target_origin_t = cur;
        for (const auto& kf : kfs) {
            double kt = cur + kf.timeline_offset_t;
            if (kf.has_video && kf.video_latent_t > 0) pending_cond_video.push_back({H3ComfySegmentKind::Cond, cv++, kf.video_latent_t, kf.video_latent_h, kf.video_latent_w, kt, 0});
            if (kf.has_audio && kf.cropped_audio_latent_t > 0) pending_ref_audio.push_back({H3ComfySegmentKind::CondAudio, ca++, kf.cropped_audio_latent_t, kt, 0, wl, wh});
        }
        for (const auto& a : pending_ref_audio) append_aseg(out, a.ck, a.sub, a.at, a.bt, a.upd, a.wl, a.wh, cfg);
        if (at > 0) append_aseg(out, H3ComfySegmentKind::Audio, 0, at, cur, 1, wl, wh, cfg);
        for (const auto& v : pending_cond_video) append_vseg(out, v.ck, v.sub, v.vt, v.vh, v.vw, v.bt, v.upd, cfg);
        append_vseg(out, H3ComfySegmentKind::Video, 0, vs[0], vs[1], vs[2], cur, 1, cfg);
    }
    out.signature = {tl, vs[0], hp, wp, at}; return true;
}

bool build_h3_packed_layout(int32_t tl, std::span<const std::array<int32_t, 3>> cvs, std::span<const int32_t> cal,
                            int32_t at, const std::array<int32_t, 3>& vs, H3PackedLayout& out, const H3LayoutConfig& cfg, std::string* err) {
    std::vector<H3ResolvedRefBlock> refs;
    for (const auto& s : cvs) refs.push_back({s[0] == 1 ? H3RefBlockKind::Image : H3RefBlockKind::Video, s[0], s[1], s[2], 0, nullptr, 0, nullptr, 0});
    for (int32_t a : cal) refs.push_back({H3RefBlockKind::Audio, 0, 0, 0, a, nullptr, 0, nullptr, 0});
    H3MultimodalPackedLayout mm;
    if (!build_h3_multimodal_packed_layout(tl, {}, refs, at, vs, mm, cfg, err)) return false;
    out = std::move(mm.packed); return true;
}

const char* to_string(H3ControlNetMode mode) {
    switch (mode) {
        case H3ControlNetMode::Depth: return "depth";
        case H3ControlNetMode::Canny: return "canny";
        case H3ControlNetMode::Pose: return "pose";
        case H3ControlNetMode::Tile: return "tile";
        case H3ControlNetMode::Inpaint: return "inpaint";
    }
    return "depth";
}

bool parse_h3_controlnet_mode(std::string_view text, H3ControlNetMode& out_mode, std::string* err) {
    const std::string low = lower_trim(text);
    if (low == "depth") { out_mode = H3ControlNetMode::Depth; return true; }
    if (low == "canny") { out_mode = H3ControlNetMode::Canny; return true; }
    if (low == "pose") { out_mode = H3ControlNetMode::Pose; return true; }
    if (low == "tile") { out_mode = H3ControlNetMode::Tile; return true; }
    if (low == "inpaint") { out_mode = H3ControlNetMode::Inpaint; return true; }
    set_err(err, "invalid control_mode '" + std::string(text) + "' (expected depth|canny|pose|tile|inpaint)");
    return false;
}

float percent_to_h3_sigma(float pct, float shift) noexcept {
    if (pct <= 0.0f) return 1.0f;
    if (pct >= 1.0f) return 0.0f;
    const double t = 1.0 - static_cast<double>(pct);
    const double s = static_cast<double>(shift);
    if (s == 1.0) return static_cast<float>(t);
    return static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
}

std::vector<uint8_t> compute_controlnet_active_steps(
    std::span<const float> sigmas_v,
    float shift_v,
    float start_pct,
    float end_pct,
    float strength) {
    const size_t steps = sigmas_v.size() > 1 ? (sigmas_v.size() - 1) : 0;
    std::vector<uint8_t> mask(steps, 0);
    if (steps == 0 || !(strength > 0.0f) || start_pct >= end_pct) {
        return mask;
    }
    const float sigma_start = percent_to_h3_sigma(start_pct, shift_v);
    const float sigma_end = percent_to_h3_sigma(end_pct, shift_v);
    for (size_t s = 0; s < steps; ++s) {
        const float sv = sigmas_v[s];
        if (sigma_end <= sv && sv <= sigma_start) {
            mask[s] = 1;
        }
    }
    return mask;
}

bool build_spark_topk_schedule(
    std::string_view spec,
    int32_t steps,
    int32_t dense_steps,
    float default_topk,
    std::vector<float>& out_ratios,
    std::string* err) {
    if (steps <= 0) {
        set_err(err, "spark_topk_schedule requires steps > 0");
        return false;
    }
    if (!std::isfinite(default_topk) || default_topk <= 0.0f || default_topk > 1.0f) {
        set_err(err, "invalid default spark_topk (expected (0, 1])");
        return false;
    }
    const std::string low = lower_trim(spec);
    out_ratios.assign(static_cast<size_t>(steps), default_topk);
    if (low.empty() || low == "off" || low == "none" || low == "flat") {
        return true;
    }
    if (low.rfind("cosine:", 0) == 0) {
        const std::string rest = low.substr(7);
        const size_t sep = rest.find(':');
        if (sep == std::string::npos || sep == 0 || sep + 1 >= rest.size()) {
            set_err(err, "invalid cosine spark_topk_schedule (expected cosine:<rho_max>:<rho_min>)");
            return false;
        }
        auto parse_ratio = [](const std::string& tok, float& out_v) -> bool {
            char* ep = nullptr;
            float v = std::strtof(tok.c_str(), &ep);
            if (ep == tok.c_str() || *ep != '\0' || !std::isfinite(v)) return false;
            out_v = v;
            return true;
        };
        float rho_max = 0.0f, rho_min = 0.0f;
        if (!parse_ratio(rest.substr(0, sep), rho_max) || !parse_ratio(rest.substr(sep + 1), rho_min) ||
            rho_min <= 0.0f || rho_max > 1.0f || rho_min > rho_max) {
            set_err(err, "invalid cosine spark_topk_schedule bounds (require 0 < rho_min <= rho_max <= 1.0)");
            return false;
        }
        const int32_t clamped_dense = std::clamp<int32_t>(dense_steps, 0, steps);
        const int32_t n_spark = steps - clamped_dense;
        const double denom = static_cast<double>(std::max<int32_t>(1, n_spark - 1));
        constexpr double kPi = 3.14159265358979323846;
        for (int32_t step = 0; step < steps; ++step) {
            if (step < clamped_dense) {
                out_ratios[static_cast<size_t>(step)] = rho_max;
            } else {
                const int32_t s = step - clamped_dense;
                const double angle = kPi * static_cast<double>(s) / denom;
                out_ratios[static_cast<size_t>(step)] =
                    static_cast<float>(rho_min + 0.5 * (rho_max - rho_min) * (1.0 + std::cos(angle)));
            }
        }
        return true;
    }
    set_err(err, "unsupported spark_topk_schedule '" + std::string(spec) + "' (expected '', 'off', or 'cosine:<rho_max>:<rho_min>')");
    return false;
}

std::vector<float> build_u_shaped_layer_spark_topk(
    int32_t num_layers,
    float base_topk,
    bool is_action_or_cn,
    float outlier_topk,
    std::span<const uint8_t> outlier_mask) {
    if (num_layers <= 0) {
        return {};
    }
    const float base = std::isfinite(base_topk) ? std::clamp(base_topk, 0.05f, 1.0f) : 0.20f;
    const float out_tk = std::isfinite(outlier_topk) ? std::clamp(outlier_topk, 0.05f, 1.0f) : 0.36f;
    const float protect_tk = std::clamp(std::max(base, out_tk), 0.05f, 1.0f);

    std::vector<float> topk(static_cast<size_t>(num_layers), base);
    if (num_layers == 1) {
        topk[0] = protect_tk;
        return topk;
    }
    if (num_layers == 2) {
        topk[0] = protect_tk;
        topk[1] = protect_tk;
        return topk;
    }

    // U-shaped high-frequency preservation profile (exact layer bands for 50-layer H3 DiT,
    // proportionally mapped for general N-layer models):
    // - L00, L(N-1), outlier_mask[l] != 0: locked >= max(base_topk, outlier_topk) (default 0.36)
    // - Shallow L01..09: smooth descent keeping >= 0.17
    // - Mid L10..37: moderate reduction keeping >= 0.12
    // - Tail L38..48: smooth ascent >= 0.17 up to >= 0.18 (Red-team Veto #22: strictly forbids < 0.16)
    const int32_t shallow_end = (num_layers == 50)
        ? 9
        : std::clamp<int32_t>((num_layers * 9) / 50, 1, num_layers - 2);
    const int32_t tail_start = (num_layers == 50)
        ? 38
        : std::clamp<int32_t>((num_layers * 38) / 50, shallow_end + 1, num_layers - 2);

    const float shallow_hi = std::max(0.19f, base);
    const float shallow_lo = std::max(0.17f, base * 0.85f);
    const float tail_lo = std::max(0.17f, base * 0.85f);
    const float tail_hi = std::max(0.18f, base * 0.90f);
    const float mid_edge = std::max(0.135f, std::min(shallow_lo, base * 0.72f));
    const float mid_valley = std::max(0.12f, std::min(mid_edge, base * 0.62f));

    constexpr double kPi = 3.14159265358979323846;
    for (int32_t l = 0; l < num_layers; ++l) {
        float v = base;
        if (l == 0 || l == num_layers - 1) {
            v = protect_tk;
        } else if (l <= shallow_end) {
            const double t = (shallow_end > 1)
                ? static_cast<double>(l - 1) / static_cast<double>(shallow_end - 1)
                : 0.0;
            const double w = 0.5 * (1.0 + std::cos(kPi * t)); // 1 -> 0
            v = static_cast<float>(shallow_lo + w * (shallow_hi - shallow_lo));
            v = std::max(v, 0.17f);
        } else if (l >= tail_start) {
            const int32_t tail_end = num_layers - 2;
            const double t = (tail_end > tail_start)
                ? static_cast<double>(l - tail_start) / static_cast<double>(tail_end - tail_start)
                : 1.0;
            const double w = 0.5 * (1.0 - std::cos(kPi * t)); // 0 -> 1
            v = static_cast<float>(tail_lo + w * (tail_hi - tail_lo));
            v = std::max(v, 0.17f);
        } else {
            const int32_t mid_start = shallow_end + 1;
            const int32_t mid_end = tail_start - 1;
            const double t = (mid_end > mid_start)
                ? static_cast<double>(l - mid_start) / static_cast<double>(mid_end - mid_start)
                : 0.5;
            // Symmetric U-valley in mid layers: mid_edge at ends, mid_valley at center.
            const double w = 0.5 * (1.0 + std::cos(2.0 * kPi * t)); // 1 at edges, 0 at center
            v = static_cast<float>(mid_valley + w * (mid_edge - mid_valley));
            v = std::max(v, 0.12f);
        }

        if (static_cast<size_t>(l) < outlier_mask.size() && outlier_mask[static_cast<size_t>(l)] != 0u) {
            v = std::max(v, protect_tk);
        }
        topk[static_cast<size_t>(l)] = std::clamp(v, 0.05f, 1.0f);
    }

    if (is_action_or_cn) {
        constexpr double kMinActionMean = 0.150;
        double sum = 0.0;
        for (float v : topk) {
            sum += static_cast<double>(v);
        }
        const double mean = sum / static_cast<double>(num_layers);
        if (mean < kMinActionMean) {
            const double deficit = (kMinActionMean - mean) * static_cast<double>(num_layers);
            double headroom = 0.0;
            for (float v : topk) {
                if (v < 1.0f) {
                    headroom += static_cast<double>(1.0f - v);
                }
            }
            if (headroom > 1e-9) {
                const double scale = std::min(
                    1.0,
                    (deficit + 1e-5 * static_cast<double>(num_layers)) / headroom);
                for (float& v : topk) {
                    if (v < 1.0f) {
                        v = static_cast<float>(
                            std::min(1.0, static_cast<double>(v) + scale * static_cast<double>(1.0f - v)));
                    }
                }
            }
        }
    }

    for (int32_t l = 0; l < num_layers; ++l) {
        float& v = topk[static_cast<size_t>(l)];
        if (l == 0 || l == num_layers - 1 ||
            (static_cast<size_t>(l) < outlier_mask.size() && outlier_mask[static_cast<size_t>(l)] != 0u)) {
            v = std::max(v, protect_tk);
        } else if (l <= shallow_end || l >= tail_start) {
            v = std::max(v, 0.17f);
        } else {
            v = std::max(v, 0.12f);
        }
        v = std::clamp(v, 0.05f, 1.0f);
    }
    return topk;
}

bool validate_twopass_aspect_and_scale(
    int32_t w1,
    int32_t h1,
    int32_t w2,
    int32_t h2,
    bool allow_aspect_stretch,
    double max_ar_drift,
    double* out_scale_w,
    double* out_scale_h,
    double* out_ar_drift,
    std::string* err) {
    if (out_scale_w != nullptr) *out_scale_w = 0.0;
    if (out_scale_h != nullptr) *out_scale_h = 0.0;
    if (out_ar_drift != nullptr) *out_ar_drift = 0.0;

    if (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0) {
        set_err(err, "twopass canvas dimensions must be positive");
        return false;
    }
    if ((w1 % H3_CANVAS_MULTIPLE) != 0 || (h1 % H3_CANVAS_MULTIPLE) != 0 ||
        (w2 % H3_CANVAS_MULTIPLE) != 0 || (h2 % H3_CANVAS_MULTIPLE) != 0) {
        set_err(err, "twopass canvas dimensions must be 32-aligned (multiples of 32)");
        return false;
    }
    if (!std::isfinite(max_ar_drift) || max_ar_drift < 0.0) {
        set_err(err, "twopass max_aspect_ratio_drift must be finite and >= 0");
        return false;
    }

    const double scale_w = static_cast<double>(w2) / static_cast<double>(w1);
    const double scale_h = static_cast<double>(h2) / static_cast<double>(h1);
    const double ar1 = static_cast<double>(w1) / static_cast<double>(h1);
    const double ar2 = static_cast<double>(w2) / static_cast<double>(h2);
    const double signed_drift = (ar2 / ar1) - 1.0;
    const double ar_drift = std::abs(signed_drift);

    if (out_scale_w != nullptr) *out_scale_w = scale_w;
    if (out_scale_h != nullptr) *out_scale_h = scale_h;
    if (out_ar_drift != nullptr) *out_ar_drift = ar_drift;

    const int64_t w1_64 = static_cast<int64_t>(w1);
    const int64_t h1_64 = static_cast<int64_t>(h1);
    const int64_t w2_64 = static_cast<int64_t>(w2);
    const int64_t h2_64 = static_cast<int64_t>(h2);
    if (w2_64 < w1_64 || w2_64 > 4 * w1_64 || h2_64 < h1_64 || h2_64 > 4 * h1_64) {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "twopass spatial scale out of supported [1.0x, 4.0x] range: %dx%d -> %dx%d (scale_w=%.3fx, scale_h=%.3fx)",
            w1, h1, w2, h2, scale_w, scale_h);
        set_err(err, buf);
        return false;
    }

    if (!allow_aspect_stretch && ar_drift > max_ar_drift + 1e-9) {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "twopass aspect-ratio drift %+.2f%% exceeds %.2f%% limit for %dx%d -> %dx%d; "
            "for 1920x1088 recommend 1344x768 (+0.84%%) or 1280x736 (+1.47%%), or set allow_aspect_stretch=true",
            signed_drift * 100.0, max_ar_drift * 100.0, w1, h1, w2, h2);
        set_err(err, buf);
        return false;
    }
    return true;
}

bool build_h3_twopass_plan(const H3FullModeSpec& bs, const H3ValidatedModePlan& s1, H3TwoPassPlan& out, std::string* err) {
    const auto& tp = bs.twopass;
    if (bs.mode == H3GenerationMode::H3Image) {
        set_err(err, "twopass is not supported for H3Image mode");
        return false;
    }
    if ((tp.stage2_width != 0 || tp.stage2_height != 0) &&
        (tp.stage2_width <= 0 || tp.stage2_height <= 0)) {
        set_err(err, "twopass requires both stage2_width and stage2_height to be positive when specified");
        return false;
    }
    const int32_t w2 = tp.stage2_width > 0 ? tp.stage2_width : 2 * s1.aligned_width;
    const int32_t h2 = tp.stage2_height > 0 ? tp.stage2_height : 2 * s1.aligned_height;
    double scale_w = 0.0, scale_h = 0.0, ar_drift = 0.0;
    if (!validate_twopass_aspect_and_scale(
            s1.aligned_width, s1.aligned_height, w2, h2,
            tp.allow_aspect_stretch, static_cast<double>(tp.max_aspect_ratio_drift),
            &scale_w, &scale_h, &ar_drift, err)) {
        return false;
    }
    if (tp.stage2_steps <= 0 || !std::isfinite(tp.stage2_denoise) ||
        tp.stage2_denoise <= 0.0f || tp.stage2_denoise > 1.0f) {
        set_err(err, "invalid twopass schedule");
        return false;
    }
    for (const auto& l : tp.stage2_loras) if (contains_forbidden_quant_token(l.path)) { set_err(err, "forbidden stage2 lora"); return false; }
    if (!tp.upscaler_3d_path.empty() && contains_forbidden_quant_token(tp.upscaler_3d_path)) { set_err(err, "forbidden upscaler"); return false; }
    out = H3TwoPassPlan{};
    out.stage1_width = s1.aligned_width; out.stage1_height = s1.aligned_height;
    out.stage2_width = w2; out.stage2_height = h2;
    out.scale_w = scale_w; out.scale_h = scale_h; out.aspect_ratio_drift = ar_drift;
    out.stage1_video_latent_shape = s1.video_latent_shape; out.stage2_video_latent_shape = {1, 24, s1.temporal.video_latent_t, h2 / 16, w2 / 16};
    out.audio_latent_shape = s1.audio_latent_shape;
    out.stage1_seed = bs.seed; out.stage2_seed = tp.stage2_seed_override >= 0 ? tp.stage2_seed_override : (bs.seed + tp.stage2_seed_offset);
    out.stage1_sample_cfg = s1.sample_cfg;
    out.stage2_sample_cfg = {tp.stage2_steps, tp.stage2_denoise, tp.stage2_shift_v, tp.stage2_shift_a, tp.stage2_dense_steps, tp.stage2_spark_topk, tp.stage2_lock_audio, tp.stage2_reuse_kv};
    if (!build_h3_cfg_plan(tp.stage2_cfg, bs.negative_prompt, out.stage2_cfg_plan, err)) return false;
    out.stage1_cfg_plan = s1.cfg_plan; out.stage1_loras = s1.loras; out.stage2_loras = tp.stage2_loras;
    out.requires_lora_refold_before_b2 = (out.stage1_loras != out.stage2_loras);
    const bool s2_cn_enabled = bs.controlnet.enabled && bs.controlnet.pass2_enabled;
    const float s2_cn_strength = s2_cn_enabled ? bs.controlnet.effective_pass2_strength() : 0.0f;
    const float s2_cn_start = s2_cn_enabled ? bs.controlnet.effective_pass2_start_percent() : 0.0f;
    const float s2_cn_end = s2_cn_enabled ? bs.controlnet.effective_pass2_end_percent() : 0.0f;
    if (s2_cn_enabled) {
        if (!std::isfinite(s2_cn_strength) || s2_cn_strength < 0.0f || s2_cn_strength > 2.0f) {
            set_err(err, "pass2 controlnet strength must be in [0.0, 2.0]");
            return false;
        }
        if (!std::isfinite(s2_cn_start) || !std::isfinite(s2_cn_end) ||
            s2_cn_start < 0.0f || s2_cn_end > 1.0f || s2_cn_start > s2_cn_end) {
            set_err(err, "bad pass2 controlnet range (expected 0.0 <= start <= end <= 1.0)");
            return false;
        }
    }
    out.stage1_sigmas_v = s1.sigmas_v; out.stage1_sigmas_a = s1.sigmas_a; out.stage1_schedule = s1.schedule;
    const std::string s2_solver = lower_trim(bs.solver);
    if (s2_solver == "unipc") {
        H3UniPcScheduleConfig ucfg{};
        ucfg.steps = tp.stage2_steps;
        ucfg.denoise = tp.stage2_denoise;
        ucfg.shift_v = tp.stage2_shift_v;
        ucfg.shift_a = tp.stage2_shift_a;
        ucfg.gamma = bs.pass2_abm32_gamma;
        ucfg.lock_audio = tp.stage2_lock_audio;
        ucfg.use_pass2_curvature_grid = bs.pass2_curvature_grid;
        ucfg.use_curvature_grid_v2 = bs.curvature_grid_v2;
        ucfg.enable_unipc_3m = bs.unipc_3m;
        ucfg.max_order = bs.unipc_3m ? 3 : 2;
        ucfg.tvd_beta = bs.tvd_beta;
        if (s2_cn_enabled && s2_cn_strength > 0.0f &&
            s2_cn_end > 0.0f && s2_cn_end < 1.0f) {
            ucfg.knot_pin_b_values.push_back(1.0f - s2_cn_end);
        }
        H3UniPcSchedule usched{};
        if (!build_unipc_schedule(ucfg, usched, err)) return false;
        out.stage2_sigmas_v = std::move(usched.sigmas_v);
    } else if (s2_solver == "abm32") {
        H3Abm32ScheduleConfig acfg{};
        acfg.steps = tp.stage2_steps;
        acfg.denoise = tp.stage2_denoise;
        acfg.shift_v = tp.stage2_shift_v;
        acfg.shift_a = tp.stage2_shift_a;
        acfg.gamma = bs.pass2_abm32_gamma;
        acfg.lock_audio = tp.stage2_lock_audio;
        if (s2_cn_enabled && s2_cn_strength > 0.0f &&
            s2_cn_end > 0.0f && s2_cn_end < 1.0f) {
            acfg.knot_pin_b_values.push_back(1.0f - s2_cn_end);
        }
        H3Abm32Schedule abm_sched{};
        if (!build_abm32_schedule(acfg, abm_sched, err)) return false;
        out.stage2_sigmas_v = std::move(abm_sched.sigmas_v);
    } else {
        out.stage2_sigmas_v = plan_sigmas(tp.stage2_steps, tp.stage2_denoise, tp.stage2_shift_v);
    }
    out.stage2_schedule = calc_sched(out.stage2_sigmas_v, tp.stage2_shift_v, tp.stage2_shift_a, tp.stage2_lock_audio, !s1.keyframes.empty() || !s1.ref_blocks.empty(), true);
    out.stage2_sigmas_a = out.stage2_schedule.sigmas_a;
    out.handoff_cfg = r9700::app::Stage2HandoffConfig{};
    out.handoff_cfg.seed_override = tp.stage2_seed_override;
    out.handoff_cfg.seed_offset = tp.stage2_seed_offset;
    out.handoff_cfg.steps = tp.stage2_steps;
    out.handoff_cfg.denoise = tp.stage2_denoise;
    out.handoff_cfg.shift_v = tp.stage2_shift_v;
    out.handoff_cfg.shift_a = tp.stage2_shift_a;
    out.handoff_cfg.dense_steps = tp.stage2_dense_steps;
    out.handoff_cfg.spark_topk = tp.stage2_spark_topk;
    out.handoff_cfg.lock_audio = tp.stage2_lock_audio;
    out.handoff_cfg.stage = std::to_string(std::min(w2, h2)) + "p";
    out.handoff_cfg.enforce_2x_spatial = false;
    out.handoff_cfg.min_spatial_scale = 1.0f;
    out.handoff_cfg.max_spatial_scale = 4.0f;
    out.handoff_cfg.max_aspect_ratio_drift = tp.max_aspect_ratio_drift;
    out.handoff_cfg.allow_aspect_stretch = tp.allow_aspect_stretch;
    out.handoff_cfg.layout_cfg = bs.layout_cfg;

    constexpr double kLongSeqAttnThreshold = 48000.0;
    const double s1_vid_tokens = double(s1.temporal.video_latent_t) * (s1.aligned_height / 32) * (s1.aligned_width / 32);
    const double s2_vid_tokens = double(s1.temporal.video_latent_t) * (h2 / 32) * (w2 / 32);
    const double extra_tokens = std::max(0.0, double(s1.pos_layout.packed.seq_len) - s1_vid_tokens);
    const double s1_tokens = s1_vid_tokens + extra_tokens;
    const double s2_tokens = s2_vid_tokens + extra_tokens;

    // Long sequences (> kLongSeqAttnThreshold = 48000 tokens) use chunked Head-Outer (1.00x H=1)
    // + chunked MLP, bounding marginal activation workspace growth to ~0.025 MiB/token.
    // Lazy ControlNet embed stores compact F32 patches [N_vid, 196] (~0.0008 MiB/vid_token)
    // instead of full BF16 [N_vid, 5376], keeping high-res B1 and P2-CN well under 29.5 GiB.
    auto estimate_dit_act_mib = [](double total_tokens, double vid_tokens, bool cn_active) -> double {
        const double base_act = (total_tokens > kLongSeqAttnThreshold)
            ? (2200.0 + total_tokens * 0.025)
            : (1024.0 + total_tokens * 0.068);
        const double cn_patch_act = cn_active ? (64.0 + vid_tokens * 0.0008) : 0.0;
        return base_act + cn_patch_act;
    };

    const bool s1_cn_vram = s1.controlnet_active && bs.controlnet.strength > 0.0f;
    const bool s2_cn_vram = s2_cn_enabled && s2_cn_strength > 0.0f;
    const double b1_weights = 20500.0 + (s1_cn_vram ? 900.0 : 0.0);
    const double b1_act = estimate_dit_act_mib(s1_tokens, s1_vid_tokens, s1_cn_vram);
    const double c_weights = 22100.0;
    const double c_act = 1600.0 + s1_tokens * 0.005 + s2_tokens * 0.012;
    const double b2_weights = 20500.0 + (s2_cn_vram ? 900.0 : 0.0);
    const double b2_act = estimate_dit_act_mib(s2_tokens, s2_vid_tokens, s2_cn_vram);

    std::vector<std::string> b1_load{"h3_dit_int8"};
    std::vector<std::string> b1_res{"h3_dit_int8"};
    std::vector<std::string> b1_evict{};
    if (s1_cn_vram) {
        b1_load.push_back("controlnet_int8_2slot");
        b1_res.push_back("controlnet_int8_2slot");
        b1_evict.push_back("controlnet_int8_2slot");
    }
    std::vector<std::string> b2_load{};
    std::vector<std::string> b2_res{"h3_dit_int8"};
    std::vector<std::string> b2_evict{"h3_dit_int8"};
    if (s2_cn_vram) {
        b2_load.push_back("controlnet_int8_2slot");
        b2_res.push_back("controlnet_int8_2slot");
        b2_evict.push_back("controlnet_int8_2slot");
    }
    out.vram_stages = {
        {H3PipelineStageId::StageA_EncodeCond, "StageA_EncodeCond", {"qwen3_vl", "vae_enc"}, {"qwen3_vl", "vae_enc"}, {"qwen3_vl", "vae_enc"}, 9200.0, 2200.0, 11400.0},
        {H3PipelineStageId::StageB1_Pass1DiT, "StageB1_Pass1DiT", std::move(b1_load), std::move(b1_res), std::move(b1_evict), b1_weights, b1_act, b1_weights + b1_act},
        {H3PipelineStageId::StageC_LatentUpscale3D, "StageC_LatentUpscale3D", {"upscaler_3d"}, {"h3_dit_int8", "upscaler_3d"}, {"upscaler_3d"}, c_weights, c_act, c_weights + c_act},
        {H3PipelineStageId::StageB2_Pass2DiT, "StageB2_Pass2DiT", std::move(b2_load), std::move(b2_res), std::move(b2_evict), b2_weights, b2_act, b2_weights + b2_act},
        {H3PipelineStageId::StageD_DecodeMux, "StageD_DecodeMux", {"vit3d_vae_dec", "bigvgan"}, {"vit3d_vae_dec", "bigvgan"}, {"vit3d_vae_dec", "bigvgan"}, 2600.0, 4800.0, 7400.0},
    };
    if (tp.stage2_spark_layer_mask_reuse != 1 && tp.stage2_spark_layer_mask_reuse != 2) {
        set_err(err, "stage2_spark_layer_mask_reuse must be 1 or 2");
        return false;
    }
    out.stage2_spark_layer_mask_reuse = tp.stage2_spark_layer_mask_reuse;
    if (!build_spark_topk_schedule(
            tp.stage2_spark_topk_schedule,
            tp.stage2_steps,
            tp.stage2_dense_steps,
            tp.stage2_spark_topk,
            out.stage2_spark_topk_per_step,
            err)) {
        return false;
    }
    const size_t s2_steps = out.stage2_sigmas_v.size() > 1 ? (out.stage2_sigmas_v.size() - 1) : 0;
    if (s2_cn_enabled) {
        out.stage2_controlnet_strength = s2_cn_strength;
        out.stage2_controlnet_start_percent = s2_cn_start;
        out.stage2_controlnet_end_percent = s2_cn_end;
        if (s2_cn_strength > 0.0f) {
            out.stage2_controlnet_active_steps = compute_controlnet_active_steps(
                out.stage2_sigmas_v,
                tp.stage2_shift_v,
                s2_cn_start,
                s2_cn_end,
                s2_cn_strength);
        } else {
            out.stage2_controlnet_active_steps.assign(s2_steps, 0);
        }
    } else {
        out.stage2_controlnet_strength = 0.0f;
        out.stage2_controlnet_start_percent = 0.0f;
        out.stage2_controlnet_end_percent = 0.0f;
        out.stage2_controlnet_active_steps.assign(s2_steps, 0);
    }
    for (const auto& st : out.vram_stages) out.max_peak_vram_mib = std::max(out.max_peak_vram_mib, st.estimated_peak_mib);
    if (out.max_peak_vram_mib > tp.vram_budget_mib) { set_err(err, "twopass exceeds VRAM budget"); return false; }
    return true;
}

bool validate_h3_full_mode_spec(const H3FullModeSpec& sp, H3ValidatedModePlan& out, std::string* err) {
    out = H3ValidatedModePlan{}; out.mode = sp.mode;
    for (const auto* p : {&sp.dit_model_path, &sp.qwen_model_path, &sp.video_vae_path, &sp.audio_vae_path, &sp.image_vae_path, &sp.controlnet.model_patch_path})
        if (!p->empty() && contains_forbidden_quant_token(*p)) { set_err(err, "forbidden quant path: " + *p); return false; }
    for (const auto& l : sp.loras) if (contains_forbidden_quant_token(l.path)) { set_err(err, "forbidden lora: " + l.path); return false; }
    int32_t w = sp.width, h = sp.height;
    if (sp.mode == H3GenerationMode::H3Image && (w <= 0 || h <= 0)) {
        if (!sp.ref_images.empty()) std::tie(w, h) = compute_h3_image_edit_ref_size(sp.ref_images[0].width, sp.ref_images[0].height, true);
        else w = h = H3_IMAGE_DEFAULT_SIZE;
    }
    if (w <= 0 || h <= 0) { set_err(err, "bad canvas"); return false; }
    if (sp.auto_align_canvas) { w = align_h3_canvas_dim(w); h = align_h3_canvas_dim(h); }
    else if (w % H3_CANVAS_MULTIPLE != 0 || h % H3_CANVAS_MULTIPLE != 0) { set_err(err, "canvas not 32-aligned"); return false; }
    out.aligned_width = w; out.aligned_height = h;
    H3TemporalConfig tc = sp.temporal_cfg.value_or(H3TemporalConfig{});
    H3LayoutConfig lc = sp.layout_cfg.value_or(H3LayoutConfig{});
    if (sp.sink_decouple) lc.sink_decouple = true;
    const std::string solver_low = lower_trim(sp.solver);
    if (solver_low != "euler" && solver_low != "abm32" && solver_low != "unipc") {
        set_err(err, "invalid solver '" + sp.solver + "' (expected euler|abm32|unipc)");
        return false;
    }
    if (!std::isfinite(sp.abm32_gamma) || sp.abm32_gamma <= 0.0f ||
        !std::isfinite(sp.pass2_abm32_gamma) || sp.pass2_abm32_gamma <= 0.0f) {
        set_err(err, "abm32_gamma and pass2_abm32_gamma must be finite and > 0");
        return false;
    }
    out.temporal = sp.mode == H3GenerationMode::H3Image ? H3TemporalShape{1, 1, 0} : calc_temporal(sp.length, tc);
    out.video_latent_shape = {1, 24, out.temporal.video_latent_t, h / 16, w / 16}; out.audio_latent_shape = {1, 32, 2, out.temporal.audio_latent_t};
    if (sp.steps <= 0 || sp.denoise <= 0.0f || sp.denoise > 1.0f || !build_h3_cfg_plan(sp.cfg, sp.negative_prompt, out.cfg_plan, err)) {
        if (err && err->empty()) set_err(err, "invalid steps/denoise");
        return false;
    }
    out.loras = sp.loras;
    bool lock_a = sp.mode == H3GenerationMode::H3Image ? true : sp.lock_audio;
    out.sample_cfg = {sp.steps, sp.denoise, sp.shift_v, sp.shift_a, sp.dense_steps, sp.spark_topk, lock_a, sp.reuse_kv};
    if (sp.mode == H3GenerationMode::FL2VA && sp.guides.empty()) { set_err(err, "FL2VA requires guides"); return false; }
    if (!sp.guides.empty() && !resolve_h3_keyframes_and_guides(out.temporal.video_latent_t, h / 16, w / 16, out.temporal.audio_latent_t, sp.guides, out.keyframes, lc, err)) return false;
    if (sp.mode == H3GenerationMode::Ref2VA && sp.ref_images.empty() && sp.ref_videos.empty() && sp.ref_audios.empty()) { set_err(err, "Ref2VA requires refs"); return false; }
    if (!resolve_h3_multimodal_refs(w, h, out.temporal.frame_count, sp.ref_image_size, sp.ref_images, sp.ref_videos, sp.ref_audios, out.ref_presentation, out.ref_blocks, true, err)) return false;
    int32_t np = static_cast<int32_t>(sp.ref_images.size()), nv = static_cast<int32_t>(sp.ref_videos.size()), na = static_cast<int32_t>(sp.ref_audios.size());
    for (const auto& v : sp.ref_videos) if (v.has_soundtrack) ++na;
    if (!validate_h3_multimodal_prompt_tags(sp.prompt, np, nv, na, err)) return false;
    std::array<int32_t, 3> vsh{out.temporal.video_latent_t, h / 16, w / 16};
    if (!build_h3_multimodal_packed_layout(sp.text_len, out.keyframes, out.ref_blocks, out.temporal.audio_latent_t, vsh, out.pos_layout, lc, err)) return false;
    if (out.cfg_plan.enabled) {
        H3MultimodalPackedLayout nl;
        if (!build_h3_multimodal_packed_layout(sp.neg_text_len, out.keyframes, out.ref_blocks, out.temporal.audio_latent_t, vsh, nl, lc, err)) return false;
        out.neg_layout = std::move(nl);
    }
    if (solver_low == "unipc") {
        H3UniPcScheduleConfig ucfg{};
        ucfg.steps = sp.steps;
        ucfg.denoise = sp.denoise;
        ucfg.shift_v = sp.shift_v;
        ucfg.shift_a = sp.shift_a;
        ucfg.gamma = sp.abm32_gamma;
        ucfg.lock_audio = lock_a;
        ucfg.use_pass2_curvature_grid = false;
        ucfg.use_curvature_grid_v2 = sp.curvature_grid_v2;
        ucfg.enable_unipc_3m = sp.unipc_3m;
        ucfg.max_order = sp.unipc_3m ? 3 : 2;
        ucfg.tvd_beta = sp.tvd_beta;
        if (sp.controlnet.enabled && sp.controlnet.strength > 0.0f &&
            sp.controlnet.end_percent > 0.0f && sp.controlnet.end_percent < 1.0f) {
            ucfg.knot_pin_b_values.push_back(1.0f - sp.controlnet.end_percent);
        }
        H3UniPcSchedule usched{};
        if (!build_unipc_schedule(ucfg, usched, err)) return false;
        out.sigmas_v = std::move(usched.sigmas_v);
    } else if (solver_low == "abm32") {
        H3Abm32ScheduleConfig acfg{};
        acfg.steps = sp.steps;
        acfg.denoise = sp.denoise;
        acfg.shift_v = sp.shift_v;
        acfg.shift_a = sp.shift_a;
        acfg.gamma = sp.abm32_gamma;
        acfg.lock_audio = lock_a;
        if (sp.controlnet.enabled && sp.controlnet.strength > 0.0f &&
            sp.controlnet.end_percent > 0.0f && sp.controlnet.end_percent < 1.0f) {
            acfg.knot_pin_b_values.push_back(1.0f - sp.controlnet.end_percent);
        }
        H3Abm32Schedule abm_sched{};
        if (!build_abm32_schedule(acfg, abm_sched, err)) return false;
        out.sigmas_v = std::move(abm_sched.sigmas_v);
    } else {
        out.sigmas_v = plan_sigmas(sp.steps, sp.denoise, sp.shift_v);
    }
    out.schedule = calc_sched(out.sigmas_v, sp.shift_v, sp.shift_a, lock_a, !out.keyframes.empty() || !out.ref_blocks.empty(), out.temporal.audio_latent_t > 0);
    out.sigmas_a = out.schedule.sigmas_a;
    if (sp.spark_layer_mask_reuse != 1 && sp.spark_layer_mask_reuse != 2) {
        set_err(err, "spark_layer_mask_reuse must be 1 or 2");
        return false;
    }
    out.spark_layer_mask_reuse = sp.spark_layer_mask_reuse;
    if (!build_spark_topk_schedule(
            sp.spark_topk_schedule,
            sp.steps,
            sp.dense_steps,
            sp.spark_topk,
            out.spark_topk_per_step,
            err)) {
        return false;
    }
    const size_t n_steps = out.sigmas_v.size() > 1 ? (out.sigmas_v.size() - 1) : 0;
    out.controlnet_active_steps.assign(n_steps, 0);
    if (sp.controlnet.enabled) {
        if (!std::isfinite(sp.controlnet.strength) || sp.controlnet.strength < 0.0f || sp.controlnet.strength > 10.0f) {
            set_err(err, "controlnet strength must be in [0.0, 10.0]");
            return false;
        }
        if (!std::isfinite(sp.controlnet.start_percent) || !std::isfinite(sp.controlnet.end_percent) ||
            sp.controlnet.start_percent < 0.0f || sp.controlnet.end_percent > 1.0f) {
            set_err(err, "bad controlnet range");
            return false;
        }
        if (!std::isfinite(sp.controlnet.pass2_strength) ||
            (sp.controlnet.pass2_strength >= 0.0f && sp.controlnet.pass2_strength > 2.0f)) {
            set_err(err, "pass2 controlnet strength must be in [0.0, 2.0]");
            return false;
        }
        if (!std::isfinite(sp.controlnet.pass2_start_percent) ||
            (sp.controlnet.pass2_start_percent >= 0.0f && sp.controlnet.pass2_start_percent > 1.0f)) {
            set_err(err, "bad pass2 controlnet start_percent");
            return false;
        }
        if (!std::isfinite(sp.controlnet.pass2_end_percent) ||
            (sp.controlnet.pass2_end_percent >= 0.0f && sp.controlnet.pass2_end_percent > 1.0f)) {
            set_err(err, "bad pass2 controlnet end_percent");
            return false;
        }
        if (sp.controlnet.pass2_enabled) {
            const float p2_strength = sp.controlnet.effective_pass2_strength();
            const float p2_start = sp.controlnet.effective_pass2_start_percent();
            const float p2_end = sp.controlnet.effective_pass2_end_percent();
            if (!std::isfinite(p2_strength) || p2_strength < 0.0f || p2_strength > 2.0f) {
                set_err(err, "pass2 controlnet strength must be in [0.0, 2.0]");
                return false;
            }
            if (!std::isfinite(p2_start) || !std::isfinite(p2_end) ||
                p2_start < 0.0f || p2_end > 1.0f || p2_start > p2_end) {
                set_err(err, "bad pass2 controlnet range");
                return false;
            }
        }
        const bool any_cn_active =
            (sp.controlnet.strength > 0.0f) ||
            (sp.twopass.enabled && sp.controlnet.pass2_enabled && sp.controlnet.effective_pass2_strength() > 0.0f);
        if (any_cn_active && !sp.controlnet.model_patch_path.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(sp.controlnet.model_patch_path, ec) && !ec) {
                H3FunControlNetSchema cn_schema{};
                if (!validate_h3_fun_controlnet_union20(sp.controlnet.model_patch_path, cn_schema, err)) {
                    return false;
                }
            }
        }
        if (sp.controlnet.strength == 0.0f) {
            if (sp.controlnet.start_percent > sp.controlnet.end_percent) {
                set_err(err, "bad controlnet range");
                return false;
            }
            out.controlnet_active = (sp.twopass.enabled && sp.controlnet.pass2_enabled && sp.controlnet.effective_pass2_strength() > 0.0f);
            out.controlnet_sigma_start = 0.0f;
            out.controlnet_sigma_end = 0.0f;
            out.controlnet_active_steps.assign(n_steps, 0);
        } else {
            if (sp.controlnet.start_percent >= sp.controlnet.end_percent) {
                set_err(err, "bad controlnet range");
                return false;
            }
            out.controlnet_active = true;
            out.controlnet_sigma_start = percent_to_h3_sigma(sp.controlnet.start_percent, sp.shift_v);
            out.controlnet_sigma_end = percent_to_h3_sigma(sp.controlnet.end_percent, sp.shift_v);
            out.controlnet_active_steps = compute_controlnet_active_steps(
                out.sigmas_v,
                sp.shift_v,
                sp.controlnet.start_percent,
                sp.controlnet.end_percent,
                sp.controlnet.strength);
        }
    }
    if (sp.twopass.enabled) { H3TwoPassPlan tp; if (!build_h3_twopass_plan(sp, out, tp, err)) return false; out.twopass_plan = std::move(tp); }
    return true;
}

} // namespace r9700::models::h3

#include "h3/h3_paths.hpp"
#include "app/h3_twopass_orchestrator.hpp"
#include "models/h3/h3_latent_relay.hpp"
#include "codecs/video_vae/ref_media_io.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace r9700::app {
namespace {

using namespace r9700::models::h3;

void set_err(std::string* err, std::string msg) {
    if (err != nullptr) *err = std::move(msg);
}

size_t numel_5d(const std::array<int64_t, 5>& s) {
    return static_cast<size_t>(std::max<int64_t>(0, s[0])) *
           static_cast<size_t>(std::max<int64_t>(0, s[1])) *
           static_cast<size_t>(std::max<int64_t>(0, s[2])) *
           static_cast<size_t>(std::max<int64_t>(0, s[3])) *
           static_cast<size_t>(std::max<int64_t>(0, s[4]));
}

size_t numel_4d(const std::array<int64_t, 4>& s) {
    return static_cast<size_t>(std::max<int64_t>(0, s[0])) *
           static_cast<size_t>(std::max<int64_t>(0, s[1])) *
           static_cast<size_t>(std::max<int64_t>(0, s[2])) *
           static_cast<size_t>(std::max<int64_t>(0, s[3]));
}

void fill_deterministic_noise(int64_t seed, uint64_t stream_tag, std::vector<float>& out, size_t n) {
    out.resize(n);
    std::mt19937_64 rng(static_cast<uint64_t>(seed) ^ (stream_tag * 0x9e3779b97f4a7c15ULL));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
}

int32_t map_pixel_frame_to_latent_idx(int32_t raw_pixel_idx, int32_t frame_count, int32_t video_latent_t) {
    int32_t p = raw_pixel_idx < 0 ? (frame_count + raw_pixel_idx) : raw_pixel_idx;
    p = std::clamp(p, 0, std::max<int32_t>(0, frame_count - 1));
    auto starts = latent_pixel_frame_starts(video_latent_t);
    int32_t best = 0;
    for (int32_t t = 0; t < static_cast<int32_t>(starts.size()); ++t) {
        if (starts[static_cast<size_t>(t)] <= p) best = t;
    }
    return std::clamp(best, 0, std::max<int32_t>(0, video_latent_t - 1));
}

void fit_audio_latent_length(const std::vector<float>& src, int32_t src_t, int32_t dst_t, std::vector<float>& dst) {
    dst.assign(static_cast<size_t>(32 * 2 * dst_t), 0.0f);
    int32_t copy_t = std::min(src_t, dst_t);
    if (copy_t <= 0 || src.size() < static_cast<size_t>(32 * 2 * src_t)) return;
    for (int32_t cs = 0; cs < 64; ++cs) {
        std::memcpy(dst.data() + static_cast<size_t>(cs * dst_t),
                    src.data() + static_cast<size_t>(cs * src_t),
                    static_cast<size_t>(copy_t) * sizeof(float));
    }
}

bool encode_video_media_helper(
    const std::string& path,
    int32_t tw,
    int32_t th,
    int32_t max_frames,
    bool single_img,
    const TwoPassBackendHooks& hooks,
    EncodedRefVideoPayload& out,
    std::string* err) {
    if (hooks.encode_ref_video_cpu) {
        return hooks.encode_ref_video_cpu(path, tw, th, max_frames, single_img, out, err);
    }
    if (hooks.cpu_video_encoder && hooks.cpu_video_encoder->is_loaded()) {
        std::vector<float> thwc, ncthw;
        int32_t ft = 0, fh = 0, fw = 0;
        if (!video_vae::load_video_frames_rgb_f32_ffmpeg(
                path, single_img ? 1.0 : 24.0, single_img ? 1 : max_frames, thwc, ft, fh, fw, err)) {
            return false;
        }
        if (!video_vae::pack_thwc_01_to_ncthw_neg1_1(thwc.data(), ft, fh, fw, ncthw, err)) return false;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        if (!hooks.cpu_video_encoder->encode_video_f32(ncthw.data(), ft, fh, fw, out.video_latent, oc, ot, oh, ow, 4, err)) {
            return false;
        }
        out.video_shape = {1, oc, ot, oh, ow};
        out.has_audio = false;
        return true;
    }
    int32_t vt = single_img ? 1 : temporal_shape(max_frames).video_latent_t;
    int32_t lh = std::max<int32_t>(1, th / 16), lw = std::max<int32_t>(1, tw / 16);
    out.video_shape = {1, 24, vt, lh, lw};
    fill_deterministic_noise(static_cast<int64_t>(std::hash<std::string>{}(path)), 0xA1u, out.video_latent, numel_5d(out.video_shape));
    out.has_audio = false;
    return true;
}

bool encode_audio_media_helper(
    const std::string& path,
    int32_t target_at,
    const TwoPassBackendHooks& hooks,
    EncodedRefAudioPayload& out,
    std::string* err) {
    if (hooks.encode_ref_audio_cpu) return hooks.encode_ref_audio_cpu(path, target_at, out, err);
    if (hooks.cpu_audio_encoder && hooks.cpu_audio_encoder->is_loaded()) {
        std::vector<float> pcm;
        int32_t n_samp = 0;
        if (!audio_vae::load_audio_stereo_f32_ffmpeg(path, 32000, pcm, n_samp, err)) return false;
        int32_t oc = 0, os = 0, ot = 0;
        if (!hooks.cpu_audio_encoder->encode_f32(pcm.data(), n_samp, out.audio_latent, oc, os, ot, 4, err)) return false;
        out.audio_shape = {1, oc, os, ot};
        return true;
    }
    int32_t at = std::max<int32_t>(1, target_at);
    out.audio_shape = {1, 32, 2, at};
    fill_deterministic_noise(static_cast<int64_t>(std::hash<std::string>{}(path)), 0xB2u, out.audio_latent, numel_4d(out.audio_shape));
    return true;
}

bool prepare_stage_a_multimodal_and_guides(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    StageACondArtifacts& cond,
    std::string* err) {
    const auto& req = plan.request;
    const auto& val = plan.validated;
    const int32_t vt = val.temporal.video_latent_t;
    const int32_t lh = static_cast<int32_t>(val.video_latent_shape[3]);
    const int32_t lw = static_cast<int32_t>(val.video_latent_shape[4]);
    const int32_t at = val.temporal.audio_latent_t;

    std::vector<std::pair<std::array<int64_t, 5>, std::vector<float>>> pic_latents;
    for (size_t i = 0; i < req.ref_images.size(); ++i) {
        int32_t src_w = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_width;
        int32_t src_h = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_height;
        std::error_code fs_ec;
        if (std::filesystem::exists(req.ref_images[i], fs_ec)) {
            int32_t pw = 0, ph = 0;
            if (video_vae::probe_image_dimensions_ffprobe(req.ref_images[i], pw, ph, nullptr) && pw > 0 && ph > 0) {
                if (req.ref_image_size_px <= 0) {
                    src_w = pw;
                    src_h = ph;
                } else {
                    const double scale = static_cast<double>(req.ref_image_size_px) / static_cast<double>(std::max(pw, ph));
                    src_w = std::max<int32_t>(1, static_cast<int32_t>(std::llround(pw * scale)));
                    src_h = std::max<int32_t>(1, static_cast<int32_t>(std::llround(ph * scale)));
                }
            }
        }
        auto [rw, rh] = compute_h3_ref_image_size(
            src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(req.ref_images[i], rw, rh, 1, true, hooks, p, err)) return false;
        pic_latents.emplace_back(p.video_shape, std::move(p.video_latent));
    }
    std::vector<std::pair<std::pair<std::array<int64_t, 4>, std::vector<float>>,
                          std::pair<std::array<int64_t, 5>, std::vector<float>>>> av_latents;
    for (const auto& rv : req.ref_videos) {
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(rv.path, val.aligned_width, val.aligned_height, val.temporal.frame_count, false, hooks, p, err)) {
            return false;
        }
        if (!p.has_audio) {
            p.audio_shape = {1, 32, 2, 0};
            p.audio_latent.clear();
        }
        av_latents.push_back({{p.audio_shape, std::move(p.audio_latent)}, {p.video_shape, std::move(p.video_latent)}});
    }
    std::vector<std::pair<std::array<int64_t, 4>, std::vector<float>>> aud_latents;
    for (const auto& ra : req.ref_audios) {
        EncodedRefAudioPayload p{};
        if (!encode_audio_media_helper(ra.path, at, hooks, p, err)) return false;
        if (val.sample_cfg.lock_audio && cond.locked_ref_audio_latent.empty() && at > 0) {
            fit_audio_latent_length(p.audio_latent, static_cast<int32_t>(p.audio_shape[3]), at, cond.locked_ref_audio_latent);
            cond.locked_ref_audio_shape = {1, 32, 2, at};
        }
        aud_latents.emplace_back(p.audio_shape, std::move(p.audio_latent));
    }
    if (!pic_latents.empty() || !av_latents.empty() || !aud_latents.empty()) {
        if (!MultimodalCondPacker::pack_encoded_latents(pic_latents, av_latents, aud_latents, cond.mm_bundle, {1, 2, 2}, err)) {
            return false;
        }
    }

    auto add_vid_guide = [&](int32_t raw_frame_idx, const std::string& path, float strength) -> bool {
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(path, val.aligned_width, val.aligned_height, 1, true, hooks, p, err)) return false;
        int32_t lat_idx = map_pixel_frame_to_latent_idx(raw_frame_idx, val.temporal.frame_count, vt);
        int32_t g_frames = static_cast<int32_t>(p.video_shape[2]);
        if (static_cast<int32_t>(p.video_shape[3]) != lh || static_cast<int32_t>(p.video_shape[4]) != lw) {
            set_err(err, "encoded guide latent spatial shape mismatch");
            return false;
        }
        cond.resolved_video_guides.push_back({lat_idx, g_frames, strength, std::move(p.video_latent)});
        return true;
    };
    if (!req.first_frame_path.empty() && !add_vid_guide(0, req.first_frame_path, 1.0f)) return false;
    if (!req.last_frame_path.empty() && !add_vid_guide(-1, req.last_frame_path, 1.0f)) return false;
    for (const auto& g : req.guides) {
        if (!add_vid_guide(g.frame_idx, g.media_path, g.strength)) return false;
    }
    cond.text_tokens = std::max<int32_t>(1, req.text_len);
    cond.neg_text_tokens = val.cfg_plan.enabled ? std::max<int32_t>(1, req.neg_text_len) : 0;
    return true;
}

struct StageVmmScopeGuard {
    size_t stage_idx;
    const TwoPassBackendHooks& hooks;
    TwoPassExecutionResult& res;

    ~StageVmmScopeGuard() {
        if (stage_idx >= res.stage_metrics.size()) return;
        auto& m = res.stage_metrics[stage_idx];
        if (!m.vmm_released) {
            uint64_t delta = 0;
            std::string ignore_err;
            if (hooks.release_stage_vmm) {
                (void)hooks.release_stage_vmm(m.stage_id, m.stage_code, &delta, &ignore_err);
            }
            m.vmm_released = true;
            m.post_free_delta_mib = delta;
            res.vmm_release_order.push_back(m.stage_code);
            res.max_post_free_delta_mib = std::max(res.max_post_free_delta_mib, delta);
        }
    }
};

void pack_twopass_latent_bundle(
    const FullModeExecutionPlan& plan,
    const StageACondArtifacts& cond,
    const std::vector<float>& b1_video,
    const std::vector<float>& b1_audio,
    H3TwoPassLatentBundle& out_bundle) {
    out_bundle = H3TwoPassLatentBundle{};
    const auto& req = plan.request;
    const auto& val = plan.validated;
    auto& m = out_bundle.meta;
    m.format_version = "h3_twopass_latent_v1";
    m.mode = to_string(val.mode);
    m.width = val.aligned_width;
    m.height = val.aligned_height;
    m.frames = val.temporal.frame_count;
    m.seed = req.seed;
    m.steps = val.sample_cfg.steps;
    m.dense_steps = val.sample_cfg.dense_steps;
    m.denoise = val.sample_cfg.denoise;
    m.cfg = val.cfg_plan.cfg_scale;
    m.shift_v = val.sample_cfg.shift_v;
    m.shift_a = val.sample_cfg.shift_a;
    m.spark_topk = val.sample_cfg.spark_topk;
    m.lock_audio = val.sample_cfg.lock_audio;
    m.prompt = req.prompt;
    m.negative_prompt = req.negative_prompt;
    m.prompt_cache_key = cond.prompt_cache_key;
    m.neg_prompt_cache_key = cond.neg_prompt_cache_key;
    m.text_tokens = cond.text_tokens;
    m.text_dim = cond.text_dim;
    m.neg_text_tokens = cond.neg_text_tokens;
    m.neg_text_dim = cond.neg_text_dim;
    m.b1_video_shape = val.video_latent_shape;
    m.b1_audio_shape = val.audio_latent_shape;
    m.mm_canonical_tag_prefix = cond.mm_bundle.canonical_tag_prefix;

    m.mm_video_metas.reserve(cond.mm_bundle.video_metas.size());
    for (const auto& vm : cond.mm_bundle.video_metas) {
        H3TwoPassPackedVideoMeta pm{};
        pm.key = vm.key;
        pm.prompt_tag = vm.prompt_tag;
        pm.comfy_kind = static_cast<int32_t>(vm.comfy_kind);
        pm.segment_kind = static_cast<int32_t>(vm.segment_kind);
        pm.shape = vm.shape;
        pm.offset = vm.offset;
        pm.numel = vm.numel;
        pm.token_len = vm.token_len;
        m.mm_video_metas.push_back(std::move(pm));
    }
    m.mm_audio_metas.reserve(cond.mm_bundle.audio_metas.size());
    for (const auto& am : cond.mm_bundle.audio_metas) {
        H3TwoPassPackedAudioMeta pm{};
        pm.key = am.key;
        pm.prompt_tag = am.prompt_tag;
        pm.comfy_kind = static_cast<int32_t>(am.comfy_kind);
        pm.segment_kind = static_cast<int32_t>(am.segment_kind);
        pm.shape = am.shape;
        pm.offset = am.offset;
        pm.numel = am.numel;
        pm.token_len = am.token_len;
        m.mm_audio_metas.push_back(std::move(pm));
    }
    m.mm_ordered_items.reserve(cond.mm_bundle.ordered_items.size());
    for (const auto& oi : cond.mm_bundle.ordered_items) {
        H3TwoPassOrderedItem po{};
        po.comfy_kind = static_cast<int32_t>(oi.comfy_kind);
        po.segment_kind = static_cast<int32_t>(oi.segment_kind);
        po.cond_video_index = oi.cond_video_index;
        po.cond_audio_index = oi.cond_audio_index;
        po.token_len = oi.token_len;
        po.tag = oi.tag;
        m.mm_ordered_items.push_back(std::move(po));
    }

    out_bundle.b1_video_latent = b1_video;
    out_bundle.b1_audio_latent = b1_audio;
    out_bundle.text_embed = cond.text_embed;
    out_bundle.neg_text_embed = cond.neg_text_embed;
    out_bundle.text_embed_bf16 = cond.text_embed_bf16;
    out_bundle.text_token_tags = cond.text_token_tags;
    out_bundle.neg_text_embed_bf16 = cond.neg_text_embed_bf16;
    out_bundle.neg_text_token_tags = cond.neg_text_token_tags;
    out_bundle.mm_cond_videos_flat = cond.mm_bundle.cond_videos_flat;
    out_bundle.mm_cond_audios_flat = cond.mm_bundle.cond_audios_flat;
    out_bundle.locked_ref_audio_shape = cond.locked_ref_audio_shape;
    out_bundle.locked_ref_audio_latent = cond.locked_ref_audio_latent;

    out_bundle.resolved_video_guides.reserve(cond.resolved_video_guides.size());
    for (const auto& g : cond.resolved_video_guides) {
        H3TwoPassVideoGuide pg{};
        pg.frame_idx = g.frame_idx;
        pg.num_frames = g.num_frames;
        pg.strength = g.strength;
        pg.clean_latent = g.clean_latent;
        out_bundle.resolved_video_guides.push_back(std::move(pg));
    }
    out_bundle.resolved_audio_guides.reserve(cond.resolved_audio_guides.size());
    for (const auto& g : cond.resolved_audio_guides) {
        H3TwoPassAudioGuide pg{};
        pg.start_frame = g.start_frame;
        pg.num_frames = g.num_frames;
        pg.strength = g.strength;
        pg.clean_latent = g.clean_latent;
        out_bundle.resolved_audio_guides.push_back(std::move(pg));
    }
    out_bundle.encoded_keyframes.reserve(cond.encoded_keyframes.size());
    for (const auto& kf : cond.encoded_keyframes) {
        H3TwoPassResolvedKeyframe pk{};
        pk.raw_frame_idx = kf.raw_frame_idx;
        pk.resolved_frame_index = kf.resolved_frame_index;
        pk.timeline_offset_t = kf.timeline_offset_t;
        pk.crop_mode = static_cast<uint8_t>(kf.crop_mode);
        pk.has_video = kf.has_video;
        pk.guide_pixel_frames = kf.guide_pixel_frames;
        pk.video_latent_t = kf.video_latent_t;
        pk.video_latent_h = kf.video_latent_h;
        pk.video_latent_w = kf.video_latent_w;
        pk.video_latent = kf.video_latent;
        pk.has_audio = kf.has_audio;
        pk.max_audio_latent_t = kf.max_audio_latent_t;
        pk.cropped_audio_latent_t = kf.cropped_audio_latent_t;
        pk.audio_latent = kf.audio_latent;
        out_bundle.encoded_keyframes.push_back(std::move(pk));
    }
    out_bundle.has_control_latent = cond.has_control_latent;
    out_bundle.control_latent_shape = cond.control_latent_shape;
    out_bundle.control_latent = cond.control_latent;
    out_bundle.has_stage2_control_latent = cond.has_stage2_control_latent;
    out_bundle.stage2_control_latent_shape = cond.stage2_control_latent_shape;
    out_bundle.stage2_control_latent = cond.stage2_control_latent;
}

void unpack_twopass_latent_bundle(
    const H3TwoPassLatentBundle& bundle,
    StageACondArtifacts& out_cond,
    std::vector<float>& out_b1_video,
    std::vector<float>& out_b1_audio) {
    out_cond = StageACondArtifacts{};
    const auto& m = bundle.meta;
    out_cond.text_tokens = m.text_tokens;
    out_cond.text_dim = m.text_dim;
    out_cond.neg_text_tokens = m.neg_text_tokens;
    out_cond.neg_text_dim = m.neg_text_dim;
    out_cond.prompt_cache_key = m.prompt_cache_key;
    out_cond.neg_prompt_cache_key = m.neg_prompt_cache_key;
    out_cond.text_embed = bundle.text_embed;
    out_cond.neg_text_embed = bundle.neg_text_embed;
    out_cond.text_embed_bf16 = bundle.text_embed_bf16;
    out_cond.text_token_tags = bundle.text_token_tags;
    out_cond.neg_text_embed_bf16 = bundle.neg_text_embed_bf16;
    out_cond.neg_text_token_tags = bundle.neg_text_token_tags;

    out_cond.mm_bundle.cond_videos_flat = bundle.mm_cond_videos_flat;
    out_cond.mm_bundle.cond_audios_flat = bundle.mm_cond_audios_flat;
    out_cond.mm_bundle.canonical_tag_prefix = m.mm_canonical_tag_prefix;
    out_cond.mm_bundle.video_metas.reserve(m.mm_video_metas.size());
    for (const auto& pm : m.mm_video_metas) {
        PackedCondVideoMeta vm{};
        vm.key = pm.key;
        vm.prompt_tag = pm.prompt_tag;
        vm.comfy_kind = static_cast<H3ComfySegmentKind>(pm.comfy_kind);
        vm.segment_kind = static_cast<H3SegmentKind>(pm.segment_kind);
        vm.shape = pm.shape;
        vm.offset = pm.offset;
        vm.numel = pm.numel;
        vm.token_len = pm.token_len;
        out_cond.mm_bundle.video_metas.push_back(std::move(vm));
    }
    out_cond.mm_bundle.audio_metas.reserve(m.mm_audio_metas.size());
    for (const auto& pm : m.mm_audio_metas) {
        PackedCondAudioMeta am{};
        am.key = pm.key;
        am.prompt_tag = pm.prompt_tag;
        am.comfy_kind = static_cast<H3ComfySegmentKind>(pm.comfy_kind);
        am.segment_kind = static_cast<H3SegmentKind>(pm.segment_kind);
        am.shape = pm.shape;
        am.offset = pm.offset;
        am.numel = pm.numel;
        am.token_len = pm.token_len;
        out_cond.mm_bundle.audio_metas.push_back(std::move(am));
    }
    out_cond.mm_bundle.ordered_items.reserve(m.mm_ordered_items.size());
    for (const auto& po : m.mm_ordered_items) {
        MultimodalOrderedItem oi{};
        oi.comfy_kind = static_cast<H3ComfySegmentKind>(po.comfy_kind);
        oi.segment_kind = static_cast<H3SegmentKind>(po.segment_kind);
        oi.cond_video_index = po.cond_video_index;
        oi.cond_audio_index = po.cond_audio_index;
        oi.token_len = po.token_len;
        oi.tag = po.tag;
        out_cond.mm_bundle.ordered_items.push_back(std::move(oi));
    }

    out_cond.locked_ref_audio_shape = bundle.locked_ref_audio_shape;
    out_cond.locked_ref_audio_latent = bundle.locked_ref_audio_latent;
    out_cond.resolved_video_guides.reserve(bundle.resolved_video_guides.size());
    for (const auto& pg : bundle.resolved_video_guides) {
        VideoGuideSpec g{};
        g.frame_idx = pg.frame_idx;
        g.num_frames = pg.num_frames;
        g.strength = pg.strength;
        g.clean_latent = pg.clean_latent;
        out_cond.resolved_video_guides.push_back(std::move(g));
    }
    out_cond.resolved_audio_guides.reserve(bundle.resolved_audio_guides.size());
    for (const auto& pg : bundle.resolved_audio_guides) {
        AudioGuideSpec g{};
        g.start_frame = pg.start_frame;
        g.num_frames = pg.num_frames;
        g.strength = pg.strength;
        g.clean_latent = pg.clean_latent;
        out_cond.resolved_audio_guides.push_back(std::move(g));
    }
    out_cond.encoded_keyframes.reserve(bundle.encoded_keyframes.size());
    for (const auto& pk : bundle.encoded_keyframes) {
        H3ResolvedKeyframe kf{};
        kf.raw_frame_idx = pk.raw_frame_idx;
        kf.resolved_frame_index = pk.resolved_frame_index;
        kf.timeline_offset_t = pk.timeline_offset_t;
        kf.crop_mode = static_cast<H3ResizeCropMode>(pk.crop_mode);
        kf.has_video = pk.has_video;
        kf.guide_pixel_frames = pk.guide_pixel_frames;
        kf.video_latent_t = pk.video_latent_t;
        kf.video_latent_h = pk.video_latent_h;
        kf.video_latent_w = pk.video_latent_w;
        kf.video_latent = pk.video_latent;
        kf.has_audio = pk.has_audio;
        kf.max_audio_latent_t = pk.max_audio_latent_t;
        kf.cropped_audio_latent_t = pk.cropped_audio_latent_t;
        kf.audio_latent = pk.audio_latent;
        out_cond.encoded_keyframes.push_back(std::move(kf));
    }
    out_cond.has_control_latent = bundle.has_control_latent;
    out_cond.control_latent_shape = bundle.control_latent_shape;
    out_cond.control_latent = bundle.control_latent;
    out_cond.has_stage2_control_latent = bundle.has_stage2_control_latent;
    out_cond.stage2_control_latent_shape = bundle.stage2_control_latent_shape;
    out_cond.stage2_control_latent = bundle.stage2_control_latent;

    out_b1_video = bundle.b1_video_latent;
    out_b1_audio = bundle.b1_audio_latent;
}

struct Sha256Hasher {
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t blen = 0;
    uint64_t total_bits = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    }

    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(n) * 8ULL;
        while (n > 0) {
            const size_t take = std::min(n, 64 - blen);
            std::memcpy(buf + blen, p, take);
            blen += take; p += take; n -= take;
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }
    void update_str(const std::string& str) {
        const uint64_t len = static_cast<uint64_t>(str.size());
        update(&len, sizeof(len));
        if (!str.empty()) update(str.data(), str.size());
    }
    std::string final_hex() {
        uint8_t pad = 0x80;
        const uint64_t bits = total_bits;
        update(&pad, 1);
        uint8_t z = 0;
        while (blen != 56) update(&z, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xffu);
        update(be, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", s[i]);
        return std::string(out, 64);
    }
};

void hash_file_fingerprint(Sha256Hasher& h, const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    const std::filesystem::path abs_p = std::filesystem::weakly_canonical(p, ec);
    h.update_str(ec ? path : abs_p.string());
    if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
        const uint64_t absent = 0;
        h.update(&absent, sizeof(absent));
        return;
    }
    const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(p, ec));
    h.update(&fsz, sizeof(fsz));
    const auto mt = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
    const int64_t mt_i64 = static_cast<int64_t>(mt);
    h.update(&mt_i64, sizeof(mt_i64));
    // Hash head + tail content (up to 64 KiB each) for content sensitivity even on same mtime/size.
    std::ifstream ifs(p, std::ios::binary);
    if (ifs.is_open()) {
        std::vector<char> chunk(std::min<uint64_t>(fsz, 65536ULL));
        if (!chunk.empty() && ifs.read(chunk.data(), static_cast<std::streamsize>(chunk.size()))) {
            h.update(chunk.data(), chunk.size());
        }
        if (fsz > 65536ULL) {
            const uint64_t tail_sz = std::min<uint64_t>(fsz - 65536ULL, 65536ULL);
            chunk.resize(static_cast<size_t>(tail_sz));
            ifs.seekg(static_cast<std::streamoff>(fsz - tail_sz), std::ios::beg);
            if (ifs.read(chunk.data(), static_cast<std::streamsize>(tail_sz))) {
                h.update(chunk.data(), chunk.size());
            }
        }
    }
}

} // namespace

bool run_cpu_euler_dit_pass(
    const DitPassInvokeContext& ctx,
    const models::h3::DualPassVelocityCallback& velocity_fn,
    DitPassResult& out_res,
    std::string* err) {
    if (!velocity_fn) {
        set_err(err, "velocity_fn is empty");
        return false;
    }
    std::vector<float> v_noise, a_noise;
    fill_deterministic_noise(ctx.seed, static_cast<uint64_t>(ctx.pass_index * 17 + 1), v_noise, ctx.video_numel);
    fill_deterministic_noise(ctx.seed, static_cast<uint64_t>(ctx.pass_index * 17 + 2), a_noise, ctx.audio_numel);
    out_res.video_latent.assign(ctx.video_numel, 0.0f);
    out_res.audio_latent.assign(ctx.audio_numel, 0.0f);
    out_res.cond_evals = 0;
    out_res.uncond_evals = 0;
    out_res.model_evals = 0;

    auto counted_fn = [&](const H3DualPassStepPlan& step, bool is_uncond, const float* vx, const float* ax,
                          float* out_vv, float* out_va, std::string* cb_err) -> bool {
        if (is_uncond) ++out_res.uncond_evals;
        else ++out_res.cond_evals;
        return velocity_fn(step, is_uncond, vx, ax, out_vv, out_va, cb_err);
    };
    return H3DualPassScheduler::run_euler_loop(
        ctx.schedule_cfg,
        v_noise.data(), ctx.video_init, out_res.video_latent.data(), ctx.video_numel,
        a_noise.data(), ctx.audio_init, out_res.audio_latent.data(), ctx.audio_numel,
        counted_fn, ctx.reinject_engine, &out_res.model_evals, err);
}

bool execute_parity_pipeline(
    const ParityCliRequest& request,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err) {
    FullModeExecutionPlan plan{};
    if (!build_full_mode_execution_plan(request, plan, err)) return false;
    return execute_parity_pipeline_plan(plan, hooks, out_result, err);
}

bool execute_parity_pipeline_plan(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err) {
    out_result = TwoPassExecutionResult{};
    out_result.plan = plan;
    out_result.is_twopass = plan.is_twopass;
    for (const auto& s : plan.stages) {
        out_result.stage_metrics.push_back({s.stage_id, s.stage_code, s.stage_name, false, false, 0, 0.0, 0});
    }
    if (!hooks.run_dit_pass) {
        set_err(err, "TwoPassBackendHooks::run_dit_pass is required");
        return false;
    }
    if (plan.is_twopass && !hooks.run_upscaler_3d) {
        set_err(err, "TwoPassBackendHooks::run_upscaler_3d is required for twopass");
        return false;
    }
    if (!hooks.run_vae_mux) {
        set_err(err, "TwoPassBackendHooks::run_vae_mux is required");
        return false;
    }

    auto finish_stage = [&](size_t idx, double elapsed_ms, int32_t evals) -> bool {
        auto& m = out_result.stage_metrics[idx];
        m.executed = true;
        m.elapsed_ms = elapsed_ms;
        m.model_evals = evals;
        out_result.stage_order.push_back(m.stage_code);
        uint64_t delta = 0;
        if (hooks.release_stage_vmm && !hooks.release_stage_vmm(m.stage_id, m.stage_code, &delta, err)) {
            m.vmm_released = true;
            m.post_free_delta_mib = delta;
            out_result.vmm_release_order.push_back(m.stage_code);
            out_result.max_post_free_delta_mib = std::max(out_result.max_post_free_delta_mib, delta);
            return false;
        }
        m.vmm_released = true;
        m.post_free_delta_mib = delta;
        out_result.vmm_release_order.push_back(m.stage_code);
        out_result.max_post_free_delta_mib = std::max(out_result.max_post_free_delta_mib, delta);
        if (delta > hooks.max_allowed_post_free_delta_mib) {
            set_err(err, "VMM post-free residual gate exceeded after stage " + m.stage_code +
                         ": delta=" + std::to_string(delta) + " MiB > " +
                         std::to_string(hooks.max_allowed_post_free_delta_mib));
            return false;
        }
        return true;
    };

    const auto& val = plan.validated;
    const size_t b1_v_numel = numel_5d(val.video_latent_shape);
    const size_t a_numel = numel_4d(val.audio_latent_shape);
    const bool from_latent = !plan.request.from_latent_path.empty();

    const float* b1_d_video_latent = nullptr;
    const float* final_d_video_latent = nullptr;

    if (from_latent) {
        if (!plan.is_twopass || !val.twopass_plan.has_value()) {
            set_err(err, "--from-latent requires a two-pass execution plan (Stage C -> B2 -> D)");
            return false;
        }
        H3TwoPassLatentBundle bundle{};
        if (!H3CondIO::load_twopass_latent_bundle(plan.request.from_latent_path, bundle, err)) {
            return false;
        }
        const auto& got_vsh = bundle.meta.b1_video_shape;
        const auto& exp_vsh = val.video_latent_shape;
        if (got_vsh[0] != exp_vsh[0] || got_vsh[1] != exp_vsh[1] ||
            got_vsh[2] != exp_vsh[2] || got_vsh[3] != exp_vsh[3] ||
            got_vsh[4] != exp_vsh[4]) {
            std::ostringstream oss;
            oss << "--from-latent b1_video_shape [" << got_vsh[0] << "," << got_vsh[1] << ","
                << got_vsh[2] << "," << got_vsh[3] << "," << got_vsh[4]
                << "] mismatches planned Stage B1 shape [" << exp_vsh[0] << ","
                << exp_vsh[1] << "," << exp_vsh[2] << "," << exp_vsh[3] << "," << exp_vsh[4] << "]";
            set_err(err, oss.str());
            return false;
        }
        if (bundle.b1_video_latent.size() != b1_v_numel) {
            set_err(err, "--from-latent b1_video_latent size mismatch vs planned Stage B1 shape");
            return false;
        }
        if (a_numel > 0) {
            const auto& got_ash = bundle.meta.b1_audio_shape;
            const auto& exp_ash = val.audio_latent_shape;
            if (got_ash[0] != exp_ash[0] || got_ash[1] != exp_ash[1] ||
                got_ash[2] != exp_ash[2] || got_ash[3] != exp_ash[3]) {
                std::ostringstream oss;
                oss << "--from-latent b1_audio_shape [" << got_ash[0] << "," << got_ash[1] << ","
                    << got_ash[2] << "," << got_ash[3]
                    << "] mismatches planned Stage B1 audio shape [" << exp_ash[0] << ","
                    << exp_ash[1] << "," << exp_ash[2] << "," << exp_ash[3] << "]";
                set_err(err, oss.str());
                return false;
            }
            if (bundle.b1_audio_latent.size() != a_numel) {
                set_err(err, "--from-latent b1_audio_latent size mismatch vs planned Stage B1 audio shape");
                return false;
            }
        }
        unpack_twopass_latent_bundle(bundle, out_result.stage_a, out_result.b1_video_latent, out_result.b1_audio_latent);
        out_result.loaded_from_latent = true;
        if (val.controlnet_active && plan.request.pass2_controlnet &&
            !out_result.stage_a.has_stage2_control_latent && val.twopass_plan.has_value()) {
            const auto& s2_steps = val.twopass_plan->stage2_controlnet_active_steps;
            const bool s2_has_active = std::any_of(
                s2_steps.begin(), s2_steps.end(), [](uint8_t x) { return x != 0u; });
            if (s2_has_active && hooks.prepare_stage2_control_latent) {
                if (!hooks.prepare_stage2_control_latent(plan, out_result.stage_a, err)) {
                    return false;
                }
            }
        }
    } else {
        // Stage A: Condition & Reference Encoding
        {
            StageVmmScopeGuard vmm_guard{0, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            if (!prepare_stage_a_multimodal_and_guides(plan, hooks, out_result.stage_a, err)) return false;
            if (hooks.run_stage_a && !hooks.run_stage_a(plan, out_result.stage_a, err)) return false;
            const double dt_a = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(0, dt_a, 0)) return false;
        }

        // Stage B1: Pass-1 DiT Sampling
        {
            StageVmmScopeGuard vmm_guard{1, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            KeyframeReinjectEngine reinject_b1;
            bool use_reinject_b1 = false;
            if (!out_result.stage_a.resolved_video_guides.empty()) {
                if (!reinject_b1.configure_video(24, val.temporal.video_latent_t,
                        static_cast<int32_t>(val.video_latent_shape[3]), static_cast<int32_t>(val.video_latent_shape[4]),
                        out_result.stage_a.resolved_video_guides, err)) {
                    return false;
                }
                use_reinject_b1 = true;
            }
            const float* b1_audio_init = nullptr;
            if (val.sample_cfg.lock_audio && a_numel > 0) {
                if (out_result.stage_a.locked_ref_audio_latent.size() != a_numel) {
                    out_result.stage_a.locked_ref_audio_latent.assign(a_numel, 0.0f);
                }
                b1_audio_init = out_result.stage_a.locked_ref_audio_latent.data();
                if (!reinject_b1.configure_audio(32, 2, val.temporal.audio_latent_t, true, b1_audio_init, {}, err)) {
                    return false;
                }
                use_reinject_b1 = true;
            }
            H3DualPassScheduleConfig b1_sc{
                val.sample_cfg.steps, val.sample_cfg.denoise, val.cfg_plan.cfg_scale,
                val.sample_cfg.shift_v, val.sample_cfg.shift_a, val.sample_cfg.dense_steps,
                val.sample_cfg.spark_topk, val.sample_cfg.lock_audio, val.sample_cfg.reuse_kv};
            const bool b1_req_unipc_3m = plan.request.unipc_3m || (plan.request.solver == "unipc3m");
            b1_sc.use_abm32 = (plan.request.solver == "abm32");
            b1_sc.use_unipc = (plan.request.solver == "unipc") || b1_req_unipc_3m;
            b1_sc.use_unipc_3m = b1_req_unipc_3m;
            b1_sc.unipc_max_order = b1_req_unipc_3m ? 3 : 2;
            b1_sc.use_pass2_curvature_grid = false;
            b1_sc.use_curvature_grid_v2 = plan.request.curvature_grid_v2;
            b1_sc.tvd_beta = plan.request.tvd_beta;
            b1_sc.cfg_cache = plan.request.cfg_cache;
            b1_sc.dc_fbcache = plan.request.dc_fbcache;
            const bool b1_cn_active = val.controlnet_active && plan.request.control_strength > 0.0f;
            b1_sc.taylorseer = plan.request.taylorseer && !b1_cn_active;
            b1_sc.cn_cache_stride = plan.request.cn_cache_stride;
            b1_sc.cn_share_spark_mask = plan.request.cn_share_spark_mask;
            b1_sc.image_fast_prefix_kv = plan.request.image_fast;
            b1_sc.abm32_gamma = plan.request.abm32_gamma;
            b1_sc.abm32_max_order = 3;
            if ((b1_sc.use_abm32 || b1_sc.use_unipc) && val.controlnet_active &&
                plan.request.control_strength > 0.0f &&
                plan.request.control_end > 0.0f && plan.request.control_end < 1.0f) {
                b1_sc.abm32_knot_pin_b.push_back(1.0f - plan.request.control_end);
            }
            H3DualPassScheduleTable b1_tbl{};
            if (!H3DualPassScheduler::build_schedule(b1_sc, b1_tbl, err)) return false;
            DitPassInvokeContext b1_ctx{
                1, "B1", val.aligned_width, val.aligned_height, val.temporal.frame_count, plan.request.seed,
                val.video_latent_shape, val.audio_latent_shape, b1_sc, std::move(b1_tbl), val.loras, false,
                &out_result.stage_a, use_reinject_b1 ? &reinject_b1 : nullptr, nullptr, b1_v_numel, b1_audio_init, a_numel};
            DitPassResult b1_res{};
            if (!hooks.run_dit_pass(plan, b1_ctx, b1_res, err)) return false;
            const bool b1_has_dev = (b1_res.device_relay_valid && b1_res.d_video_latent != nullptr);
            const bool b1_need_host = !plan.request.save_latent_path.empty() || !b1_has_dev;
            if ((b1_need_host && b1_res.video_latent.size() != b1_v_numel) ||
                (!b1_res.video_latent.empty() && b1_res.video_latent.size() != b1_v_numel) ||
                b1_res.audio_latent.size() != a_numel) {
                set_err(err, "Stage B1 output latent size mismatch");
                return false;
            }
            b1_d_video_latent = b1_has_dev ? b1_res.d_video_latent : nullptr;
            final_d_video_latent = b1_d_video_latent;
            out_result.b1_video_latent = std::move(b1_res.video_latent);
            out_result.b1_audio_latent = std::move(b1_res.audio_latent);
            out_result.b1_model_evals = b1_res.model_evals;
            const double dt_b1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(1, dt_b1, out_result.b1_model_evals)) return false;
        }

        if (!plan.request.save_latent_path.empty()) {
            const std::string save_path = resolve_save_latent_output_path(plan.request);
            const bool is_v2_latent = (save_path.size() >= 7 && save_path.compare(save_path.size() - 7, 7, ".latent") == 0);
            if (!is_v2_latent) {
                H3TwoPassLatentBundle bundle{};
                pack_twopass_latent_bundle(plan, out_result.stage_a, out_result.b1_video_latent, out_result.b1_audio_latent, bundle);
                if (!H3CondIO::save_twopass_latent_bundle(save_path, bundle, err)) {
                    return false;
                }
                out_result.saved_latent_path = save_path;
            }
        }
    }

    const std::vector<float>* final_video = &out_result.b1_video_latent;
    const std::vector<float>* final_audio = &out_result.b1_audio_latent;
    std::array<int64_t, 5> final_v_shape = val.video_latent_shape;
    int32_t final_w = val.aligned_width, final_h = val.aligned_height;

    if (plan.is_twopass) {
        const auto& tp = *val.twopass_plan;
        const size_t b2_v_numel = numel_5d(tp.stage2_video_latent_shape);

        // Stage C: 3D 2x Latent Upscale (544p -> 1088p latent)
        {
            StageVmmScopeGuard vmm_guard{2, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            Upscale3DInvokeContext c_ctx{};
            c_ctx.input_shape = tp.stage1_video_latent_shape;
            c_ctx.target_shape = tp.stage2_video_latent_shape;
            c_ctx.input_video_latent = out_result.b1_video_latent.empty() ? nullptr : out_result.b1_video_latent.data();
            c_ctx.input_numel = b1_v_numel;
            c_ctx.upscaler_path = plan.full_spec.twopass.upscaler_3d_path;
            c_ctx.d_input_video_latent = b1_d_video_latent;
            c_ctx.d_output_video_latent = nullptr;
            c_ctx.use_device_relay = (b1_d_video_latent != nullptr);
            if (!hooks.run_upscaler_3d(plan, c_ctx, out_result.c_upscaled_video_latent, err)) return false;
            if (out_result.c_upscaled_video_latent.size() != b2_v_numel) {
                set_err(err, "Stage C upscaled latent size mismatch");
                return false;
            }
            const double dt_c = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(2, dt_c, 0)) return false;
        }

        // Stage B2: 1088p 4-step Turbo LoRA Refine + Locked B1 Audio
        {
            StageVmmScopeGuard vmm_guard{3, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            H3DualPassScheduleConfig b2_sc = H3DualPassScheduler::make_stage_b2_config(
                tp.stage2_sample_cfg.steps, tp.stage2_sample_cfg.denoise, tp.stage2_cfg_plan.cfg_scale,
                true, tp.stage2_sample_cfg.shift_v, tp.stage2_sample_cfg.shift_a);
            b2_sc.dense_steps = tp.stage2_sample_cfg.dense_steps;
            b2_sc.spark_topk = tp.stage2_sample_cfg.spark_topk;
            b2_sc.reuse_kv = tp.stage2_sample_cfg.reuse_kv;
            const bool b2_req_unipc_3m = plan.request.unipc_3m || (plan.request.solver == "unipc3m");
            b2_sc.use_abm32 = (plan.request.solver == "abm32");
            b2_sc.use_unipc = (plan.request.solver == "unipc") || b2_req_unipc_3m;
            b2_sc.use_unipc_3m = b2_req_unipc_3m;
            b2_sc.unipc_max_order = b2_req_unipc_3m ? 3 : 2;
            b2_sc.use_pass2_curvature_grid = plan.request.pass2_curvature_grid;
            b2_sc.use_curvature_grid_v2 = plan.request.curvature_grid_v2;
            b2_sc.tvd_beta = plan.request.tvd_beta;
            b2_sc.cfg_cache = plan.request.cfg_cache;
            b2_sc.dc_fbcache = false; // Hard-locked OFF in Stage B2 (+0 B VRAM)
            b2_sc.taylorseer = false; // Hard-locked OFF in Stage B2 & CN (Red-team #22)
            b2_sc.cn_cache_stride = plan.request.cn_cache_stride;
            b2_sc.cn_share_spark_mask = plan.request.cn_share_spark_mask;
            b2_sc.image_fast_prefix_kv = false;
            b2_sc.abm32_gamma = plan.request.pass2_abm32_gamma;
            b2_sc.abm32_max_order = 3;
            const float eff_p2_cn_strength = plan.request.effective_pass2_control_strength();
            const float eff_p2_cn_end = plan.request.effective_pass2_control_end();
            if ((b2_sc.use_abm32 || b2_sc.use_unipc) && val.controlnet_active && plan.request.pass2_controlnet &&
                eff_p2_cn_strength > 0.0f &&
                eff_p2_cn_end > 0.0f && eff_p2_cn_end < 1.0f) {
                b2_sc.abm32_knot_pin_b.push_back(1.0f - eff_p2_cn_end);
            }
            H3DualPassScheduleTable b2_tbl{};
            if (!H3DualPassScheduler::build_schedule(b2_sc, b2_tbl, err)) return false;
            // Stage B2 locks B1 audio via b2_sc.lock_audio=true + audio_init=b1_audio_latent;
            // skip redundant audio_guides binding so H3Model's locked-audio pre-embed path stays active.
            KeyframeReinjectEngine reinject_b2;
            bool use_reinject_b2 = false;
            if (!b2_sc.lock_audio && a_numel > 0 && !out_result.stage_a.resolved_audio_guides.empty()) {
                if (!reinject_b2.configure_audio(32, 2, val.temporal.audio_latent_t, false, nullptr,
                                                 out_result.stage_a.resolved_audio_guides, err)) {
                    return false;
                }
                use_reinject_b2 = true;
            }
            DitPassInvokeContext b2_ctx{
                2, "B2", tp.stage2_width, tp.stage2_height, val.temporal.frame_count, tp.stage2_seed,
                tp.stage2_video_latent_shape, tp.audio_latent_shape, b2_sc, std::move(b2_tbl),
                tp.stage2_loras, tp.requires_lora_refold_before_b2, &out_result.stage_a,
                use_reinject_b2 ? &reinject_b2 : nullptr,
                out_result.c_upscaled_video_latent.data(), b2_v_numel,
                a_numel > 0 ? out_result.b1_audio_latent.data() : nullptr, a_numel};
            DitPassResult b2_res{};
            if (!hooks.run_dit_pass(plan, b2_ctx, b2_res, err)) return false;
            const bool b2_has_dev = (b2_res.device_relay_valid && b2_res.d_video_latent != nullptr);
            const bool b2_need_host = !plan.request.save_latent_path.empty() || !b2_has_dev;
            if ((b2_need_host && b2_res.video_latent.size() != b2_v_numel) ||
                (!b2_res.video_latent.empty() && b2_res.video_latent.size() != b2_v_numel) ||
                b2_res.audio_latent.size() != a_numel) {
                set_err(err, "Stage B2 output latent size mismatch");
                return false;
            }
            final_d_video_latent = b2_has_dev ? b2_res.d_video_latent : nullptr;
            if (a_numel > 0 && std::memcmp(b2_res.audio_latent.data(), out_result.b1_audio_latent.data(), a_numel * sizeof(float)) != 0) {
                set_err(err, "Stage B2 violated lock_audio bit-exact invariance");
                return false;
            }
            out_result.b2_audio_bit_exact_locked = true;
            out_result.b2_video_latent = std::move(b2_res.video_latent);
            out_result.b2_audio_latent = std::move(b2_res.audio_latent);
            out_result.b2_model_evals = b2_res.model_evals;
            const double dt_b2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(3, dt_b2, out_result.b2_model_evals)) return false;
        }

        final_video = &out_result.b2_video_latent;
        final_audio = &out_result.b2_audio_latent;
        final_v_shape = tp.stage2_video_latent_shape;
        final_w = tp.stage2_width;
        final_h = tp.stage2_height;
    }

    // Route B .latent v2 container persistence on the final generated latent (B1 single-pass or B2 two-pass).
    if (!plan.request.save_latent_path.empty()) {
        const std::string save_path = resolve_save_latent_output_path(plan.request);
        const bool is_v2_latent = (save_path.size() >= 7 && save_path.compare(save_path.size() - 7, 7, ".latent") == 0);
        if (is_v2_latent) {
            const std::array<int32_t, 4> v_sh{
                static_cast<int32_t>(final_v_shape[1]),
                static_cast<int32_t>(final_v_shape[2]),
                static_cast<int32_t>(final_v_shape[3]),
                static_cast<int32_t>(final_v_shape[4]),
            };
            const std::array<int32_t, 3> a_sh{
                static_cast<int32_t>(val.audio_latent_shape[1]),
                static_cast<int32_t>(val.audio_latent_shape[2]),
                static_cast<int32_t>(val.audio_latent_shape[3]),
            };
            models::h3::H3LatentV2Metadata lmeta{};
            lmeta.fps = 24;
            lmeta.aud_hz = 40;
            lmeta.pixel_frames = val.temporal.frame_count;
            lmeta.seed = plan.is_twopass ? val.twopass_plan->stage2_seed : plan.request.seed;
            lmeta.stage = plan.is_twopass ? "pass2" : "base";
            lmeta.prompt_hash = out_result.stage_a.prompt_cache_key;
            lmeta.rope_mode = models::h3::LatentRopeMode::SEGMENT_LOCAL;
            if (!plan.request.extend_spec.empty()) {
                models::h3::ExtendSliceSpec es{};
                if (models::h3::parse_extend_slice_spec(plan.request.extend_spec, es, nullptr)) {
                    lmeta.overlap_k_lat = es.aligned_k_lat;
                    lmeta.sigma_floor = models::h3::AntiBurnConfig{}.sigma_prefix;
                    models::h3::H3LatentSegmentInfo pinfo{};
                    if (models::h3::probe_latent_segment(es.path, pinfo, nullptr)) {
                        lmeta.segment_index = pinfo.header.segment_index + 1u;
                        if (pinfo.header.aud_t > 0 && a_sh[2] > 0) {
                            // Compute exact VideoVAE causal overlap_aud_lat when frames follow 17k+5,
                            // else fall back to 4x causal formula.
                            const int32_t delta_vt = v_sh[1] - es.aligned_k_lat;
                            if (delta_vt > 0 && delta_vt % 5 == 0 && ((val.temporal.frame_count - 5) % 17 == 0)) {
                                const int32_t delta_px = (delta_vt / 5) * 17;
                                const int32_t delta_aud = static_cast<int32_t>(std::llrint(
                                    static_cast<double>(delta_px) * static_cast<double>(lmeta.aud_hz) /
                                    static_cast<double>(lmeta.fps)));
                                lmeta.overlap_aud_lat = std::clamp<int32_t>(a_sh[2] - delta_aud, 0, a_sh[2] - 1);
                            } else {
                                lmeta.overlap_aud_lat = models::h3::relay_audio_latents_for_video_span(
                                    es.aligned_k_lat, lmeta.fps, lmeta.aud_hz);
                            }
                        }
                    }
                    lmeta.parent_sha256 = models::h3::compute_file_sha256_streaming(es.path, nullptr);
                }
            }
            if (!models::h3::write_latent_container_v2(
                    save_path,
                    final_video->data(), v_sh,
                    (a_numel > 0 && final_audio && !final_audio->empty()) ? final_audio->data() : nullptr, a_sh,
                    lmeta,
                    models::h3::LatentPayloadDType::BF16,
                    models::h3::LatentPayloadDType::F32,
                    err)) {
                return false;
            }
            out_result.saved_latent_path = save_path;
            std::fprintf(stderr, "[ROUTE-B] Saved .latent v2: %s (vid=[%d,%d,%d,%d] aud=[%d,%d,%d] seg=%u ov_v=%d ov_a=%d)\n",
                         save_path.c_str(), v_sh[0], v_sh[1], v_sh[2], v_sh[3],
                         a_sh[0], a_sh[1], a_sh[2], lmeta.segment_index,
                         lmeta.overlap_k_lat, lmeta.overlap_aud_lat);
        }
    }

    // Stage D: Video VAE + Audio VAE + Streaming FFmpeg H.264+AAC MP4 Mux (skipped when --decode off)
    if (plan.request.decode_enabled) {
        StageVmmScopeGuard vmm_guard{4, hooks, out_result};
        const auto t0 = std::chrono::steady_clock::now();
        VaeMuxInvokeContext d_ctx{};
        d_ctx.width = final_w;
        d_ctx.height = final_h;
        d_ctx.frame_count = val.temporal.frame_count;
        d_ctx.audio_locked_from_b1 = plan.is_twopass || val.sample_cfg.lock_audio;
        d_ctx.video_shape = final_v_shape;
        d_ctx.audio_shape = val.audio_latent_shape;
        d_ctx.video_latent = (final_video && !final_video->empty()) ? final_video->data() : nullptr;
        d_ctx.video_numel = (final_video && !final_video->empty()) ? final_video->size() : numel_5d(final_v_shape);
        d_ctx.audio_latent = (a_numel > 0 && final_audio && !final_audio->empty()) ? final_audio->data() : nullptr;
        d_ctx.audio_numel = a_numel;
        d_ctx.out_path = plan.request.out_path;
        d_ctx.mux_rgb24 = plan.request.mux_rgb24;
        d_ctx.d_video_latent = final_d_video_latent;
        d_ctx.use_device_relay = (final_d_video_latent != nullptr);
        if (!hooks.run_vae_mux(plan, d_ctx, err)) return false;
        out_result.muxed_output_path = plan.request.out_path;
        const double dt_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!finish_stage(4, dt_d, 0)) return false;
    }

    out_result.completed = true;
    return true;
}

std::vector<TemporalSlidingWindow> build_long_take_b2_windows(
    int32_t total_latent_t,
    int32_t window_t,
    int32_t overlap_t) {
    B2SlidingWindowPlanConfig cfg{};
    cfg.window_t = (window_t > 0) ? window_t : kLongTakeB2WindowLatentT;
    cfg.overlap_t = std::clamp(overlap_t, 0, cfg.window_t - 1);
    cfg.max_global_latent_t = kLongTakeB2MaxGlobalLatentT;
    cfg.enforce_period5_lock = false;
    cfg.allow_362f_windowed = false;
    return build_long_take_b2_windows_v2(total_latent_t, cfg, nullptr);
}

std::vector<TemporalSlidingWindow> build_long_take_b2_windows_v2(
    int32_t total_latent_t,
    const B2SlidingWindowPlanConfig& cfg,
    std::string* err) {
    std::vector<TemporalSlidingWindow> windows;
    if (total_latent_t <= 0) {
        set_err(err, "build_long_take_b2_windows_v2: total_latent_t must be > 0");
        return windows;
    }

    const int32_t default_win = cfg.allow_362f_windowed
        ? kLongTakeB2Window362fLatentT
        : kLongTakeB2WindowLatentT;
    const int32_t window_t = (cfg.window_t > 0) ? cfg.window_t : default_win;
    const int32_t overlap_t = cfg.overlap_t;
    const int32_t max_global_t = (cfg.max_global_latent_t > 0)
        ? cfg.max_global_latent_t
        : kLongTakeB2MaxGlobalLatentT;

    if (overlap_t < 0 || overlap_t >= window_t) {
        set_err(err, "build_long_take_b2_windows_v2: overlap_t must be in [0, window_t)");
        return windows;
    }

    const int32_t stride = window_t - overlap_t;
    if (cfg.enforce_period5_lock) {
        if (overlap_t < kLongTakeB2OverlapLockedT) {
            set_err(err,
                    "build_long_take_b2_windows_v2: enforce_period5_lock requires overlap_t >= 12 (narrow overlap such as O=7 is forbidden in Track A+)");
            return windows;
        }
        if (!is_period5_av_locked_stride(stride)) {
            set_err(err,
                    "build_long_take_b2_windows_v2: enforce_period5_lock requires stride = (window_t - overlap_t) % 15 == 0, got stride=" +
                    std::to_string(stride));
            return windows;
        }
    }

    const bool trigger_windowed =
        (total_latent_t > window_t) &&
        (cfg.allow_362f_windowed || total_latent_t > max_global_t);
    if (!trigger_windowed) {
        TemporalSlidingWindow w;
        w.t_start = 0;
        w.t_end = total_latent_t;
        w.weights.assign(static_cast<size_t>(total_latent_t), 1.0f);
        windows.push_back(std::move(w));
        return windows;
    }

    for (int32_t s = 0; s < total_latent_t; s += stride) {
        const int32_t e = std::min(s + window_t, total_latent_t);
        TemporalSlidingWindow w;
        w.t_start = s;
        w.t_end = e;
        windows.push_back(std::move(w));
        if (e >= total_latent_t) {
            break;
        }
    }

    constexpr double kPi = 3.14159265358979323846;
    const size_t num_win = windows.size();
    for (size_t m = 0; m < num_win; ++m) {
        auto& win = windows[m];
        const int32_t len = win.valid_len();
        win.weights.assign(static_cast<size_t>(len), 1.0f);
        const int32_t ramp_l = (m > 0)
            ? std::min(len, std::max(0, windows[m - 1].t_end - win.t_start))
            : 0;
        const int32_t ramp_r = (m + 1 < num_win)
            ? std::min(len, std::max(0, win.t_end - windows[m + 1].t_start))
            : 0;
        for (int32_t lt = 0; lt < len; ++lt) {
            double w = 1.0;
            if (ramp_l > 0 && lt < ramp_l) {
                const double u = (static_cast<double>(lt) + 0.5) / static_cast<double>(ramp_l);
                w *= 0.5 * (1.0 - std::cos(kPi * u));
            }
            const int32_t right_start = len - ramp_r;
            if (ramp_r > 0 && lt >= right_start) {
                const int32_t j = lt - right_start;
                const double u = (static_cast<double>(j) + 0.5) / static_cast<double>(ramp_r);
                w *= 0.5 * (1.0 + std::cos(kPi * u));
            }
            win.weights[static_cast<size_t>(lt)] = static_cast<float>(w);
        }
    }
    return windows;
}

bool blend_multidiffusion_velocities(
    const std::vector<TemporalSlidingWindow>& windows,
    const std::vector<const float*>& window_velocities,
    float* out_global_velocity,
    int32_t C,
    int32_t total_latent_t,
    int32_t H,
    int32_t W,
    std::string* err) {
    if (C <= 0 || total_latent_t <= 0 || H <= 0 || W <= 0) {
        set_err(err, "blend_multidiffusion_velocities: invalid tensor dimensions");
        return false;
    }
    if (out_global_velocity == nullptr) {
        set_err(err, "blend_multidiffusion_velocities: out_global_velocity is null");
        return false;
    }
    if (windows.empty() || window_velocities.size() != windows.size()) {
        set_err(err, "blend_multidiffusion_velocities: windows/velocities size mismatch or empty");
        return false;
    }

    std::vector<double> weight_sum(static_cast<size_t>(total_latent_t), 0.0);
    struct FrameContrib {
        size_t win_idx = 0;
        int32_t local_t = 0;
        double weight = 0.0;
    };
    std::vector<std::vector<FrameContrib>> frame_contribs(static_cast<size_t>(total_latent_t));

    for (size_t m = 0; m < windows.size(); ++m) {
        const auto& win = windows[m];
        if (window_velocities[m] == nullptr) {
            set_err(err, "blend_multidiffusion_velocities: null velocity pointer at window " + std::to_string(m));
            return false;
        }
        const int32_t len = win.valid_len();
        if (win.t_start < 0 || win.t_end > total_latent_t || len <= 0) {
            set_err(err, "blend_multidiffusion_velocities: window bounds out of range");
            return false;
        }
        if (static_cast<int32_t>(win.weights.size()) != len) {
            set_err(err, "blend_multidiffusion_velocities: window weights size mismatch");
            return false;
        }
        for (int32_t lt = 0; lt < len; ++lt) {
            const float wt = win.weights[static_cast<size_t>(lt)];
            if (!std::isfinite(wt) || wt < 0.0f) {
                set_err(err, "blend_multidiffusion_velocities: negative or non-finite weight");
                return false;
            }
            if (wt > 0.0f) {
                const size_t gt = static_cast<size_t>(win.t_start + lt);
                weight_sum[gt] += static_cast<double>(wt);
                frame_contribs[gt].push_back(FrameContrib{m, lt, static_cast<double>(wt)});
            }
        }
    }

    for (int32_t t = 0; t < total_latent_t; ++t) {
        if (!(weight_sum[static_cast<size_t>(t)] > 0.0)) {
            set_err(err, "blend_multidiffusion_velocities: uncovered latent frame t=" + std::to_string(t));
            return false;
        }
    }

    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t total_t = static_cast<size_t>(total_latent_t);
    for (int32_t c = 0; c < C; ++c) {
        const size_t c_sz = static_cast<size_t>(c);
        for (int32_t t = 0; t < total_latent_t; ++t) {
            const size_t gt = static_cast<size_t>(t);
            const auto& contribs = frame_contribs[gt];
            const double inv_wsum = 1.0 / weight_sum[gt];
            float* dst = out_global_velocity + (c_sz * total_t + gt) * hw;
            if (contribs.size() == 1) {
                const auto& fc = contribs[0];
                const size_t win_len = static_cast<size_t>(windows[fc.win_idx].valid_len());
                const float* src = window_velocities[fc.win_idx] +
                                   (c_sz * win_len + static_cast<size_t>(fc.local_t)) * hw;
                std::memcpy(dst, src, hw * sizeof(float));
            } else {
                for (size_t p = 0; p < hw; ++p) {
                    double num = 0.0;
                    for (const auto& fc : contribs) {
                        const size_t win_len = static_cast<size_t>(windows[fc.win_idx].valid_len());
                        const float* src = window_velocities[fc.win_idx] +
                                           (c_sz * win_len + static_cast<size_t>(fc.local_t)) * hw;
                        num += fc.weight * static_cast<double>(src[p]);
                    }
                    dst[p] = static_cast<float>(num * inv_wsum);
                }
            }
        }
    }
    return true;
}

void apply_cross_shot_latent_color_anchor(
    float* target_latent_ncthw,
    const float* anchor_latent_ncthw,
    int32_t C,
    int32_t target_t,
    int32_t anchor_t,
    int32_t H,
    int32_t W,
    float beta) {
    if (target_latent_ncthw == nullptr || anchor_latent_ncthw == nullptr ||
        C <= 0 || target_t <= 0 || anchor_t <= 0 || H <= 0 || W <= 0 ||
        !std::isfinite(beta) || beta <= 0.0f) {
        return;
    }
    const double b = static_cast<double>(std::clamp(beta, 0.0f, 1.0f));
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t n_tgt = static_cast<size_t>(target_t) * hw;
    const size_t n_anc = static_cast<size_t>(anchor_t) * hw;

    for (int32_t c = 0; c < C; ++c) {
        float* tgt = target_latent_ncthw + static_cast<size_t>(c) * n_tgt;
        const float* anc = anchor_latent_ncthw + static_cast<size_t>(c) * n_anc;

        double sum_a = 0.0;
        for (size_t i = 0; i < n_anc; ++i) sum_a += static_cast<double>(anc[i]);
        const double mean_a = sum_a / static_cast<double>(n_anc);
        double var_a = 0.0;
        for (size_t i = 0; i < n_anc; ++i) {
            const double d = static_cast<double>(anc[i]) - mean_a;
            var_a += d * d;
        }
        const double std_a = std::sqrt(var_a / static_cast<double>(n_anc));

        double sum_t = 0.0;
        for (size_t i = 0; i < n_tgt; ++i) sum_t += static_cast<double>(tgt[i]);
        const double mean_t = sum_t / static_cast<double>(n_tgt);
        double var_t = 0.0;
        for (size_t i = 0; i < n_tgt; ++i) {
            const double d = static_cast<double>(tgt[i]) - mean_t;
            var_t += d * d;
        }
        const double std_t = std::sqrt(var_t / static_cast<double>(n_tgt));

        const double desired_mean = (1.0 - b) * mean_t + b * mean_a;
        const double desired_std = (1.0 - b) * std_t + b * std_a;
        const double scale = (std_t > 1e-6) ? (desired_std / std_t) : 1.0;

        for (size_t i = 0; i < n_tgt; ++i) {
            const double val = (static_cast<double>(tgt[i]) - mean_t) * scale + desired_mean;
            tgt[i] = static_cast<float>(val);
        }
    }
}

float compute_long_take_attn_temp(int32_t seq_len, int32_t ref_seq_362) noexcept {
    if (ref_seq_362 <= 0 || seq_len <= ref_seq_362) {
        return 1.0f;
    }
    return static_cast<float>(1.0 + 0.07 * std::log(static_cast<double>(seq_len) / static_cast<double>(ref_seq_362)));
}

LatentMediaCache::LatentMediaCache(std::string cache_dir, uint64_t max_bytes, bool enabled)
    : cache_dir_(cache_dir.empty() ? r9700::models::h3::default_cache_dir("latent_media").string() : std::move(cache_dir)),
      max_bytes_(max_bytes),
      enabled_(enabled) {
    if (const char* env = std::getenv("H3_NO_LATENT_MEDIA_CACHE");
        env && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0)) {
        enabled_ = false;
    }
}

std::string LatentMediaCache::entry_path(const std::string& key_hex) const {
    return (std::filesystem::path(cache_dir_) / (key_hex + ".safetensors")).string();
}

bool LatentMediaCache::compute_key(
    const LatentMediaCacheKeyInput& in,
    std::string& out_hex,
    std::string* err) {
    if (in.media_kind.empty() || in.media_path.empty()) {
        set_err(err, "LatentMediaCache::compute_key requires non-empty media_kind and media_path");
        return false;
    }
    Sha256Hasher h;
    h.update_str("h3_latent_media_cache_v1");
    h.update_str(in.media_kind);
    hash_file_fingerprint(h, in.media_path);
    hash_file_fingerprint(h, in.vae_path);
    h.update(&in.target_width, sizeof(in.target_width));
    h.update(&in.target_height, sizeof(in.target_height));
    h.update(&in.target_frames, sizeof(in.target_frames));
    const uint8_t ea = in.extract_audio ? 1u : 0u;
    h.update(&ea, sizeof(ea));
    h.update_str(in.extra_tag);
    out_hex = h.final_hex();
    return true;
}

bool LatentMediaCache::get_video(
    const std::string& key_hex,
    EncodedRefVideoPayload& out_payload,
    std::string* err) const {
    if (!enabled_ || key_hex.empty()) return false;
    const std::string p = entry_path(key_hex);
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return false;
    SafetensorsMmap st;
    if (!st.open(p, err)) return false;
    if (!st.has("video_latent")) return false;
    const auto& ve = st.at("video_latent");
    if (ve.dtype != DType::F32 || ve.shape.size() != 5) return false;
    std::array<int64_t, 5> vsh{};
    for (size_t i = 0; i < 5; ++i) vsh[i] = ve.shape[i];
    const size_t vn = numel_5d(vsh);
    if (vn * sizeof(float) != ve.nbytes()) return false;
    out_payload = EncodedRefVideoPayload{};
    out_payload.video_shape = vsh;
    out_payload.video_latent.resize(vn);
    if (vn > 0) std::memcpy(out_payload.video_latent.data(), ve.host_ptr, ve.nbytes());
    if (st.has("audio_latent")) {
        const auto& ae = st.at("audio_latent");
        if (ae.dtype != DType::F32 || ae.shape.size() != 4) return false;
        std::array<int64_t, 4> ash{};
        for (size_t i = 0; i < 4; ++i) ash[i] = ae.shape[i];
        const size_t an = numel_4d(ash);
        if (an * sizeof(float) != ae.nbytes()) return false;
        out_payload.has_audio = (an > 0);
        out_payload.audio_shape = ash;
        out_payload.audio_latent.resize(an);
        if (an > 0) std::memcpy(out_payload.audio_latent.data(), ae.host_ptr, ae.nbytes());
    }
    // Touch mtime for LRU freshness.
    std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
    return true;
}

bool LatentMediaCache::put_video(
    const std::string& key_hex,
    const EncodedRefVideoPayload& payload,
    std::string* err) const {
    if (!enabled_ || key_hex.empty()) return false;
    const size_t vn = numel_5d(payload.video_shape);
    if (vn == 0 || payload.video_latent.size() != vn) return false;
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    SafetensorsWriter writer;
    writer.add_metadata("format_version", "h3_latent_media_v1");
    writer.add_metadata("kind", "video");
    const std::vector<int64_t> vsh(payload.video_shape.begin(), payload.video_shape.end());
    if (!writer.add_tensor("video_latent", DType::F32, vsh, payload.video_latent.data(), false, err)) return false;
    if (payload.has_audio && !payload.audio_latent.empty()) {
        const std::vector<int64_t> ash(payload.audio_shape.begin(), payload.audio_shape.end());
        if (numel_4d(payload.audio_shape) == payload.audio_latent.size()) {
            if (!writer.add_tensor("audio_latent", DType::F32, ash, payload.audio_latent.data(), false, err)) return false;
        }
    }
    const std::string dst = entry_path(key_hex);
    const std::string tmp = dst + ".tmp." + std::to_string(static_cast<unsigned long long>(std::hash<std::string>{}(key_hex)));
    if (!writer.write_to_file(tmp, err)) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    (void)r9700::enforce_cache_lru_budget(cache_dir_, max_bytes_);
    return true;
}

bool LatentMediaCache::get_audio(
    const std::string& key_hex,
    EncodedRefAudioPayload& out_payload,
    std::string* err) const {
    if (!enabled_ || key_hex.empty()) return false;
    const std::string p = entry_path(key_hex);
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return false;
    SafetensorsMmap st;
    if (!st.open(p, err)) return false;
    if (!st.has("audio_latent")) return false;
    const auto& ae = st.at("audio_latent");
    if (ae.dtype != DType::F32 || ae.shape.size() != 4) return false;
    std::array<int64_t, 4> ash{};
    for (size_t i = 0; i < 4; ++i) ash[i] = ae.shape[i];
    const size_t an = numel_4d(ash);
    if (an * sizeof(float) != ae.nbytes()) return false;
    out_payload = EncodedRefAudioPayload{};
    out_payload.audio_shape = ash;
    out_payload.audio_latent.resize(an);
    if (an > 0) std::memcpy(out_payload.audio_latent.data(), ae.host_ptr, ae.nbytes());
    std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
    return true;
}

bool LatentMediaCache::put_audio(
    const std::string& key_hex,
    const EncodedRefAudioPayload& payload,
    std::string* err) const {
    if (!enabled_ || key_hex.empty()) return false;
    const size_t an = numel_4d(payload.audio_shape);
    if (an == 0 || payload.audio_latent.size() != an) return false;
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    SafetensorsWriter writer;
    writer.add_metadata("format_version", "h3_latent_media_v1");
    writer.add_metadata("kind", "audio");
    const std::vector<int64_t> ash(payload.audio_shape.begin(), payload.audio_shape.end());
    if (!writer.add_tensor("audio_latent", DType::F32, ash, payload.audio_latent.data(), false, err)) return false;
    const std::string dst = entry_path(key_hex);
    const std::string tmp = dst + ".tmp." + std::to_string(static_cast<unsigned long long>(std::hash<std::string>{}(key_hex)));
    if (!writer.write_to_file(tmp, err)) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    (void)r9700::enforce_cache_lru_budget(cache_dir_, max_bytes_);
    return true;
}

} // namespace r9700::app

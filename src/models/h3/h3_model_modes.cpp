#include "models/h3/h3_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace r9700::models::h3 {

namespace {

constexpr int32_t kModTagVisual = 0;
constexpr int32_t kModTagText   = 1;
constexpr int32_t kModTagAudio  = 2;

size_t align256_modes(size_t x) {
    return (x + 255ull) & ~255ull;
}

void build_cube_perm_segments_modes(
    const H3CondPackage& pkg,
    const H3NonBlockDims& dims,
    std::vector<H3CubePermSegment>& out_segs)
{
    out_segs.clear();
    out_segs.reserve(pkg.segments.size());
    const int32_t pt = std::max<int32_t>(1, dims.patch_t);
    const int32_t ph = std::max<int32_t>(1, dims.patch_h);
    const int32_t pw = std::max<int32_t>(1, dims.patch_w);
    for (const auto& s : pkg.segments) {
        H3CubePermSegment cs{};
        cs.start = s.start;
        cs.stop = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Video) {
            const int32_t t = static_cast<int32_t>(pkg.video_shape[2]);
            const int32_t h = static_cast<int32_t>(pkg.video_shape[3]);
            const int32_t w = static_cast<int32_t>(pkg.video_shape[4]);
            cs.t_tok = (t + pt - 1) / pt;
            cs.h_tok = (h + ph - 1) / ph;
            cs.w_tok = (w + pw - 1) / pw;
            cs.is_visual = true;
            cs.is_target_video = true;
        } else if (kind == H3SegmentKind::CondVideo &&
                   s.sub_index >= 0 &&
                   static_cast<size_t>(s.sub_index) < pkg.cond_videos.size()) {
            const auto& cv = pkg.cond_videos[static_cast<size_t>(s.sub_index)];
            const int32_t t = static_cast<int32_t>(cv.shape[2]);
            const int32_t h = static_cast<int32_t>(cv.shape[3]);
            const int32_t w = static_cast<int32_t>(cv.shape[4]);
            cs.t_tok = (t + pt - 1) / pt;
            cs.h_tok = (h + ph - 1) / ph;
            cs.w_tok = (w + pw - 1) / pw;
            cs.is_visual = true;
            cs.is_target_video = false;
        }
        out_segs.push_back(cs);
    }
}

void build_full_sequence_cube_permutation_v2_modes(
    int32_t seq_len,
    const std::vector<H3CubePermSegment>& segments,
    std::vector<int32_t>& out_perm_idx,
    std::vector<int32_t>* out_inv_perm_idx)
{
    out_perm_idx.clear();
    if (out_inv_perm_idx) out_inv_perm_idx->clear();
    if (seq_len <= 0) return;

    out_perm_idx.resize(static_cast<size_t>(seq_len));
    for (int32_t i = 0; i < seq_len; ++i) {
        out_perm_idx[static_cast<size_t>(i)] = i;
    }

    H3CubePermV2Config v2_cfg{};
    v2_cfg.isolate_causal_t0 = true;
    std::vector<int32_t> seg_perm;
    for (const auto& seg : segments) {
        if (!seg.is_visual) continue;
        if (seg.start < 0 || seg.stop <= seg.start || seg.stop > seq_len) continue;
        const int32_t seg_len = seg.stop - seg.start;
        if (seg.t_tok <= 0 || seg.h_tok <= 0 || seg.w_tok <= 0) continue;
        if (static_cast<int64_t>(seg.t_tok) * seg.h_tok * seg.w_tok != seg_len) continue;
        if (!seg.is_target_video && seg_len < 64) continue;

        build_phase_aligned_4x4x4_cube_permutation_v2(
            seg.t_tok,
            seg.h_tok,
            seg.w_tok,
            /*seg_offset=*/seg.start,
            /*base_linear_index=*/seg.start,
            v2_cfg,
            seg_perm,
            nullptr,
            nullptr);
        if (static_cast<int32_t>(seg_perm.size()) == seg_len) {
            for (int32_t k = 0; k < seg_len; ++k) {
                out_perm_idx[static_cast<size_t>(seg.start + k)] = seg_perm[static_cast<size_t>(k)];
            }
        }
    }

    if (out_inv_perm_idx) {
        out_inv_perm_idx->assign(static_cast<size_t>(seq_len), -1);
        for (int32_t p = 0; p < seq_len; ++p) {
            const int32_t lin = out_perm_idx[static_cast<size_t>(p)];
            if (lin >= 0 && lin < seq_len) {
                (*out_inv_perm_idx)[static_cast<size_t>(lin)] = p;
            }
        }
    }
}

void fill_mod_segments_from_spans(
    const std::vector<H3SegmentDesc>& raw_segs,
    const int32_t* text_token_tags,
    int32_t text_len,
    int32_t seq_len,
    std::vector<int32_t>& out_starts,
    std::vector<int32_t>& out_stops,
    std::vector<H3SegmentKind>& out_kinds,
    std::vector<int32_t>& out_tags,
    H3SegmentDesc& out_aud_seg,
    bool& out_has_aud,
    H3SegmentDesc& out_vid_seg,
    bool& out_has_vid,
    bool& ok,
    std::string* err)
{
    ok = false;
    out_starts.clear();
    out_stops.clear();
    out_kinds.clear();
    out_tags.clear();
    out_has_aud = false;
    out_has_vid = false;
    if (raw_segs.empty()) {
        if (err) *err = "Empty segment table in uncond package";
        return;
    }
    int32_t expected = 0;
    for (const auto& s : raw_segs) {
        if (s.start != expected || s.stop <= s.start || s.stop > seq_len) {
            if (err) *err = "Non-contiguous or out-of-bounds segment in uncond package";
            return;
        }
        expected = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio) {
            out_aud_seg = s;
            out_has_aud = true;
        } else if (kind == H3SegmentKind::Video) {
            out_vid_seg = s;
            out_has_vid = true;
        }
        if (kind == H3SegmentKind::Text && text_token_tags != nullptr) {
            const int32_t len = s.stop - s.start;
            if (len != text_len) {
                if (err) *err = "Uncond text segment length mismatch against text_token_tags";
                return;
            }
            int32_t run_start = 0;
            for (int32_t i = 1; i <= len; ++i) {
                if (i == len || text_token_tags[i] != text_token_tags[run_start]) {
                    const int32_t tag = text_token_tags[run_start];
                    if (tag < 0 || tag > 2) {
                        if (err) *err = "Invalid modality tag in uncond text_token_tags";
                        return;
                    }
                    out_starts.push_back(s.start + run_start);
                    out_stops.push_back(s.start + i);
                    out_kinds.push_back(H3SegmentKind::Text);
                    out_tags.push_back(tag);
                    run_start = i;
                }
            }
        } else {
            int32_t tag = kModTagVisual;
            switch (kind) {
                case H3SegmentKind::Text:      tag = kModTagText; break;
                case H3SegmentKind::CondVideo: tag = kModTagVisual; break;
                case H3SegmentKind::RefAudio:  tag = kModTagAudio; break;
                case H3SegmentKind::Audio:     tag = kModTagAudio; break;
                case H3SegmentKind::Video:     tag = kModTagVisual; break;
            }
            out_starts.push_back(s.start);
            out_stops.push_back(s.stop);
            out_kinds.push_back(kind);
            out_tags.push_back(tag);
        }
    }
    if (expected != seq_len || !out_has_vid) {
        if (err) *err = "Uncond segments do not cover seq_len or missing target Video segment";
        return;
    }
    ok = true;
}

} // namespace

void H3Model::release_uncond_branch() {
    uncond_.graph_dense.reset();
    uncond_.graph_spark.reset();
    uncond_.graph_ctrl_dense.reset();
    uncond_.graph_ctrl_spark.reset();
    for (auto& g : uncond_.chunked_graphs_dense) {
        g.reset();
    }
    uncond_.chunked_graphs_dense.clear();
    for (auto& g : uncond_.chunked_graphs_spark) {
        g.reset();
    }
    uncond_.chunked_graphs_spark.clear();
    if (uncond_.h_mod_segments_pinned != nullptr) {
        (void)hipHostFree(uncond_.h_mod_segments_pinned);
        uncond_.h_mod_segments_pinned = nullptr;
    }
    uncond_.arena.release();
    uncond_.expanded_spans.clear();
    uncond_.expanded_spans.shrink_to_fit();
    uncond_ = UncondSessionState{};
    graph_lru_pool_.invalidate_mismatching_epoch(session_arena_epoch_digest());
}

bool H3Model::init_uncond_branch(const H3CondPackage& uncond_pkg, std::string* err) {
    if (!session_ready_) {
        if (err) *err = "init_uncond_branch requires H3Model::init() first";
        return false;
    }
    release_uncond_branch();

    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const int32_t half_rot = cfg_.rot_dim / 2;

    if (uncond_pkg.seq_len <= 0 ||
        static_cast<int32_t>(uncond_pkg.video_shape[2]) != vid_t_ ||
        static_cast<int32_t>(uncond_pkg.video_shape[3]) != vid_h_ ||
        static_cast<int32_t>(uncond_pkg.video_shape[4]) != vid_w_ ||
        static_cast<int32_t>(uncond_pkg.audio_shape[3]) != aud_t_) {
        if (err) *err = "Uncond package target latent geometry mismatch vs cond session";
        return false;
    }

    std::vector<int32_t> starts, stops, tags;
    std::vector<H3SegmentKind> kinds;
    bool spans_ok = false;
    fill_mod_segments_from_spans(
        uncond_pkg.segments, uncond_pkg.text_token_tags, uncond_pkg.text_len, uncond_pkg.seq_len,
        starts, stops, kinds, tags,
        uncond_.audio_seg, uncond_.has_audio_seg, uncond_.video_seg, uncond_.has_video_seg,
        spans_ok, err);
    if (!spans_ok) return false;

    uncond_.seq_len = uncond_pkg.seq_len;
    uncond_.text_len = uncond_pkg.text_len;
    uncond_.expanded_spans.resize(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
        uncond_.expanded_spans[i] = ExpandedModSpan{starts[i], stops[i], kinds[i], tags[i]};
    }
    if ((uncond_.video_seg.stop - uncond_.video_seg.start) != vid_tokens_ ||
        (uncond_.has_audio_seg && (uncond_.audio_seg.stop - uncond_.audio_seg.start) != aud_tokens_)) {
        if (err) *err = "Uncond target video/audio segment token length mismatch";
        return false;
    }

    uncond_.static_end_row = 0;
    uncond_.static_spans.clear();
    uncond_.first_visual_seg_start = -1;
    int32_t uncond_max_static_stop = 0;
    for (const auto& s : uncond_pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if ((kind == H3SegmentKind::CondVideo || kind == H3SegmentKind::Video) && uncond_.first_visual_seg_start < 0) {
            uncond_.first_visual_seg_start = s.start;
        }
        if (kind != H3SegmentKind::Audio && kind != H3SegmentKind::Video) {
            if (!uncond_.static_spans.empty() && uncond_.static_spans.back().stop == s.start) {
                uncond_.static_spans.back().stop = s.stop;
            } else {
                uncond_.static_spans.push_back(StaticRowSpan{s.start, s.stop});
            }
            uncond_max_static_stop = std::max(uncond_max_static_stop, s.stop);
        }
    }
    for (const auto& s : uncond_pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) break;
        uncond_.static_end_row = s.stop;
    }
    const int32_t uncond_h_static_rows = (opts_.lock_audio && uncond_.has_audio_seg)
                                             ? std::max(uncond_max_static_stop, uncond_.audio_seg.stop)
                                             : uncond_max_static_stop;

    const int32_t shared_max_s = block_ws_.empty() ? 0 : block_ws_[0].max_s;
    uncond_.use_custom_bws = (uncond_.seq_len > shared_max_s);
    const size_t n_mod_segs = uncond_.expanded_spans.size();
    const bool cn_mask_share = (opts_.ctrl_active || (ctrl_ != nullptr && ctrl_->enabled())) &&
                               ((uncond_.seq_len <= H3DiTBlock::kLongSeqAttnThreshold) || opts_.cn_share_spark_mask);
    const bool preserve_spark_mask = (spark_layer_mask_reuse_ >= 2) || cn_mask_share;

    size_t arena_cap =
        2ull * align256_modes(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float)) +
        align256_modes(static_cast<size_t>(std::max<int32_t>(uncond_h_static_rows, 1)) * hidden * sizeof(__hip_bfloat16)) +
        align256_modes(n_mod_segs * sizeof(ModSegment)) +
        (opts_.cube_sparse ? (2ull * align256_modes(static_cast<size_t>(uncond_.seq_len) * sizeof(int32_t))) : 0ull) +
        (4ull * 1024ull * 1024ull);

    if (uncond_.use_custom_bws) {
        arena_cap += align256_modes(static_cast<size_t>(uncond_.seq_len) * hidden * sizeof(__hip_bfloat16)) +
                     blocks_[0].workspace_bytes(uncond_.seq_len, unique_t_count_, opts_.mlp_chunk_tokens,
                                                /*alloc_adaln_ws=*/false, spark_exact_stride_cap_, preserve_spark_mask,
                                                opts_.ctrl_active) +
                     (8ull * 1024ull * 1024ull);
    }

    if (!uncond_.arena.init(arena_cap)) {
        if (err) *err = "Failed allocating uncond_.arena";
        return false;
    }
    uncond_.d_cos = static_cast<float*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
    uncond_.d_sin = static_cast<float*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
    uncond_.d_h_static = static_cast<__hip_bfloat16*>(
        uncond_.arena.alloc(static_cast<size_t>(std::max<int32_t>(uncond_h_static_rows, 1)) * hidden * sizeof(__hip_bfloat16), 256));
    uncond_.d_mod_segments = static_cast<ModSegment*>(uncond_.arena.alloc(n_mod_segs * sizeof(ModSegment), 256));
    if (opts_.cube_sparse) {
        uncond_.d_perm_idx = static_cast<int32_t*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * sizeof(int32_t), 256));
        uncond_.d_inv_perm_idx = static_cast<int32_t*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * sizeof(int32_t), 256));
    }
    if (uncond_.use_custom_bws) {
        uncond_.d_h_work = static_cast<__hip_bfloat16*>(
            uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * hidden * sizeof(__hip_bfloat16), 256));
        if (!blocks_[0].allocate_workspace(
                uncond_.arena, uncond_.seq_len, unique_t_count_, uncond_.custom_bws, err,
                opts_.mlp_chunk_tokens, /*alloc_adaln_ws=*/false,
                spark_exact_stride_cap_, preserve_spark_mask, opts_.ctrl_active)) {
            release_uncond_branch();
            return false;
        }
    } else {
        uncond_.d_h_work = d_h_work_;
    }
    if (!uncond_.d_cos || !uncond_.d_sin || !uncond_.d_h_static || !uncond_.d_mod_segments || !uncond_.d_h_work ||
        (opts_.cube_sparse && (!uncond_.d_perm_idx || !uncond_.d_inv_perm_idx))) {
        release_uncond_branch();
        if (err) *err = "uncond_.arena OOM carving uncond session buffers";
        return false;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&uncond_.h_mod_segments_pinned),
                      kStepCtrlRingSlots * n_mod_segs * sizeof(ModSegment)) != hipSuccess) {
        release_uncond_branch();
        if (err) *err = "hipHostMalloc failed for uncond h_mod_segments_pinned";
        return false;
    }

    // Temporary staging arena for one-time uncond RoPE + static prefix population (freed before return)
    const int32_t u_txt_alloc = std::max<int32_t>(uncond_.text_len, 1);
    int32_t u_max_vtok = 1;
    size_t u_max_stage = align256_modes(static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double));
    u_max_stage = std::max(u_max_stage, align256_modes(static_cast<size_t>(u_txt_alloc) * std::max(dims.text_dim, hidden) * sizeof(__hip_bfloat16)));
    for (const auto& cv : uncond_pkg.cond_videos) {
        const int32_t tc = static_cast<int32_t>(cv.shape[2]);
        const int32_t hc = ((static_cast<int32_t>(cv.shape[3]) + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
        const int32_t wc = ((static_cast<int32_t>(cv.shape[4]) + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
        const int32_t nt = (tc / dims.patch_t) * (hc / dims.patch_h) * (wc / dims.patch_w);
        u_max_vtok = std::max(u_max_vtok, nt);
        size_t cv_stage = align256_modes(cv.numel * sizeof(float));
        if (opts_.cube_sparse) {
            cv_stage += align256_modes(static_cast<size_t>(nt) * hidden * sizeof(__hip_bfloat16));
        }
        u_max_stage = std::max(u_max_stage, cv_stage);
    }
    if (opts_.cube_sparse) {
        const size_t u_rope_stage = align256_modes(static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double)) +
                                    2ull * align256_modes(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float));
        u_max_stage = std::max(u_max_stage, u_rope_stage);
    }
    int32_t u_max_atok = 1;
    for (const auto& ca : uncond_pkg.cond_audios) {
        u_max_atok = std::max(u_max_atok, dims.audio_channels * static_cast<int32_t>(ca.shape[3]));
        u_max_stage = std::max(u_max_stage, align256_modes(ca.numel * sizeof(float)));
    }
    const size_t inner = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim;
    const size_t ffn = static_cast<size_t>(cfg_.ffn_size);
    const size_t tmp_cap =
        align256_modes(static_cast<size_t>(unique_t_count_) * (dims.time_freq_dim + dims.time_hidden_dim + dims.time_embed_dim) * sizeof(float)) +
        align256_modes(static_cast<size_t>(u_txt_alloc) * (2 * hidden + 4 * inner + 3 * ffn) * sizeof(__hip_bfloat16)) +
        align256_modes(static_cast<size_t>(unique_t_count_) * (dims.time_embed_dim + dims.final_modalities * 2 * hidden) * sizeof(__hip_bfloat16)) +
        u_max_stage + (16ull * 1024ull * 1024ull);

    StaticArena tmp_arena;
    if (!tmp_arena.init(tmp_cap)) {
        release_uncond_branch();
        if (err) *err = "Failed allocating temporary staging arena for uncond branch";
        return false;
    }
    H3ModulesWorkspace tmp_mws{};
    if (!non_block_.allocate_workspace(
            tmp_arena, unique_t_count_, u_txt_alloc, u_max_vtok, u_max_atok, tmp_mws, err,
            /*alloc_legacy_proj_scratch=*/false)) {
        release_uncond_branch();
        return false;
    }
    const size_t tmp_mark = tmp_arena.mark();

    // 0. Uncond-branch separate 4x4x4 cube permutation v2 tables (independent seg_offset from Cond)
    if (opts_.cube_sparse) {
        std::vector<H3CubePermSegment> u_cube_segs;
        build_cube_perm_segments_modes(uncond_pkg, dims, u_cube_segs);
        std::vector<int32_t> h_u_perm;
        std::vector<int32_t> h_u_inv_perm;
        build_full_sequence_cube_permutation_v2_modes(uncond_.seq_len, u_cube_segs, h_u_perm, &h_u_inv_perm);
        if (static_cast<int32_t>(h_u_perm.size()) != uncond_.seq_len ||
            static_cast<int32_t>(h_u_inv_perm.size()) != uncond_.seq_len ||
            !io_stage_.h2d(uncond_.d_perm_idx, h_u_perm.data(), static_cast<size_t>(uncond_.seq_len) * sizeof(int32_t), stream_) ||
            !io_stage_.h2d(uncond_.d_inv_perm_idx, h_u_inv_perm.data(), static_cast<size_t>(uncond_.seq_len) * sizeof(int32_t), stream_)) {
            release_uncond_branch();
            if (err) *err = "Failed building/uploading Uncond-branch 4x4x4 cube permutation tables";
            return false;
        }
    }

    // 1. Uncond RoPE
    {
        auto* d_pos = static_cast<double*>(tmp_arena.alloc(static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double), 256));
        if (!d_pos || !io_stage_.h2d(d_pos, uncond_pkg.position_ids, static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double), stream_)) {
            release_uncond_branch();
            if (err) *err = "Uncond RoPE H2D staging failed";
            return false;
        }
        if (opts_.cube_sparse) {
            auto* d_cos_lin = static_cast<float*>(tmp_arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
            auto* d_sin_lin = static_cast<float*>(tmp_arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
            if (!d_cos_lin || !d_sin_lin ||
                !non_block_.forward_rope_from_f64(d_pos, uncond_.seq_len, d_cos_lin, d_sin_lin, stream_)) {
                release_uncond_branch();
                if (err) *err = "Uncond RoPE computation failed";
                return false;
            }
            launch_permute_rows_f32(d_cos_lin, uncond_.d_cos, uncond_.d_perm_idx, uncond_.seq_len, uncond_.seq_len, half_rot, stream_);
            launch_permute_rows_f32(d_sin_lin, uncond_.d_sin, uncond_.d_perm_idx, uncond_.seq_len, uncond_.seq_len, half_rot, stream_);
        } else {
            if (!non_block_.forward_rope_from_f64(d_pos, uncond_.seq_len, uncond_.d_cos, uncond_.d_sin, stream_)) {
                release_uncond_branch();
                if (err) *err = "Uncond RoPE computation failed";
                return false;
            }
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            release_uncond_branch();
            if (err) *err = "Uncond RoPE hipStreamSynchronize failed";
            return false;
        }
    }

    // 2. Uncond static prefix (Text + optional CondVideo + RefAudio via fused Wave32 PatchEmbed)
    for (const auto& s : uncond_pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) continue;
        __hip_bfloat16* dst_seg = uncond_.d_h_static + static_cast<size_t>(s.start) * hidden;
        tmp_arena.reset(tmp_mark);
        if (kind == H3SegmentKind::Text) {
            const int32_t seg_len = s.stop - s.start;
            if (uncond_pkg.text_dim == dims.text_dim) {
                auto* d_txt = static_cast<__hip_bfloat16*>(tmp_arena.alloc(static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), 256));
                if (!d_txt || !io_stage_.h2d(d_txt, uncond_pkg.text_embeds, static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), stream_) ||
                    !non_block_.forward_token_refiner(blas_, d_txt, seg_len, dst_seg, tmp_mws, stream_, err)) {
                    release_uncond_branch();
                    return false;
                }
            } else if (uncond_pkg.text_dim == hidden) {
                if (!io_stage_.h2d(dst_seg, uncond_pkg.text_embeds, static_cast<size_t>(seg_len) * hidden * sizeof(__hip_bfloat16), stream_)) {
                    release_uncond_branch();
                    return false;
                }
            } else {
                release_uncond_branch();
                if (err) *err = "Unsupported uncond text_dim";
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                release_uncond_branch();
                return false;
            }
        } else if (kind == H3SegmentKind::CondVideo) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= uncond_pkg.cond_videos.size()) {
                release_uncond_branch();
                if (err) *err = "Uncond CondVideo sub_index out of range";
                return false;
            }
            const auto& cv = uncond_pkg.cond_videos[static_cast<size_t>(s.sub_index)];
            std::mt19937_64 rng(static_cast<uint64_t>(uncond_pkg.meta.seed));
            std::normal_distribution<float> ndist(0.0f, 1.0f);
            std::vector<float> aug_cv(cv.numel);
            constexpr float kAug = VISUAL_COND_TIMESTEP;
            constexpr float kNoiseScale = 1.0f - kAug;
            for (size_t i = 0; i < cv.numel; ++i) {
                aug_cv[i] = kAug * cv.data[i] + kNoiseScale * ndist(rng);
            }
            auto* d_cv = static_cast<float*>(tmp_arena.alloc(cv.numel * sizeof(float), 256));
            const int32_t cv_seg_len = s.stop - s.start;
            if (!d_cv || !io_stage_.h2d(d_cv, aug_cv.data(), cv.numel * sizeof(float), stream_)) {
                release_uncond_branch();
                return false;
            }
            if (opts_.cube_sparse && cv_seg_len >= 64) {
                if (!non_block_.forward_video_patch_embed_fused_permuted_bf16(
                        d_cv, static_cast<int32_t>(cv.shape[2]),
                        static_cast<int32_t>(cv.shape[3]), static_cast<int32_t>(cv.shape[4]),
                        dst_seg, uncond_.d_perm_idx + s.start, /*perm_index_bias=*/s.start,
                        stream_, err)) {
                    release_uncond_branch();
                    return false;
                }
            } else {
                if (!non_block_.forward_video_patch_embed_fused_bf16(
                        d_cv, static_cast<int32_t>(cv.shape[2]),
                        static_cast<int32_t>(cv.shape[3]), static_cast<int32_t>(cv.shape[4]),
                        dst_seg, stream_, err)) {
                    release_uncond_branch();
                    return false;
                }
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                release_uncond_branch();
                return false;
            }
        } else if (kind == H3SegmentKind::RefAudio) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= uncond_pkg.cond_audios.size()) {
                release_uncond_branch();
                if (err) *err = "Uncond RefAudio sub_index out of range";
                return false;
            }
            const auto& ca = uncond_pkg.cond_audios[static_cast<size_t>(s.sub_index)];
            auto* d_ca = static_cast<float*>(tmp_arena.alloc(ca.numel * sizeof(float), 256));
            if (!d_ca || !io_stage_.h2d(d_ca, ca.data, ca.numel * sizeof(float), stream_) ||
                !non_block_.forward_audio_patch_embed_fused_bf16(
                    d_ca, static_cast<int32_t>(ca.shape[3]), dst_seg, stream_, err) ||
                hipStreamSynchronize(stream_) != hipSuccess) {
                release_uncond_branch();
                return false;
            }
        }
    }
    // Experimental approximate KV reuse is incompatible with CFG > 1 dual-pass sampling.
    if (reuse_rows_ > 0) {
        reuse_rows_ = 0;
        kv_cache_valid_ = false;
        reset_all_graphs();
    }
    update_peak_vram();
    uncond_.ready = true;
    return true;
}

bool H3Model::run_step_branch(
    const H3StepContext& ctx,
    bool is_uncond,
    const float* video_x_host,
    const float* audio_x_host,
    float* v_pred_video_host,
    float* v_pred_audio_host,
    std::string* err)
{
    if (!is_uncond) {
        return run_step(ctx, video_x_host, audio_x_host, v_pred_video_host, v_pred_audio_host, err);
    }
    if (!session_ready_ || !uncond_.ready) {
        if (err) *err = "run_step_branch(is_uncond=true) requires init_uncond_branch()";
        return false;
    }
    const bool need_audio_in = uncond_.has_audio_seg && audio_numel_ > 0 &&
                               audio_x_host != nullptr && !uncond_.locked_audio_embedded;
    const bool need_audio_vel = uncond_.has_audio_seg && !ctx.lock_audio &&
                                v_pred_audio_host != nullptr && audio_numel_ > 0;

    if (need_audio_in) {
        if (!io_stage_.h2d(d_audio_in_, audio_x_host, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D uncond audio_x failed";
            return false;
        }
    }
    if (video_numel_ > 0) {
        if (!io_stage_.h2d(d_video_in_, video_x_host, video_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D uncond video_x failed";
            return false;
        }
    }

    if (!run_step_branch_device(
            ctx, /*is_uncond=*/true,
            d_video_in_, need_audio_in ? d_audio_in_ : nullptr,
            d_video_out_, need_audio_vel ? d_audio_out_ : nullptr,
            /*embed_audio_dynamic=*/need_audio_in,
            /*compute_audio_vel=*/need_audio_vel,
            err)) {
        return false;
    }

    if (video_numel_ > 0) {
        if (!io_stage_.d2h(v_pred_video_host, d_video_out_, video_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H uncond v_pred_video failed";
            return false;
        }
    }
    if (need_audio_vel) {
        if (!io_stage_.d2h(v_pred_audio_host, d_audio_out_, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H uncond v_pred_audio failed";
            return false;
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of uncond run_step_branch";
        return false;
    }
    return true;
}

bool H3Model::sample_mode_runtime(
    const H3DualPassScheduleConfig& sched_cfg,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    const KeyframeReinjectEngine* reinject_engine,
    int32_t* out_model_evals,
    int32_t* out_cond_evals,
    int32_t* out_uncond_evals,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "sample_mode_runtime requires H3Model::init() first";
        return false;
    }
    H3DualPassScheduleConfig sample_cfg = sched_cfg;
    if (sample_cfg.cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
        if (!uncond_.ready) {
            if (err) *err = "CFG > 1.0 requested in sample_mode_runtime without init_uncond_branch()";
            return false;
        }
    }
    if (video_numel_ > 0 && (video_noise == nullptr || video_out == nullptr)) {
        if (err) *err = "sample_mode_runtime: video_noise / video_out must be non-null";
        return false;
    }
    if (audio_numel_ > 0 && audio_out == nullptr) {
        if (err) *err = "sample_mode_runtime: audio_out must be non-null";
        return false;
    }

    H3DualPassScheduleTable sched;
    if (!H3DualPassScheduler::build_schedule(sample_cfg, sched, err)) {
        return false;
    }
    const float sigma_v0 = sched.sigmas_v.front();
    const float sigma_a0 = sched.sigmas_a.front();
    const bool partial_denoise = (sample_cfg.denoise < 0.9999f);

    if (partial_denoise && video_numel_ > 0 && video_init == nullptr) {
        if (err) *err = "sample_mode_runtime: denoise < 1.0 requires non-null video_init";
        return false;
    }
    if ((partial_denoise || sample_cfg.lock_audio) && audio_numel_ > 0 && audio_init == nullptr) {
        if (err) *err = "sample_mode_runtime: denoise < 1.0 or lock_audio=true requires non-null audio_init";
        return false;
    }
    if (!sample_cfg.lock_audio && audio_numel_ > 0 && audio_noise == nullptr) {
        if (err) *err = "sample_mode_runtime: unlocked audio requires non-null audio_noise";
        return false;
    }

    // Track B spark_layer_mask_reuse override check (requires preserve_spark_mask allocated in init_session)
    const int32_t prev_mask_reuse = spark_layer_mask_reuse_;
    if (sample_cfg.spark_layer_mask_reuse >= 2) {
        if (block_ws_.empty() || !block_ws_[0].preserve_spark_mask) {
            if (err) *err = "spark_layer_mask_reuse >= 2 requires H3ModelLoadOptions::spark_layer_mask_reuse >= 2 in init_session";
            return false;
        }
        if (spark_layer_mask_reuse_ != sample_cfg.spark_layer_mask_reuse) {
            spark_layer_mask_reuse_ = sample_cfg.spark_layer_mask_reuse;
            reset_all_graphs();
        }
    }

    const bool has_vid_reinject = (reinject_engine != nullptr && reinject_engine->has_video_guides() && video_numel_ > 0);
    const bool has_aud_reinject = (reinject_engine != nullptr && reinject_engine->has_audio_guides() && audio_numel_ > 0);
    const bool use_locked_audio_preembed = sample_cfg.lock_audio && has_audio_seg_ &&
                                           audio_numel_ > 0 && audio_init != nullptr &&
                                           !has_aud_reinject;
    const bool cfg_active = (sample_cfg.cfg_scale > 1.0f);

    // P0-4: Declare sample_arena BEFORE scope_guard so ~SamplingScopeGuard() syncs streams
    // BEFORE ~StaticArena() frees device memory on any early error return.
    StaticArena sample_arena;

    // RAII guard ensures locked_audio_embedded_, spark_layer_mask_reuse_, and temporary
    // sample_arena pointers on H3Model are cleanly restored/cleared on every exit path.
    struct SamplingScopeGuard {
        H3Model& self;
        int32_t saved_mask_reuse;
        bool changed_locked_audio = false;
        ~SamplingScopeGuard() {
            if (self.stream_ != nullptr) {
                (void)hipStreamSynchronize(self.stream_);
            }
            if (self.kv_dma_stream_ != nullptr) {
                (void)hipStreamSynchronize(self.kv_dma_stream_);
            }
            self.d_fbcache_dyn_[0] = nullptr;
            self.d_fbcache_dyn_[1] = nullptr;
            self.d_fbcache_metrics_ = nullptr;
            self.d_cfg_video_delta_ = nullptr;
            self.d_cfg_audio_delta_ = nullptr;
            self.cfg_delta_valid_ = false;
            if (changed_locked_audio) {
                self.locked_audio_embedded_ = false;
                self.uncond_.locked_audio_embedded = false;
                self.reset_all_graphs();
            }
            if (self.spark_layer_mask_reuse_ != saved_mask_reuse) {
                self.spark_layer_mask_reuse_ = saved_mask_reuse;
                self.reset_all_graphs();
            }
        }
    } scope_guard{*this, prev_mask_reuse, false};

    // Stage B2 fast path: pre-embed locked audio once into d_h_static_ (and uncond_.d_h_static)
    if (use_locked_audio_preembed) {
        const int32_t hidden = non_block_.dims().hidden_size;
        std::memcpy(audio_out, audio_init, audio_numel_ * sizeof(float));
        if (!io_stage_.h2d(d_audio_in_, audio_init, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D locked audio_init failed";
            return false;
        }
        // Verify d_h_static_ was sized to hold audio_seg (opts_.lock_audio == true in init_session)
        if (opts_.lock_audio) {
            if (!non_block_.forward_audio_patch_embed_fused_bf16(
                    d_audio_in_, aud_t_,
                    d_h_static_ + static_cast<size_t>(audio_seg_desc_.start) * hidden,
                    stream_, err)) {
                return false;
            }
            if (uncond_.ready && uncond_.has_audio_seg) {
                if (!non_block_.forward_audio_patch_embed_fused_bf16(
                        d_audio_in_, aud_t_,
                        uncond_.d_h_static + static_cast<size_t>(uncond_.audio_seg.start) * hidden,
                        stream_, err)) {
                    return false;
                }
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after locked audio pre-embed failed";
                return false;
            }
            reset_all_graphs();
            locked_audio_embedded_ = true;
            if (uncond_.ready && uncond_.has_audio_seg) {
                uncond_.locked_audio_embedded = true;
            }
            scope_guard.changed_locked_audio = true;
        }
    }
    const bool audio_preembedded = locked_audio_embedded_;

    // Compute exact device-resident sampling arena capacity (zero per-step H2D/D2H)
    const bool use_unipc = sample_cfg.use_unipc;
    const bool use_abm32 = !use_unipc && sample_cfg.use_abm32;
    if (use_unipc && (!sched.is_unipc || sched.unipc_sched.steps.size() != sched.steps.size())) {
        if (err) *err = "sample_mode_runtime: UniPC schedule build/size mismatch";
        return false;
    }
    if (use_abm32 && (!sched.is_abm32 || sched.abm32_sched.steps.size() != sched.steps.size())) {
        if (err) *err = "sample_mode_runtime: ABM32 schedule build/size mismatch";
        return false;
    }
    const bool need_vel_hist = use_abm32 || use_unipc;
    const bool enable_cfg_cache = cfg_active && (opts_.cfg_cache || sample_cfg.cfg_cache);
    // Red-team hard lock: Stage B2 (opts_.is_pass2_stage == true) strictly disables DC-FBCache (+0 B VRAM).
    const bool enable_dc_fbcache = !opts_.is_pass2_stage &&
                                   (opts_.dc_fbcache || sample_cfg.dc_fbcache) &&
                                   (video_numel_ > 0);
    // Red-team Veto #22: Draft --taylorseer is hard-locked OFF in Stage B2 (is_pass2_stage) and CN steps.
    const bool enable_taylorseer = !opts_.is_pass2_stage &&
                                   (opts_.taylorseer || sample_cfg.taylorseer) &&
                                   (video_numel_ > 0);
    const int32_t eff_cn_cache_stride = std::max<int32_t>(1, std::max(opts_.cn_cache_stride, sample_cfg.cn_cache_stride));
    const bool enable_cn_cache = (eff_cn_cache_stride >= 2) &&
                                 (ctrl_ != nullptr && ctrl_->enabled() && ctrl_->embed_ready()) &&
                                 (video_numel_ > 0);
    const float effective_tvd_beta = (std::isfinite(sample_cfg.tvd_beta) && sample_cfg.tvd_beta > 0.0f)
                                         ? sample_cfg.tvd_beta
                                         : ((std::isfinite(opts_.tvd_beta) && opts_.tvd_beta > 0.0f) ? opts_.tvd_beta : 0.0f);

    const int32_t fb_vid_tok = vid_tokens_;
    const int32_t fb_aud_tok = (!audio_preembedded && has_audio_seg_ && audio_numel_ > 0 && !sample_cfg.lock_audio)
                                   ? aud_tokens_
                                   : 0;
    const int32_t fb_hidden = non_block_.dims().hidden_size;
    const size_t fb_dyn_bytes = enable_dc_fbcache
        ? align256_modes(static_cast<size_t>(fb_vid_tok + fb_aud_tok) * static_cast<size_t>(fb_hidden) * sizeof(__hip_bfloat16))
        : 0ull;

    size_t sample_arena_cap = 0;
    const size_t vid_bytes = align256_modes(std::max<size_t>(video_numel_, 1) * sizeof(float));
    const size_t aud_bytes = align256_modes(std::max<size_t>(audio_numel_, 1) * sizeof(float));

    if (video_numel_ > 0) {
        sample_arena_cap += vid_bytes; // d_video_x
        if (cfg_active) sample_arena_cap += vid_bytes; // d_v_cond_video
        if (enable_cfg_cache) sample_arena_cap += vid_bytes; // d_cfg_video_delta_
        if (need_vel_hist) sample_arena_cap += 2ull * vid_bytes; // d_video_v_hist1, d_video_v_hist2
        if (enable_dc_fbcache) sample_arena_cap += vid_bytes; // d_fbcache_prev_v_video
        if (enable_taylorseer) sample_arena_cap += 3ull * vid_bytes; // d_taylor_v_prev1, d_taylor_v_prev2, d_taylor_v_delta
        if (has_vid_reinject) {
            sample_arena_cap += 3ull * vid_bytes; // d_video_model_in, d_video_clean, d_video_noise
            sample_arena_cap += align256_modes(reinject_engine->video_temporal_mask().size() * sizeof(float));
        }
    }
    if (audio_numel_ > 0 && !audio_preembedded) {
        sample_arena_cap += aud_bytes; // d_audio_x
        if (cfg_active && !sample_cfg.lock_audio) sample_arena_cap += aud_bytes; // d_v_cond_audio
        if (enable_cfg_cache && !sample_cfg.lock_audio) sample_arena_cap += aud_bytes; // d_cfg_audio_delta_
        if (need_vel_hist && !sample_cfg.lock_audio) sample_arena_cap += 2ull * aud_bytes; // d_audio_v_hist1, d_audio_v_hist2
        if (enable_dc_fbcache && !sample_cfg.lock_audio) sample_arena_cap += aud_bytes; // d_fbcache_prev_v_audio
        if (enable_taylorseer && !sample_cfg.lock_audio) sample_arena_cap += 3ull * aud_bytes; // d_taylor_a_prev1/2/delta
        if (has_aud_reinject) {
            sample_arena_cap += 3ull * aud_bytes; // d_audio_model_in, d_audio_clean, d_audio_noise
            sample_arena_cap += align256_modes(reinject_engine->audio_temporal_mask().size() * sizeof(float));
        }
    }
    if (enable_dc_fbcache) {
        sample_arena_cap += 2ull * fb_dyn_bytes; // d_fbcache_dyn_[0..1]
        sample_arena_cap += align256_modes(sizeof(H3DcFbCacheGateMetrics)); // d_fbcache_metrics_
    }
    sample_arena_cap += 4096ull;

    if (!sample_arena.init(sample_arena_cap)) {
        if (err) *err = "Failed allocating device-resident sample_arena";
        return false;
    }

    float* d_video_x = nullptr;
    float* d_v_cond_video = nullptr;
    float* d_video_v_hist1 = nullptr;
    float* d_video_v_hist2 = nullptr;
    float* d_fbcache_prev_v_video = nullptr;
    float* d_taylor_v_prev1 = nullptr;
    float* d_taylor_v_prev2 = nullptr;
    float* d_taylor_v_delta = nullptr;
    float* d_video_model_in = nullptr;
    float* d_video_clean = nullptr;
    float* d_video_noise = nullptr;
    float* d_video_mask_t = nullptr;

    if (video_numel_ > 0) {
        d_video_x = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        if (cfg_active) d_v_cond_video = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        if (enable_cfg_cache) d_cfg_video_delta_ = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        if (need_vel_hist) {
            d_video_v_hist1 = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            d_video_v_hist2 = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        }
        if (enable_dc_fbcache) {
            d_fbcache_prev_v_video = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        }
        if (enable_taylorseer) {
            d_taylor_v_prev1 = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            d_taylor_v_prev2 = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            d_taylor_v_delta = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
        }
        if (!d_video_x || (cfg_active && !d_v_cond_video) ||
            (enable_cfg_cache && !d_cfg_video_delta_) ||
            (need_vel_hist && (!d_video_v_hist1 || !d_video_v_hist2)) ||
            (enable_dc_fbcache && !d_fbcache_prev_v_video) ||
            (enable_taylorseer && (!d_taylor_v_prev1 || !d_taylor_v_prev2 || !d_taylor_v_delta))) {
            if (err) *err = "sample_arena OOM carving video sampling buffers";
            return false;
        }
        if (need_vel_hist) {
            if (hipMemsetAsync(d_video_v_hist1, 0, video_numel_ * sizeof(float), stream_) != hipSuccess ||
                hipMemsetAsync(d_video_v_hist2, 0, video_numel_ * sizeof(float), stream_) != hipSuccess) {
                if (err) *err = "hipMemsetAsync failed initializing video multistep history buffers";
                return false;
            }
        }
        if (has_vid_reinject) {
            if (reinject_engine->video_clean_canvas().size() != video_numel_) {
                if (err) *err = "Video reinject clean canvas size mismatch against video_numel_";
                return false;
            }
            d_video_model_in = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            d_video_clean = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            d_video_noise = static_cast<float*>(sample_arena.alloc(vid_bytes, 256));
            const auto& vmask = reinject_engine->video_temporal_mask();
            d_video_mask_t = static_cast<float*>(sample_arena.alloc(vmask.size() * sizeof(float), 256));
            if (!d_video_model_in || !d_video_clean || !d_video_noise || !d_video_mask_t) {
                if (err) *err = "sample_arena OOM carving video reinject buffers";
                return false;
            }
            if (!io_stage_.h2d(d_video_clean, reinject_engine->video_clean_canvas().data(),
                               video_numel_ * sizeof(float), stream_) ||
                !io_stage_.h2d(d_video_noise, video_noise, video_numel_ * sizeof(float), stream_) ||
                !io_stage_.h2d(d_video_mask_t, vmask.data(), vmask.size() * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D failed for video reinject buffers";
                return false;
            }
        }
        // Initialize d_video_x on device with FP64-acc mixing
        if (partial_denoise && video_init != nullptr) {
            const float* noise_src = d_video_noise;
            if (noise_src == nullptr) {
                if (!io_stage_.h2d(d_video_in_, video_noise, video_numel_ * sizeof(float), stream_)) {
                    if (err) *err = "Pinned H2D video_noise failed";
                    return false;
                }
                noise_src = d_video_in_;
            }
            if (!io_stage_.h2d(d_video_out_, video_init, video_numel_ * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D video_init failed";
                return false;
            }
            launch_init_euler_state_f64acc(noise_src, d_video_out_, d_video_x, video_numel_, sigma_v0, true, stream_);
        } else {
            if (d_video_noise != nullptr) {
                if (hipMemcpyAsync(d_video_x, d_video_noise, video_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D video_noise -> d_video_x failed";
                    return false;
                }
            } else {
                if (!io_stage_.h2d(d_video_x, video_noise, video_numel_ * sizeof(float), stream_)) {
                    if (err) *err = "Pinned H2D video_noise -> d_video_x failed";
                    return false;
                }
            }
        }
    }

    float* d_audio_x = nullptr;
    float* d_v_cond_audio = nullptr;
    float* d_audio_v_hist1 = nullptr;
    float* d_audio_v_hist2 = nullptr;
    float* d_fbcache_prev_v_audio = nullptr;
    float* d_taylor_a_prev1 = nullptr;
    float* d_taylor_a_prev2 = nullptr;
    float* d_taylor_a_delta = nullptr;
    float* d_audio_model_in = nullptr;
    float* d_audio_clean = nullptr;
    float* d_audio_noise = nullptr;
    float* d_audio_mask_l = nullptr;

    if (audio_numel_ > 0 && !audio_preembedded) {
        d_audio_x = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        if (cfg_active && !sample_cfg.lock_audio) {
            d_v_cond_audio = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        }
        if (enable_cfg_cache && !sample_cfg.lock_audio) {
            d_cfg_audio_delta_ = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        }
        if (need_vel_hist && !sample_cfg.lock_audio) {
            d_audio_v_hist1 = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            d_audio_v_hist2 = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        }
        if (enable_dc_fbcache && !sample_cfg.lock_audio) {
            d_fbcache_prev_v_audio = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        }
        if (enable_taylorseer && !sample_cfg.lock_audio) {
            d_taylor_a_prev1 = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            d_taylor_a_prev2 = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            d_taylor_a_delta = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
        }
        if (!d_audio_x || (cfg_active && !sample_cfg.lock_audio && !d_v_cond_audio) ||
            (enable_cfg_cache && !sample_cfg.lock_audio && !d_cfg_audio_delta_) ||
            (need_vel_hist && !sample_cfg.lock_audio && (!d_audio_v_hist1 || !d_audio_v_hist2)) ||
            (enable_dc_fbcache && !sample_cfg.lock_audio && !d_fbcache_prev_v_audio) ||
            (enable_taylorseer && !sample_cfg.lock_audio && (!d_taylor_a_prev1 || !d_taylor_a_prev2 || !d_taylor_a_delta))) {
            if (err) *err = "sample_arena OOM carving audio sampling buffers";
            return false;
        }
        if (need_vel_hist && !sample_cfg.lock_audio) {
            if (hipMemsetAsync(d_audio_v_hist1, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess ||
                hipMemsetAsync(d_audio_v_hist2, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess) {
                if (err) *err = "hipMemsetAsync failed initializing audio multistep history buffers";
                return false;
            }
        }
        if (has_aud_reinject) {
            if (reinject_engine->audio_clean_canvas().size() != audio_numel_) {
                if (err) *err = "Audio reinject clean canvas size mismatch against audio_numel_";
                return false;
            }
            d_audio_model_in = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            d_audio_clean = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            d_audio_noise = static_cast<float*>(sample_arena.alloc(aud_bytes, 256));
            const auto& amask = reinject_engine->audio_temporal_mask();
            d_audio_mask_l = static_cast<float*>(sample_arena.alloc(amask.size() * sizeof(float), 256));
            if (!d_audio_model_in || !d_audio_clean || !d_audio_noise || !d_audio_mask_l) {
                if (err) *err = "sample_arena OOM carving audio reinject buffers";
                return false;
            }
            if (!io_stage_.h2d(d_audio_clean, reinject_engine->audio_clean_canvas().data(),
                               audio_numel_ * sizeof(float), stream_) ||
                !io_stage_.h2d(d_audio_mask_l, amask.data(), amask.size() * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D failed for audio reinject buffers";
                return false;
            }
            if (audio_noise != nullptr) {
                if (!io_stage_.h2d(d_audio_noise, audio_noise, audio_numel_ * sizeof(float), stream_)) {
                    if (err) *err = "Pinned H2D failed for audio_noise";
                    return false;
                }
            } else {
                (void)hipMemsetAsync(d_audio_noise, 0, audio_numel_ * sizeof(float), stream_);
            }
        }
        if (sample_cfg.lock_audio) {
            if (!io_stage_.h2d(d_audio_x, audio_init, audio_numel_ * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D locked audio_init -> d_audio_x failed";
                return false;
            }
        } else if (partial_denoise && audio_init != nullptr) {
            const float* a_noise_src = d_audio_noise;
            if (a_noise_src == nullptr) {
                if (!io_stage_.h2d(d_audio_in_, audio_noise, audio_numel_ * sizeof(float), stream_)) {
                    if (err) *err = "Pinned H2D audio_noise failed";
                    return false;
                }
                a_noise_src = d_audio_in_;
            }
            if (!io_stage_.h2d(d_audio_out_, audio_init, audio_numel_ * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D audio_init failed";
                return false;
            }
            launch_init_euler_state_f64acc(a_noise_src, d_audio_out_, d_audio_x, audio_numel_, sigma_a0, true, stream_);
        } else {
            if (d_audio_noise != nullptr) {
                if (hipMemcpyAsync(d_audio_x, d_audio_noise, audio_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D audio_noise -> d_audio_x failed";
                    return false;
                }
            } else {
                if (!io_stage_.h2d(d_audio_x, audio_noise, audio_numel_ * sizeof(float), stream_)) {
                    if (err) *err = "Pinned H2D audio_noise -> d_audio_x failed";
                    return false;
                }
            }
        }
    }

    if (enable_dc_fbcache) {
        d_fbcache_dyn_[0] = static_cast<__hip_bfloat16*>(sample_arena.alloc(fb_dyn_bytes, 256));
        d_fbcache_dyn_[1] = static_cast<__hip_bfloat16*>(sample_arena.alloc(fb_dyn_bytes, 256));
        d_fbcache_metrics_ = static_cast<H3DcFbCacheGateMetrics*>(
            sample_arena.alloc(sizeof(H3DcFbCacheGateMetrics), 256));
        if (!d_fbcache_dyn_[0] || !d_fbcache_dyn_[1] || !d_fbcache_metrics_) {
            if (err) *err = "sample_arena OOM carving DC-FBCache buffers";
            return false;
        }
        if (h_fbcache_metrics_pinned_ == nullptr) {
            if (hipHostMalloc(reinterpret_cast<void**>(&h_fbcache_metrics_pinned_),
                              sizeof(H3DcFbCacheGateMetrics)) != hipSuccess) {
                if (err) *err = "hipHostMalloc failed for h_fbcache_metrics_pinned_";
                return false;
            }
        }
        *h_fbcache_metrics_pinned_ = H3DcFbCacheGateMetrics{};
    }
    cfg_delta_valid_ = false;
    cn_resid_cache_valid_ = false;
    cn_resid_cache_step_ = -1;
    taylor_prev_valid_ = false;

    // Track A+ --cn-cache-stride 2 residual cache arena (0 B allocated when stride == 1)
    float* d_cn_prev_v_video = nullptr;
    float* d_cn_delta_v_video = nullptr;
    if (enable_cn_cache) {
        const size_t cn_cache_bytes = 2ull * vid_bytes + 4096ull;
        if (cn_resid_cache_arena_.capacity() < cn_cache_bytes) {
            cn_resid_cache_arena_.release();
            if (!cn_resid_cache_arena_.init(cn_cache_bytes)) {
                if (err) *err = "Failed allocating cn_resid_cache_arena_";
                return false;
            }
        } else {
            cn_resid_cache_arena_.reset(0);
        }
        d_cn_prev_v_video = static_cast<float*>(cn_resid_cache_arena_.alloc(vid_bytes, 256));
        d_cn_delta_v_video = static_cast<float*>(cn_resid_cache_arena_.alloc(vid_bytes, 256));
        d_cn_resid_scale_ = d_cn_prev_v_video;
        d_cn_resid_q_i8_ = reinterpret_cast<int8_t*>(d_cn_delta_v_video);
        if (!d_cn_prev_v_video || !d_cn_delta_v_video) {
            if (err) *err = "cn_resid_cache_arena_ OOM carving CN stride-2 residual buffers";
            return false;
        }
    }

    // Clear non-finite sentinel once before sampling loop
    if (hipMemsetAsync(d_nan_flag_, 0, sizeof(uint32_t), stream_) != hipSuccess) {
        if (err) *err = "hipMemsetAsync d_nan_flag_ failed";
        return false;
    }

    int32_t cond_n = 0;
    int32_t uncond_n = 0;
    int32_t total_evals = 0;

    // v0.5.0 CFG Uncond Reuse & DC-FBCache + UniPC true-node tracking state
    bool prev_ctrl_active = false;
    int32_t consec_cfg_reuses = 0;
    int fb_prev_slot = 0;
    bool fb_has_prev = false;
    int32_t fb_consec_skips = 0;
    bool fb_had_skip_v = false;
    bool fb_had_skip_a = false;
    int32_t fb_true_steps_since_skip_v = 0;
    int32_t fb_true_steps_since_skip_a = 0;
    int32_t taylor_true_hist = 0;
    int32_t taylor_consec_skips = 0;
    double taylor_prev_b1 = 0.0;
    double taylor_prev_b2 = 0.0;
    double unipc_b_prev_v = 0.0;
    double unipc_b_prev2_v = 0.0;
    int32_t unipc_avail_hist_v = 0;
    double unipc_b_prev_a = 0.0;
    double unipc_b_prev2_a = 0.0;
    int32_t unipc_avail_hist_a = 0;

    // -------------------------------------------------------------------------
    // Device-resident Flow-Matching Euler + CFG + KeyframeReinject loop
    // Zero per-step host syncs, zero per-step latent H2D/D2H, zero hipMemGetInfo
    // -------------------------------------------------------------------------
    for (const auto& sp : sched.steps) {
        if (sp.step < 0 || sp.step >= static_cast<int32_t>(t_sched.step_maps.size())) {
            if (err) *err = "Step index out of range in sample_mode_runtime";
            return false;
        }

        const float* d_vx_in = d_video_x;
        if (has_vid_reinject) {
            launch_reinject_video_forward_f64acc(
                d_video_x, d_video_clean, d_video_noise, d_video_mask_t, d_video_model_in,
                reinject_engine->video_channels(), reinject_engine->video_frames(),
                reinject_engine->video_height(), reinject_engine->video_width(),
                sp.sigma_v, stream_);
            d_vx_in = d_video_model_in;
        }

        const float* d_ax_in = audio_preembedded ? nullptr : d_audio_x;
        if (has_aud_reinject) {
            launch_reinject_audio_forward_f64acc(
                d_audio_x, d_audio_clean, d_audio_noise, d_audio_mask_l, d_audio_model_in,
                reinject_engine->audio_channels() * reinject_engine->audio_stereo_channels(),
                reinject_engine->audio_length(), sp.sigma_a, sp.lock_audio, stream_);
            d_ax_in = d_audio_model_in;
        }

        H3StepContext sctx{};
        sctx.step = sp.step;
        sctx.total_steps = sp.total_steps;
        sctx.use_spark = sp.use_spark;
        sctx.spark_topk = sp.spark_topk;
        sctx.lock_audio = sp.lock_audio;
        sctx.reuse_kv = sample_cfg.reuse_kv;
        sctx.tmap = t_sched.step_maps[static_cast<size_t>(sp.step)];

        const bool want_aud_vel = !sp.lock_audio && has_audio_seg_ && audio_numel_ > 0;
        float* d_vc_v = sp.need_uncond_pass ? d_v_cond_video : d_video_out_;
        float* d_vc_a = want_aud_vel ? (sp.need_uncond_pass ? d_v_cond_audio : d_audio_out_) : nullptr;

        const bool curr_ctrl_active = (ctrl_ != nullptr && ctrl_->enabled() && ctrl_->embed_ready() &&
                                       ctrl_->is_step_active(sp.step));
        const bool ctrl_transition = (sp.step > 0) && (curr_ctrl_active != prev_ctrl_active);
        const bool is_first_step = (sp.step == 0);
        const bool is_final_step = (sp.step == sp.total_steps - 1);
        const bool can_reuse_uncond = sp.need_uncond_pass && enable_cfg_cache && cfg_delta_valid_ &&
                                      !is_first_step && !is_final_step && !ctrl_transition &&
                                      (consec_cfg_reuses < 1);

        // v0.5.0 Opt-in 544p B1 DC-FBCache (strictly OFF in Stage B2 / dense / CN / first / last / consecutive)
        bool step_skipped_fbcache = false;
        int fb_curr_slot = 0;
        if (enable_dc_fbcache) {
            fb_curr_slot = fb_has_prev ? (fb_prev_slot ^ 1) : 0;
            if (!non_block_.forward_video_patch_embed_fused_bf16(
                    d_vx_in, vid_t_, vid_h_, vid_w_,
                    d_fbcache_dyn_[fb_curr_slot], stream_, err)) {
                return false;
            }
            if (fb_aud_tok > 0 && d_ax_in != nullptr) {
                if (!non_block_.forward_audio_patch_embed_fused_bf16(
                        d_ax_in, aud_t_,
                        d_fbcache_dyn_[fb_curr_slot] + static_cast<size_t>(fb_vid_tok) * fb_hidden,
                        stream_, err)) {
                    return false;
                }
            }
            const bool fb_eligible = sp.use_spark && !curr_ctrl_active && !is_first_step && !is_final_step &&
                                     fb_has_prev && (fb_consec_skips < 1) && !sp.need_uncond_pass;
            if (fb_eligible) {
                launch_dc_fbcache_drift_gate_bf16(
                    d_fbcache_dyn_[fb_curr_slot],
                    d_fbcache_dyn_[fb_prev_slot],
                    fb_vid_tok, fb_aud_tok, fb_hidden,
                    /*brick16_thresh=*/0.14f,
                    /*p995_thresh=*/0.22f,
                    /*audio_thresh=*/0.040f,
                    d_fbcache_metrics_, stream_);
                if (hipMemcpyAsync(h_fbcache_metrics_pinned_, d_fbcache_metrics_,
                                   sizeof(H3DcFbCacheGateMetrics), hipMemcpyDeviceToHost, stream_) != hipSuccess ||
                    hipStreamSynchronize(stream_) != hipSuccess) {
                    if (err) *err = "DC-FBCache drift gate D2H/sync failed";
                    return false;
                }
                if (h_fbcache_metrics_pinned_->pass_flag != 0u) {
                    step_skipped_fbcache = true;
                    if (hipMemcpyAsync(d_vc_v, d_fbcache_prev_v_video, video_numel_ * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (err) *err = "DC-FBCache D2D video velocity reuse failed";
                        return false;
                    }
                    if (want_aud_vel && d_fbcache_prev_v_audio != nullptr) {
                        if (hipMemcpyAsync(d_vc_a, d_fbcache_prev_v_audio, audio_numel_ * sizeof(float),
                                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                            if (err) *err = "DC-FBCache D2D audio velocity reuse failed";
                            return false;
                        }
                    }
                    ++fb_consec_skips;
                    fb_had_skip_v = true;
                    fb_had_skip_a = true;
                    fb_true_steps_since_skip_v = 0;
                    fb_true_steps_since_skip_a = 0;
                }
            }
        }

        // v0.6.0 Wave 3: Draft --taylorseer (hard-locked OFF in Stage B2, CN steps, Dense steps, step<2, final step)
        const bool is_pinned_or_reset_step =
            (use_unipc && (sched.unipc_sched.steps[static_cast<size_t>(sp.step)].is_pinned_knot ||
                           sched.unipc_sched.steps[static_cast<size_t>(sp.step)].video.reset_history)) ||
            (use_abm32 && (sched.abm32_sched.steps[static_cast<size_t>(sp.step)].is_pinned_knot ||
                           sched.abm32_sched.steps[static_cast<size_t>(sp.step)].video.reset_history));
        const double step_b_clock = use_unipc
                                        ? sched.unipc_sched.steps[static_cast<size_t>(sp.step)].b
                                        : (use_abm32 ? sched.abm32_sched.steps[static_cast<size_t>(sp.step)].b
                                                     : base_clock_from_sigma(sp.sigma_v, sample_cfg.shift_v));
        if (curr_ctrl_active || is_pinned_or_reset_step) {
            taylor_prev_valid_ = false;
            taylor_true_hist = 0;
            taylor_consec_skips = 0;
        }
        bool step_skipped_taylor = false;
        if (enable_taylorseer && !step_skipped_fbcache &&
            !opts_.is_pass2_stage && !curr_ctrl_active && sp.use_spark &&
            sp.step >= 2 && (sp.step + 1 < sp.total_steps) && !sp.need_uncond_pass &&
            !is_pinned_or_reset_step && taylor_prev_valid_ && (taylor_consec_skips < 1) &&
            ((sp.step & 1) == 1)) {
            const double denom = taylor_prev_b1 - taylor_prev_b2;
            float extrap_r = 0.0f;
            if (std::abs(denom) > 1e-7) {
                extrap_r = static_cast<float>(std::clamp((step_b_clock - taylor_prev_b1) / denom, -0.5, 1.0));
            }
            launch_cfg_euler_step_f64acc(
                d_taylor_v_delta, d_taylor_v_prev1, d_taylor_v_prev2, nullptr,
                video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                d_nan_flag_, stream_);
            launch_cfg_euler_step_f64acc(
                d_vc_v, d_taylor_v_prev1, d_taylor_v_delta, nullptr,
                video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/0.0f, /*sigma_next=*/extrap_r,
                d_nan_flag_, stream_);
            if (want_aud_vel && d_taylor_a_prev1 != nullptr && d_taylor_a_prev2 != nullptr && d_taylor_a_delta != nullptr) {
                launch_cfg_euler_step_f64acc(
                    d_taylor_a_delta, d_taylor_a_prev1, d_taylor_a_prev2, nullptr,
                    audio_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                    d_nan_flag_, stream_);
                launch_cfg_euler_step_f64acc(
                    d_vc_a, d_taylor_a_prev1, d_taylor_a_delta, nullptr,
                    audio_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/0.0f, /*sigma_next=*/extrap_r,
                    d_nan_flag_, stream_);
            }
            step_skipped_taylor = true;
            ++taylor_consec_skips;
            fb_had_skip_v = true;
            fb_had_skip_a = true;
            fb_true_steps_since_skip_v = 0;
            fb_true_steps_since_skip_a = 0;
        }

        const bool step_skipped_any = step_skipped_fbcache || step_skipped_taylor;
        if (!step_skipped_any) {
            // v0.6.0 Wave 3: Track A+ --cn-cache-stride 2 (Red-team guardrail: forbidden on first/final/Dense/pinned/CN-handoff)
            const bool next_ctrl_active = (ctrl_ != nullptr && ctrl_->enabled() && ctrl_->embed_ready() &&
                                           (sp.step + 1 < sp.total_steps) && ctrl_->is_step_active(sp.step + 1));
            const bool ctrl_end_handoff = curr_ctrl_active && !next_ctrl_active;
            const bool can_reuse_cn_step =
                enable_cn_cache && curr_ctrl_active && !sp.need_uncond_pass &&
                !is_first_step && !is_final_step && sp.use_spark &&
                !is_pinned_or_reset_step && !ctrl_transition && !ctrl_end_handoff &&
                cn_resid_cache_valid_ && (cn_resid_cache_step_ >= 0) &&
                ((sp.step - cn_resid_cache_step_) < eff_cn_cache_stride);

            ++cond_n;
            ++total_evals;
            if (can_reuse_cn_step) {
                H3ControlNetGpu* saved_ctrl = ctrl_;
                ctrl_ = nullptr;
                const bool ok_step = run_step_branch_device(
                    sctx, /*is_uncond=*/false,
                    d_vx_in, d_ax_in,
                    d_vc_v, d_vc_a,
                    /*embed_audio_dynamic=*/!audio_preembedded,
                    /*compute_audio_vel=*/want_aud_vel,
                    err);
                ctrl_ = saved_ctrl;
                if (!ok_step) {
                    return false;
                }
                const float cn_blend = std::clamp(0.30f * ctrl_->strength(), 0.0f, 0.50f);
                if (cn_blend > 0.0f && d_cn_prev_v_video != nullptr && d_cn_delta_v_video != nullptr) {
                    launch_cfg_euler_step_f64acc(
                        d_cn_delta_v_video, d_cn_prev_v_video, d_vc_v, nullptr,
                        video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                        d_nan_flag_, stream_);
                    launch_cfg_euler_step_f64acc(
                        d_vc_v, d_vc_v, d_cn_delta_v_video, nullptr,
                        video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/0.0f, /*sigma_next=*/cn_blend,
                        d_nan_flag_, stream_);
                }
            } else {
                if (!run_step_branch_device(
                        sctx, /*is_uncond=*/false,
                        d_vx_in, d_ax_in,
                        d_vc_v, d_vc_a,
                        /*embed_audio_dynamic=*/!audio_preembedded,
                        /*compute_audio_vel=*/want_aud_vel,
                        err)) {
                    return false;
                }
                if (enable_cn_cache) {
                    if (curr_ctrl_active && d_cn_prev_v_video != nullptr) {
                        if (hipMemcpyAsync(d_cn_prev_v_video, d_vc_v, video_numel_ * sizeof(float),
                                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                            if (err) *err = "CN stride-2 D2D velocity snapshot failed";
                            return false;
                        }
                        cn_resid_cache_valid_ = true;
                        cn_resid_cache_step_ = sp.step;
                    } else {
                        cn_resid_cache_valid_ = false;
                        cn_resid_cache_step_ = -1;
                    }
                }
            }
            if (enable_taylorseer && !curr_ctrl_active) {
                if (taylor_true_hist >= 1) {
                    if (hipMemcpyAsync(d_taylor_v_prev2, d_taylor_v_prev1, video_numel_ * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (err) *err = "TaylorSeer D2D prev1->prev2 video copy failed";
                        return false;
                    }
                    if (want_aud_vel && d_taylor_a_prev1 != nullptr && d_taylor_a_prev2 != nullptr) {
                        if (hipMemcpyAsync(d_taylor_a_prev2, d_taylor_a_prev1, audio_numel_ * sizeof(float),
                                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                            if (err) *err = "TaylorSeer D2D prev1->prev2 audio copy failed";
                            return false;
                        }
                    }
                    taylor_prev_b2 = taylor_prev_b1;
                }
                if (hipMemcpyAsync(d_taylor_v_prev1, d_vc_v, video_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "TaylorSeer D2D video velocity snapshot failed";
                    return false;
                }
                if (want_aud_vel && d_taylor_a_prev1 != nullptr) {
                    if (hipMemcpyAsync(d_taylor_a_prev1, d_vc_a, audio_numel_ * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (err) *err = "TaylorSeer D2D audio velocity snapshot failed";
                        return false;
                    }
                }
                taylor_prev_b1 = step_b_clock;
                taylor_true_hist = std::min<int32_t>(taylor_true_hist + 1, 2);
                taylor_prev_valid_ = (taylor_true_hist >= 2);
                taylor_consec_skips = 0;
            }
            if (enable_dc_fbcache) {
                if (hipMemcpyAsync(d_fbcache_prev_v_video, d_vc_v, video_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "DC-FBCache D2D video velocity snapshot failed";
                    return false;
                }
                if (want_aud_vel && d_fbcache_prev_v_audio != nullptr) {
                    if (hipMemcpyAsync(d_fbcache_prev_v_audio, d_vc_a, audio_numel_ * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (err) *err = "DC-FBCache D2D audio velocity snapshot failed";
                        return false;
                    }
                }
                fb_prev_slot = fb_curr_slot;
                fb_has_prev = true;
                fb_consec_skips = 0;
            }
        }

        if (sp.need_uncond_pass) {
            if (can_reuse_uncond) {
                // Synthesize d_video_out_ = d_vc_v - d_cfg_video_delta_ on device (FP64, zero host sync)
                if (video_numel_ > 0 && d_cfg_video_delta_ != nullptr) {
                    launch_cfg_euler_step_f64acc(
                        d_video_out_, d_vc_v, d_cfg_video_delta_, nullptr,
                        video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                        d_nan_flag_, stream_);
                }
                if (want_aud_vel && d_cfg_audio_delta_ != nullptr) {
                    launch_cfg_euler_step_f64acc(
                        d_audio_out_, d_vc_a, d_cfg_audio_delta_, nullptr,
                        audio_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                        d_nan_flag_, stream_);
                }
                ++consec_cfg_reuses;
            } else {
                H3StepContext uctx = sctx;
                uctx.reuse_kv = false;
                ++uncond_n;
                ++total_evals;
                if (!run_step_branch_device(
                        uctx, /*is_uncond=*/true,
                        d_vx_in, d_ax_in,
                        d_video_out_, want_aud_vel ? d_audio_out_ : nullptr,
                        /*embed_audio_dynamic=*/!audio_preembedded,
                        /*compute_audio_vel=*/want_aud_vel,
                        err)) {
                    return false;
                }
                if (enable_cfg_cache) {
                    if (video_numel_ > 0 && d_cfg_video_delta_ != nullptr) {
                        launch_cfg_euler_step_f64acc(
                            d_cfg_video_delta_, d_vc_v, d_video_out_, nullptr,
                            video_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                            d_nan_flag_, stream_);
                    }
                    if (want_aud_vel && d_cfg_audio_delta_ != nullptr) {
                        launch_cfg_euler_step_f64acc(
                            d_cfg_audio_delta_, d_vc_a, d_audio_out_, nullptr,
                            audio_numel_, /*cfg_scale=*/1.0f, /*sigma_cur=*/1.0f, /*sigma_next=*/0.0f,
                            d_nan_flag_, stream_);
                    }
                    cfg_delta_valid_ = true;
                    consec_cfg_reuses = 0;
                }
            }
        }
        prev_ctrl_active = curr_ctrl_active;

        const bool step_update_history = !step_skipped_any;

        if (use_unipc) {
            const H3UniPcStepPlan& u_sp = sched.unipc_sched.steps[static_cast<size_t>(sp.step)];
            if (video_numel_ > 0) {
                if (u_sp.video.reset_history && sp.step > 0) {
                    if (hipMemsetAsync(d_video_v_hist1, 0, video_numel_ * sizeof(float), stream_) != hipSuccess ||
                        hipMemsetAsync(d_video_v_hist2, 0, video_numel_ * sizeof(float), stream_) != hipSuccess) {
                        if (err) *err = "hipMemsetAsync failed resetting video UniPC history at pinned knot";
                        return false;
                    }
                    unipc_avail_hist_v = 0;
                    fb_had_skip_v = false;
                    fb_true_steps_since_skip_v = 0;
                }
                StepUniPcCoeffs v_coeffs = u_sp.video;
                if (step_skipped_any) {
                    v_coeffs = reintegrate_unipc_true_nodes(
                        u_sp.b, u_sp.b_next, unipc_b_prev_v, unipc_b_prev2_v,
                        sample_cfg.shift_v, /*avail_history=*/0, is_final_step);
                } else if (fb_had_skip_v) {
                    v_coeffs = reintegrate_unipc_true_nodes(
                        u_sp.b, u_sp.b_next, unipc_b_prev_v, unipc_b_prev2_v,
                        sample_cfg.shift_v, unipc_avail_hist_v, is_final_step);
                }
                const size_t v_inner_stride = has_vid_reinject
                    ? (static_cast<size_t>(reinject_engine->video_height()) *
                       static_cast<size_t>(reinject_engine->video_width()))
                    : 0u;
                const size_t v_mask_len = has_vid_reinject
                    ? static_cast<size_t>(reinject_engine->video_frames())
                    : 0u;
                launch_cfg_unipc_step_f64acc(
                    d_video_x,
                    has_vid_reinject ? d_video_model_in : nullptr,
                    d_vc_v,
                    sp.need_uncond_pass ? d_video_out_ : nullptr,
                    d_video_v_hist1,
                    d_video_v_hist2,
                    video_numel_,
                    non_block_.dims().video_channels,
                    vid_h_ * vid_w_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    static_cast<double>(v_coeffs.c0),
                    static_cast<double>(v_coeffs.c1),
                    static_cast<double>(v_coeffs.c2),
                    static_cast<double>(v_coeffs.dt_euler),
                    step_update_history,
                    effective_tvd_beta,
                    has_vid_reinject ? d_video_mask_t : nullptr,
                    v_inner_stride,
                    v_mask_len,
                    d_nan_flag_, stream_);
                if (step_update_history) {
                    unipc_b_prev2_v = unipc_b_prev_v;
                    unipc_b_prev_v = u_sp.b;
                    unipc_avail_hist_v = std::min<int32_t>(unipc_avail_hist_v + 1, 2);
                    // Fix sticky fb_had_skip bug: restore full scheduled higher-order UniC after 2 consecutive true steps.
                    if (fb_had_skip_v) {
                        ++fb_true_steps_since_skip_v;
                        if (fb_true_steps_since_skip_v >= 2) {
                            fb_had_skip_v = false;
                            fb_true_steps_since_skip_v = 0;
                        }
                    }
                }
            }
            if (want_aud_vel) {
                if (u_sp.audio.reset_history && sp.step > 0) {
                    if (hipMemsetAsync(d_audio_v_hist1, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess ||
                        hipMemsetAsync(d_audio_v_hist2, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess) {
                        if (err) *err = "hipMemsetAsync failed resetting audio UniPC history at pinned knot";
                        return false;
                    }
                    unipc_avail_hist_a = 0;
                    fb_had_skip_a = false;
                    fb_true_steps_since_skip_a = 0;
                }
                StepUniPcCoeffs a_coeffs = u_sp.audio;
                if (step_skipped_any) {
                    a_coeffs = reintegrate_unipc_true_nodes(
                        u_sp.b, u_sp.b_next, unipc_b_prev_a, unipc_b_prev2_a,
                        sample_cfg.shift_a, /*avail_history=*/0, is_final_step);
                } else if (fb_had_skip_a) {
                    a_coeffs = reintegrate_unipc_true_nodes(
                        u_sp.b, u_sp.b_next, unipc_b_prev_a, unipc_b_prev2_a,
                        sample_cfg.shift_a, unipc_avail_hist_a, is_final_step);
                }
                const size_t a_inner_stride = has_aud_reinject ? 1u : 0u;
                const size_t a_mask_len = has_aud_reinject
                    ? static_cast<size_t>(reinject_engine->audio_length())
                    : 0u;
                launch_cfg_unipc_step_f64acc(
                    d_audio_x,
                    has_aud_reinject ? d_audio_model_in : nullptr,
                    d_vc_a,
                    sp.need_uncond_pass ? d_audio_out_ : nullptr,
                    d_audio_v_hist1,
                    d_audio_v_hist2,
                    audio_numel_,
                    non_block_.dims().audio_patch_dim,
                    non_block_.dims().audio_channels * aud_t_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    static_cast<double>(a_coeffs.c0),
                    static_cast<double>(a_coeffs.c1),
                    static_cast<double>(a_coeffs.c2),
                    static_cast<double>(a_coeffs.dt_euler),
                    step_update_history,
                    /*tvd_beta=*/0.0f,
                    has_aud_reinject ? d_audio_mask_l : nullptr,
                    a_inner_stride,
                    a_mask_len,
                    d_nan_flag_, stream_);
                if (step_update_history) {
                    unipc_b_prev2_a = unipc_b_prev_a;
                    unipc_b_prev_a = u_sp.b;
                    unipc_avail_hist_a = std::min<int32_t>(unipc_avail_hist_a + 1, 2);
                    if (fb_had_skip_a) {
                        ++fb_true_steps_since_skip_a;
                        if (fb_true_steps_since_skip_a >= 2) {
                            fb_had_skip_a = false;
                            fb_true_steps_since_skip_a = 0;
                        }
                    }
                }
            }
        } else if (use_abm32) {
            const H3Abm32StepPlan& abm_sp = sched.abm32_sched.steps[static_cast<size_t>(sp.step)];
            if (video_numel_ > 0) {
                if (abm_sp.video.reset_history && sp.step > 0) {
                    if (hipMemsetAsync(d_video_v_hist1, 0, video_numel_ * sizeof(float), stream_) != hipSuccess ||
                        hipMemsetAsync(d_video_v_hist2, 0, video_numel_ * sizeof(float), stream_) != hipSuccess) {
                        if (err) *err = "hipMemsetAsync failed resetting video ABM32 history at pinned knot";
                        return false;
                    }
                }
                const size_t v_inner_stride = has_vid_reinject
                    ? (static_cast<size_t>(reinject_engine->video_height()) *
                       static_cast<size_t>(reinject_engine->video_width()))
                    : 0u;
                const size_t v_mask_len = has_vid_reinject
                    ? static_cast<size_t>(reinject_engine->video_frames())
                    : 0u;
                launch_cfg_abm32_pec_step_f64acc(
                    d_video_x,
                    has_vid_reinject ? d_video_model_in : nullptr,
                    d_vc_v,
                    sp.need_uncond_pass ? d_video_out_ : nullptr,
                    d_video_v_hist1,
                    d_video_v_hist2,
                    video_numel_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    static_cast<double>(step_skipped_fbcache ? abm_sp.video.dt_euler : abm_sp.video.c0),
                    static_cast<double>(step_skipped_fbcache ? 0.0f : abm_sp.video.c1),
                    static_cast<double>(step_skipped_fbcache ? 0.0f : abm_sp.video.c2),
                    static_cast<double>(abm_sp.video.dt_euler),
                    step_update_history,
                    has_vid_reinject ? d_video_mask_t : nullptr,
                    v_inner_stride,
                    v_mask_len,
                    d_nan_flag_, stream_);
            }
            if (want_aud_vel) {
                if (abm_sp.audio.reset_history && sp.step > 0) {
                    if (hipMemsetAsync(d_audio_v_hist1, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess ||
                        hipMemsetAsync(d_audio_v_hist2, 0, audio_numel_ * sizeof(float), stream_) != hipSuccess) {
                        if (err) *err = "hipMemsetAsync failed resetting audio ABM32 history at pinned knot";
                        return false;
                    }
                }
                const size_t a_inner_stride = has_aud_reinject ? 1u : 0u;
                const size_t a_mask_len = has_aud_reinject
                    ? static_cast<size_t>(reinject_engine->audio_length())
                    : 0u;
                launch_cfg_abm32_pec_step_f64acc(
                    d_audio_x,
                    has_aud_reinject ? d_audio_model_in : nullptr,
                    d_vc_a,
                    sp.need_uncond_pass ? d_audio_out_ : nullptr,
                    d_audio_v_hist1,
                    d_audio_v_hist2,
                    audio_numel_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    static_cast<double>(step_skipped_fbcache ? abm_sp.audio.dt_euler : abm_sp.audio.c0),
                    static_cast<double>(step_skipped_fbcache ? 0.0f : abm_sp.audio.c1),
                    static_cast<double>(step_skipped_fbcache ? 0.0f : abm_sp.audio.c2),
                    static_cast<double>(abm_sp.audio.dt_euler),
                    step_update_history,
                    has_aud_reinject ? d_audio_mask_l : nullptr,
                    a_inner_stride,
                    a_mask_len,
                    d_nan_flag_, stream_);
            }
        } else {
            if (video_numel_ > 0) {
                launch_cfg_euler_step_f64acc(
                    d_video_x,
                    has_vid_reinject ? d_video_model_in : nullptr,
                    d_vc_v,
                    sp.need_uncond_pass ? d_video_out_ : nullptr,
                    video_numel_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    sp.sigma_v, sp.sigma_v_next,
                    d_nan_flag_, stream_);
            }
            if (want_aud_vel) {
                launch_cfg_euler_step_f64acc(
                    d_audio_x,
                    has_aud_reinject ? d_audio_model_in : nullptr,
                    d_vc_a,
                    sp.need_uncond_pass ? d_audio_out_ : nullptr,
                    audio_numel_,
                    sp.need_uncond_pass ? sample_cfg.cfg_scale : 1.0f,
                    sp.sigma_a, sp.sigma_a_next,
                    d_nan_flag_, stream_);
            }
        }

        if (has_vid_reinject) {
            launch_writeback_video_post_step_f64acc(
                d_video_x, d_video_clean, d_video_mask_t,
                reinject_engine->video_channels(), reinject_engine->video_frames(),
                reinject_engine->video_height(), reinject_engine->video_width(),
                stream_);
        }
        if (has_aud_reinject) {
            launch_writeback_audio_post_step_f64acc(
                d_audio_x, d_audio_clean, d_audio_mask_l,
                reinject_engine->audio_channels() * reinject_engine->audio_stereo_channels(),
                reinject_engine->audio_length(), sp.lock_audio, stream_);
        }
    }

    // Single end-of-loop non-finite check + one-shot pinned D2H
    if (hipMemcpyAsync(h_nan_flag_pinned_, d_nan_flag_, sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of device-resident sampling loop";
        return false;
    }
    if (*h_nan_flag_pinned_ != 0u) {
        if (err) *err = "Non-finite value detected in device-resident CFG/Euler update";
        return false;
    }

    // Keep final denoised latents resident in d_video_out_ / d_audio_out_ for zero-copy Stage C/D accessors.
    if (video_numel_ > 0 && d_video_out_ != nullptr && d_video_out_ != d_video_x) {
        if (hipMemcpyAsync(d_video_out_, d_video_x, video_numel_ * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            if (err) *err = "D2D mirror final video latent to d_video_out_ failed";
            return false;
        }
    }
    if (audio_numel_ > 0 && !audio_preembedded && d_audio_out_ != nullptr && d_audio_out_ != d_audio_x) {
        if (hipMemcpyAsync(d_audio_out_, d_audio_x, audio_numel_ * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            if (err) *err = "D2D mirror final audio latent to d_audio_out_ failed";
            return false;
        }
    }
    if (video_numel_ > 0) {
        if (!io_stage_.d2h(video_out, d_video_x, video_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H final video_out failed";
            return false;
        }
    }
    if (audio_numel_ > 0 && !audio_preembedded) {
        if (!io_stage_.d2h(audio_out, d_audio_x, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H final audio_out failed";
            return false;
        }
    }

    update_peak_vram();
    if (out_model_evals) *out_model_evals = total_evals;
    if (out_cond_evals) *out_cond_evals = cond_n;
    if (out_uncond_evals) *out_uncond_evals = uncond_n;
    return true;
}

} // namespace r9700::models::h3

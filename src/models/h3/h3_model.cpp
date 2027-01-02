#include "models/h3/h3_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sys/mman.h>

namespace r9700::models::h3 {

namespace {

constexpr int32_t kModTagVisual = 0;
constexpr int32_t kModTagText   = 1;
constexpr int32_t kModTagAudio  = 2;

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

void build_cube_perm_segments_from_pkg(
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

void build_full_sequence_cube_permutation_v2(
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

inline uint16_t f32_to_bf16_rne_u16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_u16_to_f32_host(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void scale_bf16_vec_host(const uint16_t* src, uint16_t* dst, size_t count, float scale) noexcept {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = f32_to_bf16_rne_u16(bf16_u16_to_f32_host(src[i]) * scale);
    }
}

std::vector<H3LoraSpec> normalize_loras(std::span<const H3LoraSpec> loras) {
    std::vector<H3LoraSpec> out;
    out.reserve(loras.size());
    for (const auto& spec : loras) {
        if (!spec.path.empty() && spec.strength != 0.0f) {
            out.push_back(spec);
        }
    }
    return out;
}

bool loras_equal(const std::vector<H3LoraSpec>& a, const std::vector<H3LoraSpec>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].path != b[i].path ||
            std::abs(a[i].strength - b[i].strength) > 1e-7f ||
            a[i].is_turbo != b[i].is_turbo) {
            return false;
        }
    }
    return true;
}

size_t compute_exact_weight_arena_bytes(const SafetensorsMmap& st, const H3Config& cfg, std::string* err) {
    size_t total = 0;

    // 1. Non-block tensors (all tensors not starting with "blocks.")
    for (const auto& name : st.keys()) {
        if (name.rfind("blocks.", 0) == 0) {
            continue;
        }
        total += align256(st.at(name).nbytes());
    }

    // 2. 50x DiTBlock body weights (norms + B-tiled qkv/out/fc1/fc2 + scales + optional biases)
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto keys = block_keys(l);
        const std::string norm_keys[4] = {
            keys.norm1_weight, keys.norm2_weight, keys.q_norm_weight, keys.k_norm_weight
        };
        for (const auto& nk : norm_keys) {
            if (!st.has(nk)) {
                if (err) *err = "Missing block norm tensor: " + nk;
                return 0;
            }
            total += align256(st.at(nk).nbytes());
        }

        struct LinSpec {
            std::string w, s, b;
        };
        const LinSpec lins[4] = {
            {keys.qkv_weight, keys.qkv_scale, keys.qkv_bias},
            {keys.out_weight, keys.out_scale, keys.out_bias},
            {keys.fc1_weight, keys.fc1_scale, keys.fc1_bias},
            {keys.fc2_weight, keys.fc2_scale, keys.fc2_bias},
        };
        for (const auto& ls : lins) {
            if (!st.has(ls.w) || !st.has(ls.s)) {
                if (err) *err = "Missing block linear tensor: " + ls.w;
                return 0;
            }
            const auto& ew = st.at(ls.w);
            if (ew.shape.size() != 2) {
                if (err) *err = "Invalid 2D shape for " + ls.w;
                return 0;
            }
            const int32_t N = static_cast<int32_t>(ew.shape[0]);
            const int32_t K = static_cast<int32_t>(ew.shape[1]);
            total += align256(kernels::tiled_weight_i8_bytes(N, K));
            total += align256(st.at(ls.s).nbytes());
            if (!ls.b.empty() && st.has(ls.b)) {
                total += align256(st.at(ls.b).nbytes());
            }
        }
    }

    // Add 16 MiB alignment/safety cushion
    return total + (16ull * 1024ull * 1024ull);
}

size_t compute_max_raw_linear_bytes(const SafetensorsMmap& st, const H3Config& cfg) {
    size_t max_b = 64ull * 1024ull * 1024ull;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto keys = block_keys(l);
        for (const auto& wk : {keys.qkv_weight, keys.out_weight, keys.fc1_weight, keys.fc2_weight}) {
            if (st.has(wk)) {
                max_b = std::max(max_b, align256(st.at(wk).nbytes()));
            }
        }
    }
    return max_b + (4ull * 1024ull * 1024ull);
}

} // namespace

H3Model::~H3Model() {
    release();
}

void H3Model::release_controlnet_graphs() noexcept {
    graph_ctrl_dense_.reset();
    graph_ctrl_spark_.reset();
    mega_graph_ctrl_dense_.reset();
    mega_graph_ctrl_spark_.reset();
    for (auto& g : seg_cn_graphs_dense_) {
        g.reset();
    }
    seg_cn_graphs_dense_.clear();
    for (auto& g : seg_cn_graphs_spark_) {
        g.reset();
    }
    seg_cn_graphs_spark_.clear();
    captured_cn_arena_gen_ = 0;
    uncond_.graph_ctrl_dense.reset();
    uncond_.graph_ctrl_spark.reset();
    graph_lru_pool_.clear();
}

void H3Model::reset_all_graphs() noexcept {
    graph_lru_pool_.clear();
    graph_dense_.reset();
    graph_spark_.reset();
    graph_ctrl_dense_.reset();
    graph_ctrl_spark_.reset();
    mega_graph_dense_.reset();
    mega_graph_spark_.reset();
    mega_graph_ctrl_dense_.reset();
    mega_graph_ctrl_spark_.reset();
    for (auto& g : seg_cn_graphs_dense_) {
        g.reset();
    }
    seg_cn_graphs_dense_.clear();
    for (auto& g : seg_cn_graphs_spark_) {
        g.reset();
    }
    seg_cn_graphs_spark_.clear();
    captured_cn_arena_gen_ = 0;
    for (auto& g : child_block_graphs_dense_) {
        g.reset();
    }
    child_block_graphs_dense_.clear();
    for (auto& g : child_block_graphs_spark_) {
        g.reset();
    }
    child_block_graphs_spark_.clear();
    for (auto& g : chunked_graphs_dense_) {
        g.reset();
    }
    chunked_graphs_dense_.clear();
    for (auto& g : chunked_graphs_spark_) {
        g.reset();
    }
    chunked_graphs_spark_.clear();
    captured_spark_topk_ = -1.0f;
    captured_spark_mask_reuse_ = 1;
    captured_graph_full_step_ = false;
    captured_graph_include_audio_ = false;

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
    uncond_.captured_spark_topk = -1.0f;
    uncond_.captured_spark_mask_reuse = 1;
    uncond_.captured_full_step = false;
    uncond_.captured_include_audio = false;
}

void H3Model::attach_controlnet(H3ControlNetGpu* ctrl) noexcept {
    if (ctrl_ != ctrl) {
        release_controlnet_graphs();
        ctrl_ = ctrl;
    }
}

void H3Model::detach_controlnet() noexcept {
    release_controlnet_graphs();
    ctrl_ = nullptr;
}

bool H3Model::update_pdd_video_head(
    const float* block_weights,
    int32_t num_weights,
    std::string* err)
{
    if (!weights_loaded_) {
        if (err) *err = "H3Model::update_pdd_video_head called before weights loaded";
        return false;
    }
    if (!non_block_.update_pdd_video_head(block_weights, num_weights, stream_, &io_stage_, err)) {
        return false;
    }
    if (h_step_desc_pinned_ != nullptr && d_step_desc_ != nullptr && stream_ != nullptr) {
        const int32_t n_copy = std::min<int32_t>(std::max<int32_t>(num_weights, 0), 16);
        for (size_t s = 0; s < kStepCtrlRingSlots; ++s) {
            h_step_desc_pinned_[s].pdd_num_weights = n_copy;
            for (int32_t i = 0; i < 16; ++i) {
                h_step_desc_pinned_[s].pdd_block_weights[i] =
                    (i < n_copy && block_weights != nullptr) ? block_weights[i] : 0.0f;
            }
        }
        (void)hipMemcpyAsync(d_step_desc_, h_step_desc_pinned_, sizeof(H3DeviceStepDescriptor),
                             hipMemcpyHostToDevice, stream_);
    }
    return true;
}

bool H3Model::precompute_joint_adaln(
    const std::vector<float>& combined_unique_t,
    std::string* err)
{
    if (!weights_loaded_) {
        if (err) *err = "H3Model::precompute_joint_adaln requires load_persistent_weights() first";
        return false;
    }
    if (combined_unique_t.empty()) {
        clear_joint_adaln_cache();
        return true;
    }
    std::vector<float> uniq = combined_unique_t;
    std::sort(uniq.begin(), uniq.end());
    std::vector<float> dedup;
    dedup.reserve(uniq.size());
    for (float t : uniq) {
        if (dedup.empty() || std::abs(t - dedup.back()) > 1e-6f) {
            dedup.push_back(t);
        }
    }
    if (has_joint_adaln_for(dedup)) {
        return true;
    }
    clear_joint_adaln_cache();

    const auto& dims = non_block_.dims();
    const int32_t m_joint = static_cast<int32_t>(dedup.size());
    const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
    const size_t adaln_bytes = H3AdalnTable::required_bytes(
        cfg_.num_layers, m_joint, n_mod, cfg_.hidden_size) + 4096ull;
    if (!joint_adaln_arena_.init(adaln_bytes)) {
        if (err) *err = "Failed allocating joint_adaln_arena_";
        return false;
    }

    const size_t ut_bytes = align256(static_cast<size_t>(m_joint) * sizeof(float));
    const size_t t_emb_bytes = align256(static_cast<size_t>(m_joint) * dims.time_embed_dim * sizeof(__hip_bfloat16));
    const size_t t_emb_f32_bytes = dims.use_adaln_curves
        ? align256(static_cast<size_t>(m_joint) * dims.time_embed_dim * sizeof(float))
        : 0ull;
    const size_t te_ws_bytes =
        align256(static_cast<size_t>(m_joint) * (dims.time_freq_dim + dims.time_hidden_dim + dims.time_embed_dim) * sizeof(float)) +
        align256(static_cast<size_t>(m_joint) * (dims.time_embed_dim + dims.final_modalities * 2 * dims.hidden_size) * sizeof(__hip_bfloat16)) +
        align256(static_cast<size_t>(2 * dims.hidden_size + 4 * dims.num_heads * dims.head_dim + 3 * dims.ffn_size) * sizeof(__hip_bfloat16)) +
        (4ull << 20);
    StaticArena tmp_arena;
    if (!tmp_arena.init(ut_bytes + t_emb_bytes + t_emb_f32_bytes + te_ws_bytes + (4ull << 20))) {
        clear_joint_adaln_cache();
        if (err) *err = "Failed allocating temporary TimeEmbedder arena for precompute_joint_adaln";
        return false;
    }
    auto* d_ut = static_cast<float*>(tmp_arena.alloc(ut_bytes, 256));
    auto* d_t_emb = static_cast<__hip_bfloat16*>(tmp_arena.alloc(t_emb_bytes, 256));
    float* d_t_emb_f32 = (t_emb_f32_bytes > 0)
        ? static_cast<float*>(tmp_arena.alloc(t_emb_f32_bytes, 256))
        : nullptr;
    H3ModulesWorkspace te_ws{};
    if (!d_ut || !d_t_emb || (t_emb_f32_bytes > 0 && !d_t_emb_f32) ||
        !non_block_.allocate_workspace(tmp_arena, m_joint, 1, 1, 1, te_ws, err,
                                       /*alloc_legacy_proj_scratch=*/false)) {
        clear_joint_adaln_cache();
        return false;
    }
    if (!io_stage_.h2d(d_ut, dedup.data(), static_cast<size_t>(m_joint) * sizeof(float), stream_)) {
        clear_joint_adaln_cache();
        if (err) *err = "Pinned H2D failed for joint_adaln unique_t";
        return false;
    }
    if (!non_block_.forward_time_embedder(blas_, d_ut, m_joint, d_t_emb, d_t_emb_f32, te_ws, stream_, err)) {
        clear_joint_adaln_cache();
        return false;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        clear_joint_adaln_cache();
        if (err) *err = "hipStreamSynchronize failed after joint TimeEmbedder";
        return false;
    }
    if (d_t_emb_f32 != nullptr) {
        joint_adaln_t_emb_f32_host_.resize(static_cast<size_t>(m_joint) * dims.time_embed_dim);
        if (!io_stage_.d2h(joint_adaln_t_emb_f32_host_.data(), d_t_emb_f32,
                           joint_adaln_t_emb_f32_host_.size() * sizeof(float), stream_)) {
            clear_joint_adaln_cache();
            if (err) *err = "Pinned D2H failed for joint_adaln_t_emb_f32_host_";
            return false;
        }
    }

    const auto t_pre0 = std::chrono::steady_clock::now();
    H3AdalnPrecomputer precomp;
    precomp.set_pack_threads(12);
    if (!precomp.precompute(model_mmap_, cfg_, d_t_emb, m_joint,
                            joint_adaln_arena_, joint_adaln_table_, stream_, err, nullptr, d_t_emb_f32)) {
        clear_joint_adaln_cache();
        return false;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        clear_joint_adaln_cache();
        if (err) *err = "hipStreamSynchronize failed after joint AdaLN precompute";
        return false;
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    adaln_precomp_ms_ = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    joint_adaln_unique_t_ = std::move(dedup);
    update_peak_vram();
    return true;
}

bool H3Model::has_joint_adaln_for(const std::vector<float>& unique_t) const noexcept {
    if (joint_adaln_table_.base_ptr == nullptr || joint_adaln_unique_t_.empty() || unique_t.empty()) {
        return false;
    }
    for (float t : unique_t) {
        bool found = false;
        for (float jt : joint_adaln_unique_t_) {
            if (std::abs(jt - t) <= 1e-5f) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

void H3Model::clear_joint_adaln_cache() noexcept {
    if (stream_ != nullptr) {
        (void)hipStreamSynchronize(stream_);
    }
    joint_adaln_arena_.release();
    joint_adaln_table_ = H3AdalnTable{};
    joint_adaln_unique_t_.clear();
    joint_adaln_unique_t_.shrink_to_fit();
    joint_adaln_t_emb_f32_host_.clear();
    joint_adaln_t_emb_f32_host_.shrink_to_fit();
}

void H3Model::set_graph_capture_allowed(bool allow) noexcept {
    graph_lru_pool_.set_allow_capture(allow);
    if (!allow) {
        reset_all_graphs();
    }
}

uint64_t H3Model::session_arena_epoch_digest() const noexcept {
    uint64_t digest = 0x9e3779b97f4a7c15ULL;
    digest ^= weight_arena_.epoch_digest();
    digest = graph_key_mix(digest, lora_bypass_arena_.epoch_digest());
    digest = graph_key_mix(digest, adaln_arena_.epoch_digest());
    digest = graph_key_mix(digest, act_arena_.epoch_digest());
    if (uncond_.ready) {
        digest = graph_key_mix(digest, uncond_.arena.epoch_digest());
    }
    if (ctrl_ != nullptr) {
        digest = graph_key_mix(digest, ctrl_->arena_generation());
    }
    return digest;
}

void H3Model::release_session() noexcept {
    if (stream_ != nullptr) {
        (void)hipStreamSynchronize(stream_);
    }
    if (kv_dma_stream_ != nullptr) {
        (void)hipStreamSynchronize(kv_dma_stream_);
    }
    release_uncond_branch();
    reset_all_graphs();

    if (h_mod_segments_pinned_ != nullptr) {
        (void)hipHostFree(h_mod_segments_pinned_);
        h_mod_segments_pinned_ = nullptr;
    }
    if (h_spark_topk_ratio_pinned_ != nullptr) {
        (void)hipHostFree(h_spark_topk_ratio_pinned_);
        h_spark_topk_ratio_pinned_ = nullptr;
    }
    if (h_outlier_spark_topk_ratio_pinned_ != nullptr) {
        (void)hipHostFree(h_outlier_spark_topk_ratio_pinned_);
        h_outlier_spark_topk_ratio_pinned_ = nullptr;
    }
    if (h_final_mod_rows_pinned_ != nullptr) {
        (void)hipHostFree(h_final_mod_rows_pinned_);
        h_final_mod_rows_pinned_ = nullptr;
    }
    if (h_step_desc_pinned_ != nullptr) {
        (void)hipHostFree(h_step_desc_pinned_);
        h_step_desc_pinned_ = nullptr;
    }
    d_step_desc_ = nullptr;
    for (size_t i = 0; i < kStepCtrlRingSlots; ++i) {
        if (ctrl_ring_events_[i] != nullptr) {
            (void)hipEventDestroy(ctrl_ring_events_[i]);
            ctrl_ring_events_[i] = nullptr;
        }
        ctrl_ring_in_flight_[i] = false;
    }
    ctrl_ring_cursor_ = 0;
    if (h_nan_flag_pinned_ != nullptr) {
        (void)hipHostFree(h_nan_flag_pinned_);
        h_nan_flag_pinned_ = nullptr;
    }
    if (h_fbcache_metrics_pinned_ != nullptr) {
        (void)hipHostFree(h_fbcache_metrics_pinned_);
        h_fbcache_metrics_pinned_ = nullptr;
    }
    d_fbcache_dyn_[0] = nullptr;
    d_fbcache_dyn_[1] = nullptr;
    d_fbcache_metrics_ = nullptr;
    d_cfg_video_delta_ = nullptr;
    d_cfg_audio_delta_ = nullptr;
    cfg_delta_valid_ = false;
    h_layer_spark_topk_.clear();
    h_layer_spark_topk_.shrink_to_fit();
    d_layer_spark_topk_ = nullptr;
    d_temporal_halo_prev_next_ = nullptr;
    anchor_qb_start_ = 0;
    anchor_qb_end_ = 0;
    anchor_min_topk_ = 0.35f;
    d_brick_priority_ = nullptr;
    brick_priority_alpha_ = 0.0f;
    device_prefix_kv_arena_.release();
    device_prefix_kv_valid_ = false;
    device_prefix_kv_rows_ = 0;
    device_prefix_kv_layer_bytes_ = 0;
    d_prefix_kv_all_ = nullptr;
    cn_resid_cache_arena_.release();
    d_cn_resid_q_i8_ = nullptr;
    d_cn_resid_scale_ = nullptr;
    cn_resid_cache_valid_ = false;
    cn_resid_cache_step_ = -1;
    d_taylor_prev_delta_ = nullptr;
    taylor_prev_valid_ = false;
    if (weights_loaded_ && stream_ != nullptr &&
        std::abs(applied_q_norm_temp_scale_ - 1.0f) > 1e-6f &&
        !model_mmap_.keys().empty()) {
        for (int l = 0; l < cfg_.num_layers && static_cast<size_t>(l) < blocks_.size(); ++l) {
            const auto keys = block_keys(l);
            const __hip_bfloat16* qw = blocks_[static_cast<size_t>(l)].q_norm_w();
            if (qw != nullptr && model_mmap_.has(keys.q_norm_weight)) {
                const auto& eq = model_mmap_.at(keys.q_norm_weight);
                (void)io_stage_.h2d(const_cast<__hip_bfloat16*>(qw), eq.host_ptr, eq.nbytes(), stream_);
            }
        }
        (void)hipStreamSynchronize(stream_);
        applied_q_norm_temp_scale_ = 1.0f;
    }
    if (h_static_kv_ != nullptr) {
        (void)hipHostFree(h_static_kv_);
        h_static_kv_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (kv_event_a_[i] != nullptr) {
            (void)hipEventDestroy(kv_event_a_[i]);
            kv_event_a_[i] = nullptr;
        }
        if (kv_event_b_[i] != nullptr) {
            (void)hipEventDestroy(kv_event_b_[i]);
            kv_event_b_[i] = nullptr;
        }
        d_kv_stage_[i] = nullptr;
    }
    if (kv_dma_stream_ != nullptr) {
        (void)hipStreamDestroy(kv_dma_stream_);
        kv_dma_stream_ = nullptr;
    }
    reuse_rows_ = 0;
    kv_cache_valid_ = false;
    kv_layer_elems_ = 0;
    kv_layer_bytes_ = 0;

    d_t_emb_all_ = nullptr;
    d_t_emb_all_f32_ = nullptr;
    d_final_adaln_table_ = nullptr;
    d_cos_ = nullptr;
    d_sin_ = nullptr;
    d_h_static_ = nullptr;
    d_h_work_ = nullptr;
    d_mod_segments_ = nullptr;
    d_spark_topk_ratio_ = nullptr;
    d_outlier_spark_topk_ratio_ = nullptr;
    d_perm_idx_ = nullptr;
    d_inv_perm_idx_ = nullptr;
    d_final_mod_rows_ = nullptr;
    d_nan_flag_ = nullptr;
    d_video_in_ = nullptr;
    d_audio_in_ = nullptr;
    d_video_rows_out_ = nullptr;
    d_audio_rows_out_ = nullptr;
    d_video_out_ = nullptr;
    d_audio_out_ = nullptr;

    act_arena_.release();
    adaln_arena_.release();
    if (stream_ != nullptr) {
        (void)hipDeviceGraphMemTrim(0);
    }

    block_ws_.clear();
    block_ws_.shrink_to_fit();
    adaln_table_ = H3AdalnTable{};
    mod_ws_ = H3ModulesWorkspace{};
    expanded_spans_.clear();
    expanded_spans_.shrink_to_fit();

    seq_len_ = 0;
    unique_t_count_ = 0;
    text_len_ = 0;
    vid_t_ = 0;
    vid_h_ = 0;
    vid_w_ = 0;
    vid_h_pad_ = 0;
    vid_w_pad_ = 0;
    vid_tokens_ = 0;
    aud_t_ = 0;
    aud_tokens_ = 0;
    video_numel_ = 0;
    audio_numel_ = 0;
    audio_seg_desc_ = H3SegmentDesc{};
    has_audio_seg_ = false;
    video_seg_desc_ = H3SegmentDesc{};
    has_video_seg_ = false;
    static_end_row_ = 0;
    static_spans_.clear();
    first_visual_seg_start_ = -1;
    layer_is_outlier_.clear();
    locked_audio_embedded_ = false;
    spark_layer_mask_reuse_ = 1;
    spark_exact_stride_cap_ = 0;
    session_ready_ = false;
}

void H3Model::invalidate_graphs() {
    reset_all_graphs();
}

void H3Model::invalidate_device_prefix_kv_cache() noexcept {
    device_prefix_kv_valid_ = false;
}

bool H3Model::set_video_brick_priority(
    std::span<const float> brick_priority,
    float alpha,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "H3Model::set_video_brick_priority called before init_session()";
        return false;
    }
    if (!std::isfinite(alpha) || alpha < 0.0f) {
        if (err) *err = "set_video_brick_priority: alpha must be finite and >= 0";
        return false;
    }
    if (brick_priority.empty()) {
        brick_priority_alpha_ = 0.0f;
        reset_all_graphs();
        return true;
    }
    const int32_t total_nk = (seq_len_ + 63) / 64;
    if (static_cast<int32_t>(brick_priority.size()) != total_nk) {
        if (err) {
            *err = "set_video_brick_priority: size mismatch (expected " +
                   std::to_string(total_nk) + ", got " + std::to_string(brick_priority.size()) + ")";
        }
        return false;
    }
    if (!opts_.cube_sparse || !opts_.cube_sparse_v2 || d_brick_priority_ == nullptr) {
        if (err) *err = "set_video_brick_priority requires cube_sparse && cube_sparse_v2 session";
        return false;
    }
    if (!io_stage_.h2d(d_brick_priority_, brick_priority.data(),
                       brick_priority.size() * sizeof(float), stream_) ||
        hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "Pinned H2D failed uploading d_brick_priority_";
        return false;
    }
    brick_priority_alpha_ = alpha;
    reset_all_graphs();
    return true;
}

bool H3Model::set_video_brick_priority_from_device_latent(
    const float* d_z_up_ncthw,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    float alpha,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "H3Model::set_video_brick_priority_from_device_latent called before init_session()";
        return false;
    }
    if (d_z_up_ncthw == nullptr || C <= 0 || T <= 0 || H <= 0 || W <= 0 ||
        !std::isfinite(alpha) || alpha < 0.0f) {
        if (err) *err = "set_video_brick_priority_from_device_latent: invalid arguments";
        return false;
    }
    if (!opts_.cube_sparse || !opts_.cube_sparse_v2 ||
        d_perm_idx_ == nullptr || d_brick_priority_ == nullptr || !has_video_seg_ || vid_tokens_ <= 0) {
        if (err) *err = "set_video_brick_priority_from_device_latent requires cube_sparse && cube_sparse_v2 with target video";
        return false;
    }
    const int32_t total_nk = (seq_len_ + 63) / 64;
    launch_compute_3d_laplacian_brick_priority(
        d_z_up_ncthw, C, T, H, W,
        d_perm_idx_, video_seg_desc_.start, vid_tokens_, total_nk,
        d_brick_priority_, stream_);
    if (hipGetLastError() != hipSuccess) {
        if (err) *err = "launch_compute_3d_laplacian_brick_priority failed";
        return false;
    }
    brick_priority_alpha_ = alpha;
    reset_all_graphs();
    return true;
}

void H3Model::release() {
    release_session();
    clear_joint_adaln_cache();
    ctrl_ = nullptr;
    io_stage_.release();
    lora_bypass_arena_.release();
    weight_arena_.release();
    blas_.release();

    if (stream_ != nullptr) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (weights_loaded_) {
        (void)hipDeviceSynchronize();
        (void)hipDeviceGraphMemTrim(0);
        hipMemPool_t dp = nullptr;
        if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp != nullptr) {
            (void)hipMemPoolTrimTo(dp, 0);
        }
        (void)hipDeviceSynchronize();
    }

    non_block_.release_refiner_clean_backup();
    non_block_ = H3NonBlockModules{};
    blocks_.clear();
    blocks_.shrink_to_fit();
    model_mmap_.advise_file_dontneed();
    model_mmap_.close();
    loaded_model_path_.clear();
    applied_loras_.clear();
    applied_inplace_loras_.clear();
    applied_bypass_loras_.clear();
    applied_lora_compat_ = H3LoraCompatMode::Exact;
    applied_q_norm_temp_scale_ = 1.0f;
    weights_loaded_ = false;
}

void H3Model::update_peak_vram() {
    size_t free_b = 0;
    size_t total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
        const double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
        if (used_mib > peak_vram_mib_) {
            peak_vram_mib_ = used_mib;
        }
    }
}

bool H3Model::restore_base_matrices_from_mmap(
    std::span<const std::string> prefixes,
    std::string* err)
{
    if (prefixes.empty()) {
        return true;
    }
    if (!weights_loaded_ || model_mmap_.keys().empty()) {
        if (err) *err = "restore_base_matrices_from_mmap requires loaded model_mmap_";
        return false;
    }

    size_t max_raw_bytes = 0;
    struct RestoreBlockItem {
        H3DiTBlock* blk = nullptr;
        const QuantWeightView* qv = nullptr;
        std::string w_key;
        std::string s_key;
        bool is_fc1 = false;
    };
    struct RestoreRefinerItem {
        __hip_bfloat16* dst = nullptr;
        std::string w_key;
    };

    std::vector<RestoreBlockItem> blk_items;
    std::vector<RestoreRefinerItem> ref_items;
    const auto& ref_layers = non_block_.refiner_layers();

    for (const auto& prefix : prefixes) {
        if (prefix.rfind("blocks.", 0) == 0) {
            const size_t dot1 = prefix.find('.', 7);
            if (dot1 == std::string::npos) continue;
            const int layer_idx = std::atoi(prefix.substr(7, dot1 - 7).c_str());
            if (layer_idx < 0 || layer_idx >= cfg_.num_layers) continue;
            const std::string suffix = prefix.substr(dot1 + 1);
            auto& blk = blocks_[static_cast<size_t>(layer_idx)];
            const auto keys = block_keys(layer_idx);
            const QuantWeightView* qv = nullptr;
            std::string wk, sk;
            bool is_fc1 = false;
            if (suffix == "attn.qkv_proj") {
                qv = &blk.qkv_weight(); wk = keys.qkv_weight; sk = keys.qkv_scale;
            } else if (suffix == "attn.out_proj") {
                qv = &blk.out_weight(); wk = keys.out_weight; sk = keys.out_scale;
            } else if (suffix == "mlp.fc1") {
                qv = &blk.fc1_weight(); wk = keys.fc1_weight; sk = keys.fc1_scale;
                is_fc1 = true;
            } else if (suffix == "mlp.fc2") {
                qv = &blk.fc2_weight(); wk = keys.fc2_weight; sk = keys.fc2_scale;
            }
            if (qv != nullptr && model_mmap_.has(wk) && model_mmap_.has(sk)) {
                max_raw_bytes = std::max(max_raw_bytes, align256(model_mmap_.at(wk).nbytes()));
                blk_items.push_back(RestoreBlockItem{&blk, qv, std::move(wk), std::move(sk), is_fc1});
            }
        } else if (prefix.rfind("token_refiner.blocks.", 0) == 0) {
            const size_t base_pos = std::strlen("token_refiner.blocks.");
            const size_t dot1 = prefix.find('.', base_pos);
            if (dot1 == std::string::npos) continue;
            const int rl = std::atoi(prefix.substr(base_pos, dot1 - base_pos).c_str());
            if (rl < 0 || static_cast<size_t>(rl) >= ref_layers.size()) continue;
            const std::string suffix = prefix.substr(dot1 + 1);
            const auto& rw = ref_layers[static_cast<size_t>(rl)];
            const __hip_bfloat16* w_ptr = nullptr;
            if (suffix == "attn.qkv_proj") w_ptr = rw.qkv_w;
            else if (suffix == "attn.out_proj") w_ptr = rw.out_w;
            else if (suffix == "mlp.fc1") w_ptr = rw.fc1_w;
            else if (suffix == "mlp.fc2") w_ptr = rw.fc2_w;
            const std::string wk = prefix + ".weight";
            if (w_ptr != nullptr && model_mmap_.has(wk)) {
                ref_items.push_back(RestoreRefinerItem{const_cast<__hip_bfloat16*>(w_ptr), wk});
            }
        }
    }

    if (blk_items.empty() && ref_items.empty()) {
        return true;
    }
    if (!io_stage_.init()) {
        if (err) *err = "PinnedStagingBuffer init failed during base weight restore";
        return false;
    }

    StaticArena raw_scratch;
    int8_t* d_raw = nullptr;
    if (!blk_items.empty()) {
        if (!raw_scratch.init(max_raw_bytes + 4096ull)) {
            if (err) *err = "Failed allocating temporary raw_scratch for base weight restore";
            return false;
        }
        d_raw = static_cast<int8_t*>(raw_scratch.alloc(max_raw_bytes, 256));
        if (!d_raw) {
            if (err) *err = "raw_scratch OOM during base weight restore";
            return false;
        }
    }

    for (const auto& item : blk_items) {
        const auto& ew = model_mmap_.at(item.w_key);
        const auto& es = model_mmap_.at(item.s_key);
        if (!io_stage_.h2d(d_raw, ew.host_ptr, ew.nbytes(), stream_)) {
            if (err) *err = "Pinned H2D failed restoring weight " + item.w_key;
            return false;
        }
        kernels::launch_repack_weight_i8_tiled(
            d_raw, const_cast<int8_t*>(item.qv->qdata),
            item.qv->N, item.qv->K, stream_, item.qv->weight_preswizzled);
        if (!io_stage_.h2d(const_cast<float*>(item.qv->scale), es.host_ptr, es.nbytes(), stream_)) {
            if (err) *err = "Pinned H2D failed restoring scale " + item.s_key;
            return false;
        }
        if (item.is_fc1 && item.blk && item.blk->fc1_interleaved()) {
            kernels::launch_interleave_btiled_gate_up_64_inplace(
                const_cast<int8_t*>(item.qv->qdata), item.qv->N, item.qv->K, /*inverse=*/false, stream_,
                const_cast<float*>(item.qv->scale), nullptr);
        }
    }

    if (!ref_items.empty()) {
        if (non_block_.has_refiner_clean_backup()) {
            if (!non_block_.restore_refiner_clean_backup(stream_, err)) {
                return false;
            }
        } else {
            for (const auto& item : ref_items) {
                const auto& ew = model_mmap_.at(item.w_key);
                if (!io_stage_.h2d(item.dst, ew.host_ptr, ew.nbytes(), stream_)) {
                    if (err) *err = "Pinned H2D failed restoring refiner weight " + item.w_key;
                    return false;
                }
            }
        }
    }

    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed after restoring base weights";
        return false;
    }
    return true;
}

bool H3Model::apply_loras_inplace(
    std::span<const H3LoraSpec> loras,
    std::string* err,
    StaticArena* scratch_arena)
{
    for (auto& blk : blocks_) {
        const bool had_fc1_bypass = blk.fc1_lora_bypass().active();
        blk.clear_lora_bypass();
        if (had_fc1_bypass) {
            (void)blk.set_fc1_interleaved(true, stream_);
        }
    }
    lora_bypass_arena_.release();
    applied_inplace_loras_.clear();
    applied_bypass_loras_.clear();
    invalidate_graphs();

    if (loras.empty()) {
        lora_fold_ms_ = 0.0;
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<H3LoraSpec> inplace_loras;
    std::vector<H3LoraSpec> bypass_loras;
    if (!H3LoRAFolder::partition_loras_for_bypass(loras, inplace_loras, bypass_loras, err)) {
        return false;
    }

    const auto& dims = non_block_.dims();
    const int32_t inner = dims.num_heads * dims.head_dim;
    const auto& ref_layers = non_block_.refiner_layers();

    std::vector<std::string> refiner_prefixes;
    refiner_prefixes.reserve(ref_layers.size() * 4);
    for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
        const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
        refiner_prefixes.push_back(rp + "attn.qkv_proj");
        refiner_prefixes.push_back(rp + "attn.out_proj");
        refiner_prefixes.push_back(rp + "mlp.fc1");
        refiner_prefixes.push_back(rp + "mlp.fc2");
    }

    // 1. Fold high-rank / Turbo LoRAs in-place into INT8 ConvRot base weights.
    if (!inplace_loras.empty()) {
        std::vector<uint8_t> fc1_was_interleaved(static_cast<size_t>(cfg_.num_layers), 0);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& blk = blocks_[static_cast<size_t>(l)];
            if (blk.fc1_interleaved()) {
                fc1_was_interleaved[static_cast<size_t>(l)] = 1;
                if (!blk.set_fc1_interleaved(false, stream_)) {
                    if (err) *err = "Failed un-interleaving fc1 before LoRA fold";
                    return false;
                }
            }
        }
        std::vector<H3QuantLinearFoldTarget> targets;
        targets.reserve(static_cast<size_t>(cfg_.num_layers) * 4);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& blk = blocks_[static_cast<size_t>(l)];
            const std::string p = "blocks." + std::to_string(l) + ".";
            const std::pair<std::string, const QuantWeightView*> views[4] = {
                {p + "attn.qkv_proj", &blk.qkv_weight()},
                {p + "attn.out_proj", &blk.out_weight()},
                {p + "mlp.fc1",       &blk.fc1_weight()},
                {p + "mlp.fc2",       &blk.fc2_weight()},
            };
            for (const auto& kv : views) {
                H3QuantLinearFoldTarget tgt;
                tgt.model_prefix = kv.first;
                tgt.qdata_btiled = const_cast<int8_t*>(kv.second->qdata);
                tgt.weight_scale = const_cast<float*>(kv.second->scale);
                tgt.N = kv.second->N;
                tgt.K = kv.second->K;
                tgt.convrot_group = kv.second->convrot_group;
                tgt.weight_preswizzled = kv.second->weight_preswizzled;
                targets.push_back(std::move(tgt));
            }
        }
        H3LoRAFolder folder;
        const bool fold_ok = folder.fold_targets_inplace(
            inplace_loras, blas_, targets, stream_, err, refiner_prefixes, scratch_arena);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (fc1_was_interleaved[static_cast<size_t>(l)]) {
                (void)blocks_[static_cast<size_t>(l)].set_fc1_interleaved(true, stream_);
            }
        }
        if (!fold_ok) {
            return false;
        }
    }

    // 2. Build exact runtime BF16 low-rank bypass tables for low-rank non-Turbo LoRAs (zero INT8 SR noise).
    if (!bypass_loras.empty()) {
        std::vector<H3BlockLoraBypass> bypass_tables;
        if (!H3LoRAFolder::build_block_bypass_tables_compat(
                bypass_loras, cfg_, lora_bypass_arena_, bypass_tables, stream_,
                opts_.lora_compat, &model_mmap_, err, refiner_prefixes)) {
            return false;
        }
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& bt = bypass_tables[static_cast<size_t>(l)];
            if (bt.fc1.active()) {
                (void)blocks_[static_cast<size_t>(l)].set_fc1_interleaved(false, stream_);
            }
            blocks_[static_cast<size_t>(l)].set_lora_bypass(bt.qkv, bt.out, bt.fc1, bt.fc2);
        }
        std::fprintf(stderr,
                     "[H3Model] Runtime BF16 LoRA bypass active: %zu low-rank LoRA(s), %.2f MiB VRAM (inplace INT8 fold: %zu)\n",
                     bypass_loras.size(),
                     static_cast<double>(lora_bypass_arena_.used()) / (1024.0 * 1024.0),
                     inplace_loras.size());
    }

    // 3. Apply all LoRAs (both inplace and bypass) to BF16 token_refiner layers in FP32.
    for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
        const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
        const auto& rw = ref_layers[rl];
        if (!H3LoRAFolder::fold_bf16_weight_inplace(
                loras, blas_, rp + "attn.qkv_proj",
                const_cast<__hip_bfloat16*>(rw.qkv_w), 3 * inner, dims.hidden_size,
                stream_, err, scratch_arena)) return false;
        if (!H3LoRAFolder::fold_bf16_weight_inplace(
                loras, blas_, rp + "attn.out_proj",
                const_cast<__hip_bfloat16*>(rw.out_w), dims.hidden_size, inner,
                stream_, err, scratch_arena)) return false;
        if (!H3LoRAFolder::fold_bf16_weight_inplace(
                loras, blas_, rp + "mlp.fc1",
                const_cast<__hip_bfloat16*>(rw.fc1_w), 2 * dims.ffn_size, dims.hidden_size,
                stream_, err, scratch_arena)) return false;
        if (!H3LoRAFolder::fold_bf16_weight_inplace(
                loras, blas_, rp + "mlp.fc2",
                const_cast<__hip_bfloat16*>(rw.fc2_w), dims.hidden_size, dims.ffn_size,
                stream_, err, scratch_arena)) return false;
    }

    applied_inplace_loras_ = std::move(inplace_loras);
    applied_bypass_loras_ = std::move(bypass_loras);

    const auto t1 = std::chrono::steady_clock::now();
    lora_fold_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    update_peak_vram();
    return true;
}

bool H3Model::reconfigure_loras(
    std::span<const H3LoraSpec> target_loras,
    std::string* err,
    StaticArena* scratch_arena)
{
    if (!weights_loaded_) {
        if (err) *err = "reconfigure_loras requires load_persistent_weights() first";
        return false;
    }
    std::vector<H3LoraSpec> norm_target = normalize_loras(target_loras);
    if (loras_equal(norm_target, applied_loras_) && opts_.lora_compat == applied_lora_compat_) {
        lora_fold_ms_ = 0.0;
        return true;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // v0.6.0 Wave 2: Independent diff for inplace vs runtime BF16 bypass LoRAs.
    // When applied_inplace_loras_ is unchanged, skip restoring/re-folding 20 GiB INT8 base matrices (<12 ms).
    std::vector<H3LoraSpec> target_inplace;
    std::vector<H3LoraSpec> target_bypass;
    if (!norm_target.empty()) {
        if (!H3LoRAFolder::partition_loras_for_bypass(norm_target, target_inplace, target_bypass, err)) {
            return false;
        }
    }
    const bool inplace_unchanged = loras_equal(target_inplace, applied_inplace_loras_);
    if (inplace_unchanged) {
        const auto& dims = non_block_.dims();
        const auto& ref_layers = non_block_.refiner_layers();
        std::vector<std::string> refiner_prefixes;
        refiner_prefixes.reserve(ref_layers.size() * 4);
        for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
            const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
            refiner_prefixes.push_back(rp + "attn.qkv_proj");
            refiner_prefixes.push_back(rp + "attn.out_proj");
            refiner_prefixes.push_back(rp + "mlp.fc1");
            refiner_prefixes.push_back(rp + "mlp.fc2");
        }

        // Check whether either old or new bypass LoRAs touch BF16 token_refiner layers.
        std::vector<std::string> refiner_restore_prefixes;
        auto collect_refiner_touches = [&](const std::vector<H3LoraSpec>& specs) -> bool {
            if (specs.empty()) return true;
            std::vector<std::string> pfxs;
            if (!H3LoRAFolder::collect_touched_module_prefixes(specs, pfxs, err)) {
                return false;
            }
            for (const auto& p : pfxs) {
                if (p.rfind("token_refiner.", 0) == 0) {
                    refiner_restore_prefixes.push_back(p);
                }
            }
            return true;
        };
        if (!collect_refiner_touches(applied_bypass_loras_) || !collect_refiner_touches(target_bypass)) {
            return false;
        }

        for (auto& blk : blocks_) {
            const bool had_fc1_bypass = blk.fc1_lora_bypass().active();
            blk.clear_lora_bypass();
            if (had_fc1_bypass) {
                (void)blk.set_fc1_interleaved(true, stream_);
            }
        }
        lora_bypass_arena_.release();
        invalidate_graphs();

        if (!target_bypass.empty()) {
            std::vector<H3BlockLoraBypass> bypass_tables;
            if (!H3LoRAFolder::build_block_bypass_tables_compat(
                    target_bypass, cfg_, lora_bypass_arena_, bypass_tables, stream_,
                    opts_.lora_compat, &model_mmap_, err, refiner_prefixes)) {
                lora_bypass_arena_.release();
                applied_bypass_loras_.clear();
                applied_loras_ = applied_inplace_loras_;
                return false;
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const auto& bt = bypass_tables[static_cast<size_t>(l)];
                if (bt.fc1.active()) {
                    (void)blocks_[static_cast<size_t>(l)].set_fc1_interleaved(false, stream_);
                }
                blocks_[static_cast<size_t>(l)].set_lora_bypass(bt.qkv, bt.out, bt.fc1, bt.fc2);
            }
        }

        if (!refiner_restore_prefixes.empty()) {
            if (non_block_.has_refiner_clean_backup()) {
                if (!non_block_.restore_refiner_clean_backup(stream_, err)) {
                    return false;
                }
            } else {
                std::sort(refiner_restore_prefixes.begin(), refiner_restore_prefixes.end());
                refiner_restore_prefixes.erase(
                    std::unique(refiner_restore_prefixes.begin(), refiner_restore_prefixes.end()),
                    refiner_restore_prefixes.end());
                if (!restore_base_matrices_from_mmap(refiner_restore_prefixes, err)) {
                    return false;
                }
            }
            if (!norm_target.empty()) {
                for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
                    const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
                    const auto& rw = ref_layers[rl];
                    const int32_t inner = dims.num_heads * dims.head_dim;
                    if (!H3LoRAFolder::fold_bf16_weight_inplace(
                            norm_target, blas_, rp + "attn.qkv_proj",
                            const_cast<__hip_bfloat16*>(rw.qkv_w), 3 * inner, dims.hidden_size,
                            stream_, err, scratch_arena)) return false;
                    if (!H3LoRAFolder::fold_bf16_weight_inplace(
                            norm_target, blas_, rp + "attn.out_proj",
                            const_cast<__hip_bfloat16*>(rw.out_w), dims.hidden_size, inner,
                            stream_, err, scratch_arena)) return false;
                    if (!H3LoRAFolder::fold_bf16_weight_inplace(
                            norm_target, blas_, rp + "mlp.fc1",
                            const_cast<__hip_bfloat16*>(rw.fc1_w), 2 * dims.ffn_size, dims.hidden_size,
                            stream_, err, scratch_arena)) return false;
                    if (!H3LoRAFolder::fold_bf16_weight_inplace(
                            norm_target, blas_, rp + "mlp.fc2",
                            const_cast<__hip_bfloat16*>(rw.fc2_w), dims.hidden_size, dims.ffn_size,
                            stream_, err, scratch_arena)) return false;
                }
            }
        }

        applied_bypass_loras_ = std::move(target_bypass);
        applied_loras_ = std::move(norm_target);
        applied_lora_compat_ = applied_loras_.empty() ? H3LoraCompatMode::Exact : opts_.lora_compat;
        const auto t1 = std::chrono::steady_clock::now();
        lora_fold_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    if (!applied_loras_.empty()) {
        // Release any active runtime bypass tables immediately and restore PairedSwiGLU fc1 interleaving.
        for (auto& blk : blocks_) {
            const bool had_fc1_bypass = blk.fc1_lora_bypass().active();
            blk.clear_lora_bypass();
            if (had_fc1_bypass) {
                (void)blk.set_fc1_interleaved(true, stream_);
            }
        }
        lora_bypass_arena_.release();
        invalidate_graphs();

        // Restore base matrices touched in-place: INT8 block matrices from applied_inplace_loras_,
        // plus BF16 token_refiner matrices from all applied_loras_.
        std::vector<std::string> touched_prefixes;
        if (!applied_inplace_loras_.empty()) {
            if (!H3LoRAFolder::collect_touched_module_prefixes(applied_inplace_loras_, touched_prefixes, err)) {
                return false;
            }
        }
        if (!applied_bypass_loras_.empty()) {
            std::vector<std::string> bypass_prefixes;
            if (!H3LoRAFolder::collect_touched_module_prefixes(applied_bypass_loras_, bypass_prefixes, err)) {
                return false;
            }
            for (const auto& bp : bypass_prefixes) {
                if (bp.rfind("token_refiner.", 0) == 0) {
                    touched_prefixes.push_back(bp);
                }
            }
        }
        if (!touched_prefixes.empty()) {
            std::sort(touched_prefixes.begin(), touched_prefixes.end());
            touched_prefixes.erase(std::unique(touched_prefixes.begin(), touched_prefixes.end()), touched_prefixes.end());
            if (!restore_base_matrices_from_mmap(touched_prefixes, err)) {
                return false;
            }
        }
        applied_loras_.clear();
        applied_inplace_loras_.clear();
        applied_bypass_loras_.clear();
        applied_lora_compat_ = H3LoraCompatMode::Exact;
    }

    if (!norm_target.empty()) {
        if (!apply_loras_inplace(norm_target, err, scratch_arena)) {
            // P1-2: Roll back any partially folded base weights / bypass tables so resident VRAM stays clean.
            for (auto& blk : blocks_) {
                const bool had_fc1_bypass = blk.fc1_lora_bypass().active();
                blk.clear_lora_bypass();
                if (had_fc1_bypass) {
                    (void)blk.set_fc1_interleaved(true, stream_);
                }
            }
            lora_bypass_arena_.release();
            invalidate_graphs();

            std::vector<std::string> rollback_prefixes;
            for (const auto& spec : norm_target) {
                std::vector<std::string> spec_prefixes;
                if (H3LoRAFolder::collect_touched_module_prefixes(
                        std::span<const H3LoraSpec>(&spec, 1), spec_prefixes, nullptr)) {
                    rollback_prefixes.insert(rollback_prefixes.end(), spec_prefixes.begin(), spec_prefixes.end());
                }
            }
            if (!rollback_prefixes.empty()) {
                std::sort(rollback_prefixes.begin(), rollback_prefixes.end());
                rollback_prefixes.erase(
                    std::unique(rollback_prefixes.begin(), rollback_prefixes.end()),
                    rollback_prefixes.end());
                (void)restore_base_matrices_from_mmap(rollback_prefixes, nullptr);
            } else if (non_block_.has_refiner_clean_backup()) {
                (void)non_block_.restore_refiner_clean_backup(stream_, nullptr);
            }
            applied_loras_.clear();
            applied_inplace_loras_.clear();
            applied_bypass_loras_.clear();
            applied_lora_compat_ = H3LoraCompatMode::Exact;
            return false;
        }
        applied_loras_ = std::move(norm_target);
        applied_lora_compat_ = opts_.lora_compat;
    } else {
        applied_lora_compat_ = H3LoraCompatMode::Exact;
    }
    const auto t1 = std::chrono::steady_clock::now();
    lora_fold_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool H3Model::load_persistent_weights(
    const std::string& model_path,
    std::span<const H3LoraSpec> initial_loras,
    std::string* err)
{
    std::vector<H3LoraSpec> norm_loras = normalize_loras(initial_loras);
    if (weights_loaded_ && loaded_model_path_ == model_path) {
        return reconfigure_loras(norm_loras, err, nullptr);
    }

    release();
    struct LoadFailGuard {
        H3Model* self;
        bool committed = false;
        ~LoadFailGuard() {
            if (!committed) {
                self->release();
            }
        }
    } load_fail_guard{this, false};

    adaln_precomp_ms_ = 0.0;
    lora_fold_ms_ = 0.0;
    peak_vram_mib_ = 0.0;

    if (hipSetDevice(0) != hipSuccess) {
        if (err) *err = "hipSetDevice(0) failed";
        return false;
    }
    if (hipStreamCreate(&stream_) != hipSuccess) {
        if (err) *err = "hipStreamCreate failed";
        return false;
    }
    if (!blas_.init(32ull * 1024ull * 1024ull, nullptr, err)) {
        return false;
    }
    if (!io_stage_.init()) {
        if (err) *err = "hipHostMalloc failed for H3Model io_stage_";
        return false;
    }

    if (!model_mmap_.open(model_path, err)) {
        return false;
    }
    model_mmap_.advise(POSIX_MADV_WILLNEED);

    if (!validate_lossless_quant_policy(model_mmap_, err)) {
        return false;
    }
    if (!probe_h3_dit_entries(model_mmap_, dit_probe_, err)) {
        return false;
    }
    if (dit_probe_.variant == H3DitArchVariant::T2VA_Ref2VA &&
        (model_path.find("fl2v") != std::string::npos ||
         model_path.find("FL2V") != std::string::npos ||
         model_path.find("first_last") != std::string::npos)) {
        dit_probe_.variant = H3DitArchVariant::FL2VA;
        dit_probe_.default_mode = H3GenerationMode::FL2VA;
        dit_probe_.has_fl2va_guide = true;
    }
    if (!detect_h3_config(model_mmap_, cfg_, err)) {
        return false;
    }

    const size_t weight_cap = compute_exact_weight_arena_bytes(model_mmap_, cfg_, err);
    if (weight_cap == 0) {
        return false;
    }
    if (!weight_arena_.init(weight_cap)) {
        if (err) {
            *err = "Failed allocating weight_arena (" +
                   std::to_string(weight_cap / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
    }

    // Overlapped 3-stage PipelinedWeightStreamer -> weight_arena_ (with R1 B-tile preswizzle)
    {
        const size_t max_raw_bytes = compute_max_raw_linear_bytes(model_mmap_, cfg_);
        StaticArena repack_scratch;
        const size_t scratch_cap = 2ull * max_raw_bytes + (4ull * 1024ull * 1024ull);
        if (!repack_scratch.init(scratch_cap)) {
            if (err) *err = "Failed allocating temporary repack_scratch arena";
            return false;
        }
        void* d_stage0 = repack_scratch.alloc(max_raw_bytes, 256);
        void* d_stage1 = repack_scratch.alloc(max_raw_bytes, 256);

        hipStream_t dma_stream = nullptr;
        PipelinedWeightStreamer streamer;
        bool streamer_ok = false;
        if (d_stage0 && d_stage1 &&
            hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking) == hipSuccess) {
            std::string streamer_err;
            streamer_ok = streamer.init(
                PipelinedWeightStreamer::kDefaultHostSlotBytes,
                d_stage0, d_stage1, max_raw_bytes,
                dma_stream, stream_,
                /*cpu_threads=*/12, &streamer_err,
                &kernels::launch_repack_weight_i8_tiled);
        }

        struct DmaCleanup {
            PipelinedWeightStreamer& s;
            hipStream_t& ds;
            ~DmaCleanup() {
                s.release();
                if (ds != nullptr) {
                    (void)hipStreamDestroy(ds);
                    ds = nullptr;
                }
            }
        } cleanup{streamer, dma_stream};

        blocks_.resize(static_cast<size_t>(cfg_.num_layers));
        if (streamer_ok) {
            if (!non_block_.load_weights(model_mmap_, cfg_, weight_arena_, stream_, err, nullptr, &streamer)) {
                return false;
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                if (!blocks_[static_cast<size_t>(l)].load_weights(
                        model_mmap_, cfg_, l, weight_arena_, repack_scratch, stream_, err,
                        /*alloc_adaln_slots=*/false, nullptr, &streamer, /*preswizzle=*/true)) {
                    return false;
                }
            }
            if (!streamer.flush(err)) {
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize failed after PipelinedWeightStreamer flush";
                return false;
            }
        } else {
            repack_scratch.reset(0);
            if (!non_block_.load_weights(model_mmap_, cfg_, weight_arena_, stream_, err, &io_stage_, nullptr)) {
                return false;
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                if (!blocks_[static_cast<size_t>(l)].load_weights(
                        model_mmap_, cfg_, l, weight_arena_, repack_scratch, stream_, err,
                        /*alloc_adaln_slots=*/false, &io_stage_, nullptr, /*preswizzle=*/true)) {
                    return false;
                }
            }
        }
    }
    update_peak_vram();

    loaded_model_path_ = model_path;
    applied_loras_.clear();
    applied_lora_compat_ = H3LoraCompatMode::Exact;
    applied_q_norm_temp_scale_ = 1.0f;

    if (!non_block_.snapshot_refiner_clean_backup(stream_, err)) {
        return false;
    }

    if (!norm_loras.empty()) {
        if (!apply_loras_inplace(norm_loras, err, nullptr)) {
            return false;
        }
        applied_loras_ = std::move(norm_loras);
        applied_lora_compat_ = opts_.lora_compat;
    }

    weights_loaded_ = true;
    load_fail_guard.committed = true;
    return true;
}

bool H3Model::load_all_weights(const H3ModelLoadOptions& opts, std::string* err) {
    opts_ = opts;
    std::vector<H3LoraSpec> active_loras = opts.loras;
    if (active_loras.empty() && !opts.lora_path.empty() && opts.lora_strength != 0.0f) {
        active_loras.push_back(H3LoraSpec{opts.lora_path, opts.lora_strength, false});
    }
    return load_persistent_weights(opts.model_path, active_loras, err);
}

bool H3Model::init_weights_only(const H3ModelLoadOptions& opts, std::string* err) {
    return load_all_weights(opts, err);
}

bool H3Model::build_expanded_mod_spans(
    const std::vector<H3SegmentDesc>& segs,
    const int32_t* text_token_tags,
    int32_t text_len,
    int32_t seq_len,
    std::string* err)
{
    expanded_spans_.clear();
    has_audio_seg_ = false;
    has_video_seg_ = false;
    if (segs.empty()) {
        if (err) *err = "Empty segment table";
        return false;
    }

    int32_t expected_start = 0;
    for (const auto& s : segs) {
        if (s.start != expected_start || s.stop <= s.start || s.stop > seq_len) {
            if (err) *err = "Non-contiguous or out-of-bounds segment in build_expanded_mod_spans";
            return false;
        }
        expected_start = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);

        if (kind == H3SegmentKind::Audio) {
            audio_seg_desc_ = s;
            has_audio_seg_ = true;
        } else if (kind == H3SegmentKind::Video) {
            video_seg_desc_ = s;
            has_video_seg_ = true;
        }

        if (kind == H3SegmentKind::Text && text_token_tags != nullptr) {
            const int32_t len = s.stop - s.start;
            if (len != text_len) {
                if (err) *err = "Text segment length mismatch against text_token_tags";
                return false;
            }
            int32_t run_start = 0;
            for (int32_t i = 1; i <= len; ++i) {
                if (i == len || text_token_tags[i] != text_token_tags[run_start]) {
                    const int32_t tag = text_token_tags[run_start];
                    if (tag < 0 || tag > 2) {
                        if (err) *err = "Invalid modality tag in text_token_tags (expected 0..2)";
                        return false;
                    }
                    expanded_spans_.push_back(ExpandedModSpan{
                        s.start + run_start,
                        s.start + i,
                        H3SegmentKind::Text,
                        tag
                    });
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
            expanded_spans_.push_back(ExpandedModSpan{s.start, s.stop, kind, tag});
        }
    }
    if (expected_start != seq_len) {
        if (err) *err = "Segments do not cover full seq_len";
        return false;
    }
    if (!has_video_seg_) {
        if (err) *err = "Missing target Video segment in H3CondPackage";
        return false;
    }
    return true;
}

void H3Model::fill_step_mod_segments(
    int32_t idx_v,
    int32_t idx_a,
    int32_t idx_vcond,
    int32_t idx_acond,
    ModSegment* dst_segments) const
{
    for (size_t i = 0; i < expanded_spans_.size(); ++i) {
        const auto& sp = expanded_spans_[i];
        int32_t t_idx = idx_v;
        switch (sp.kind) {
            case H3SegmentKind::Text:      t_idx = idx_v; break;
            case H3SegmentKind::Video:     t_idx = idx_v; break;
            case H3SegmentKind::Audio:     t_idx = idx_a; break;
            case H3SegmentKind::CondVideo: t_idx = (idx_vcond >= 0) ? idx_vcond : idx_v; break;
            case H3SegmentKind::RefAudio:  t_idx = (idx_acond >= 0) ? idx_acond : idx_a; break;
        }
        dst_segments[i] = ModSegment{
            sp.start,
            sp.stop,
            t_idx * 3 + sp.tag
        };
    }
}

int32_t H3Model::compute_spark_sink_kv1(
    bool has_vid,
    const H3SegmentDesc& vid_seg,
    int32_t first_visual_seg_start) const noexcept
{
    if (opts_.sink_decouple && first_visual_seg_start >= 0) {
        return (first_visual_seg_start + 63) / 64;
    }
    return has_vid ? ((vid_seg.start + 63) / 64) : 0;
}

int32_t H3Model::compute_spark_boundary_qb(
    bool has_vid,
    const H3SegmentDesc& vid_seg,
    int32_t first_visual_seg_start) const noexcept
{
    const int32_t b_row = (opts_.sink_decouple && first_visual_seg_start >= 0)
                              ? first_visual_seg_start
                              : (has_vid ? vid_seg.start : -1);
    return (b_row >= 0 && ((b_row & 63) != 0)) ? (b_row / 64) : -1;
}

void H3Model::configure_layer_spark(
    int layer_idx,
    int32_t seq_len,
    bool step_use_spark,
    float step_topk,
    bool has_aud,
    const H3SegmentDesc& aud_seg,
    int32_t spark_boundary_qb,
    bool ctrl_active,
    bool& out_layer_use_spark,
    float& out_layer_topk,
    kernels::SparkExecOpts& out_sopts) const noexcept
{
    out_layer_use_spark = step_use_spark;
    out_layer_topk = step_topk;
    out_sopts = kernels::SparkExecOpts{};
    out_sopts.d_topk_ratio = d_spark_topk_ratio_;
    out_sopts.exact_stride_cap = spark_exact_stride_cap_;
    out_sopts.boundary_qb = spark_boundary_qb;
    if (opts_.sink_decouple && has_aud && aud_seg.stop > aud_seg.start) {
        out_sopts.dense_q_row_start = aud_seg.start;
        out_sopts.dense_q_row_end = aud_seg.stop;
    }
    if (opts_.cube_sparse && opts_.cube_sparse_v2) {
        out_sopts.d_temporal_halo_prev_next = d_temporal_halo_prev_next_;
        if (anchor_qb_end_ > anchor_qb_start_ && anchor_min_topk_ > 0.0f) {
            out_sopts.anchor_qb_start = anchor_qb_start_;
            out_sopts.anchor_qb_end = anchor_qb_end_;
            out_sopts.anchor_min_topk = anchor_min_topk_;
        }
        if (d_brick_priority_ != nullptr && brick_priority_alpha_ > 0.0f) {
            out_sopts.d_brick_priority = d_brick_priority_;
            out_sopts.brick_priority_alpha = brick_priority_alpha_;
        }
    }
    if (opts_.layer_adaptive_topk && step_use_spark && layer_idx >= 0 &&
        static_cast<size_t>(layer_idx) < h_layer_spark_topk_.size() &&
        d_layer_spark_topk_ != nullptr) {
        out_layer_topk = h_layer_spark_topk_[static_cast<size_t>(layer_idx)];
        out_sopts.d_topk_ratio = d_layer_spark_topk_ + layer_idx;
    }
    const bool is_outlier = opts_.outlier_layer_protect && layer_idx >= 0 &&
                            static_cast<size_t>(layer_idx) < layer_is_outlier_.size() &&
                            layer_is_outlier_[static_cast<size_t>(layer_idx)];
    const bool prev_is_outlier = opts_.outlier_layer_protect && layer_idx > 0 &&
                                 static_cast<size_t>(layer_idx - 1) < layer_is_outlier_.size() &&
                                 layer_is_outlier_[static_cast<size_t>(layer_idx - 1)];
    if (is_outlier && step_use_spark) {
        const bool is_high_res = (seq_len > H3DiTBlock::kLongSeqAttnThreshold) || (vid_tokens_ >= 60000);
        if (!is_high_res) {
            if (opts_.cube_sparse_v2) {
                // Cube-Sparse 2.0: 544p B1 outlier layers use high-fidelity Spark (0.36) instead of full Dense (1.00)
                out_layer_use_spark = true;
                out_layer_topk = std::max(out_layer_topk, opts_.outlier_b1_topk);
                if (opts_.layer_adaptive_topk && d_layer_spark_topk_ != nullptr &&
                    layer_idx >= 0 && static_cast<size_t>(layer_idx) < h_layer_spark_topk_.size()) {
                    out_sopts.d_topk_ratio = d_layer_spark_topk_ + layer_idx;
                } else {
                    out_sopts.d_topk_ratio = d_outlier_spark_topk_ratio_;
                }
            } else {
                // 544p B1: pin L00, L49, and detected QK-norm outlier layers to full Dense
                out_layer_use_spark = false;
                out_sopts.d_topk_ratio = nullptr;
            }
        } else {
            // 1088p B2: keep Spark ON with elevated high-fidelity Top-K (avoid quadratic dense tax)
            out_layer_topk = std::max(out_layer_topk, opts_.outlier_b2_topk);
            if (opts_.layer_adaptive_topk && d_layer_spark_topk_ != nullptr &&
                layer_idx >= 0 && static_cast<size_t>(layer_idx) < h_layer_spark_topk_.size()) {
                out_sopts.d_topk_ratio = d_layer_spark_topk_ + layer_idx;
            } else {
                out_sopts.d_topk_ratio = d_outlier_spark_topk_ratio_;
            }
        }
    }
    out_sopts.reuse_exact_mask = out_layer_use_spark && (spark_layer_mask_reuse_ >= 2) &&
                                 ((layer_idx % spark_layer_mask_reuse_) != 0) &&
                                 !is_outlier && !prev_is_outlier &&
                                 !(ctrl_active && layer_idx > 0 && ctrl_->control_index_for_base_layer(layer_idx - 1) >= 0);
}

bool H3Model::capture_backbone_graph(
    GraphRunner& runner,
    bool use_spark,
    float spark_topk,
    bool with_controlnet,
    std::string* err)
{
    const int32_t n_mod_segs = static_cast<int32_t>(expanded_spans_.size());
    const int32_t spark_sink_kv1 = compute_spark_sink_kv1(has_video_seg_, video_seg_desc_, first_visual_seg_start_);
    const int32_t spark_boundary_qb = compute_spark_boundary_qb(has_video_seg_, video_seg_desc_, first_visual_seg_start_);
    const bool ctrl_active = with_controlnet && ctrl_ != nullptr && ctrl_->enabled() && ctrl_->embed_ready();
    if (!runner.begin_capture(stream_)) {
        if (err) *err = "GraphRunner::begin_capture failed";
        return false;
    }
    if (ctrl_active) {
        if (!ctrl_->before_block0(/*is_uncond=*/false, d_h_work_, block_ws_[0], blas_, stream_, err,
                                  opts_.cube_sparse ? d_perm_idx_ : nullptr)) {
            (void)runner.end_capture_and_instantiate(stream_);
            runner.reset();
            return false;
        }
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        bool layer_use_spark = use_spark;
        float layer_topk = spark_topk;
        kernels::SparkExecOpts sopts{};
        configure_layer_spark(
            l, seq_len_, use_spark, spark_topk, has_audio_seg_, audio_seg_desc_,
            spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
        if (!blocks_[static_cast<size_t>(l)].forward_body(
                d_h_work_,
                d_mod_segments_,
                n_mod_segs,
                d_cos_,
                d_sin_,
                seq_len_,
                block_ws_[static_cast<size_t>(l)],
                layer_use_spark,
                layer_topk,
                stream_,
                /*q_row_start=*/0,
                /*spark_sink_kv0=*/0,
                spark_sink_kv1,
                &sopts)) {
            (void)runner.end_capture_and_instantiate(stream_);
            runner.reset();
            if (err) *err = "H3DiTBlock::forward_body failed during graph capture at layer " + std::to_string(l);
            return false;
        }
        if (ctrl_active) {
            const int32_t ci = ctrl_->control_index_for_base_layer(l);
            if (ci >= 0) {
                const auto& lws_ref = block_ws_[static_cast<size_t>(l)];
                const bool reuse_base_spark_mask =
                    use_spark && layer_use_spark && !lws_ref.chunked_attn && lws_ref.preserve_spark_mask;
                if (!ctrl_->after_block(
                        ci, /*is_uncond=*/false, d_h_work_, d_cos_, d_sin_,
                        lws_ref, blas_,
                        use_spark, spark_topk, /*spark_sink_kv0=*/0, spark_sink_kv1, stream_, err,
                        d_spark_topk_ratio_, reuse_base_spark_mask)) {
                    (void)runner.end_capture_and_instantiate(stream_);
                    runner.reset();
                    return false;
                }
            }
        }
    }
    if (ctrl_active) {
        if (!ctrl_->join_dma_on_compute_stream(stream_, err)) {
            (void)runner.end_capture_and_instantiate(stream_);
            runner.reset();
            return false;
        }
    }
    if (!runner.end_capture_and_instantiate(stream_)) {
        if (err) *err = "GraphRunner::end_capture_and_instantiate failed";
        return false;
    }
    return true;
}

bool H3Model::capture_chunked_layer_graphs(
    std::vector<GraphRunner>& runners,
    bool is_uncond,
    bool use_spark,
    float spark_topk,
    std::string* err)
{
    for (auto& g : runners) {
        g.reset();
    }
    runners.clear();
    runners.resize(static_cast<size_t>(cfg_.num_layers));

    const int32_t S = is_uncond ? uncond_.seq_len : seq_len_;
    const bool has_aud = is_uncond ? uncond_.has_audio_seg : has_audio_seg_;
    const H3SegmentDesc aud_seg = is_uncond ? uncond_.audio_seg : audio_seg_desc_;
    const bool has_vid = is_uncond ? uncond_.has_video_seg : has_video_seg_;
    const H3SegmentDesc vid_seg = is_uncond ? uncond_.video_seg : video_seg_desc_;
    const int32_t first_vis_start = is_uncond ? uncond_.first_visual_seg_start : first_visual_seg_start_;
    const int32_t n_mod_segs = static_cast<int32_t>(is_uncond ? uncond_.expanded_spans.size() : expanded_spans_.size());
    const ModSegment* d_mod_segs = is_uncond ? uncond_.d_mod_segments : d_mod_segments_;
    const float* d_cos = is_uncond ? uncond_.d_cos : d_cos_;
    const float* d_sin = is_uncond ? uncond_.d_sin : d_sin_;
    __hip_bfloat16* d_h_work = (is_uncond && uncond_.use_custom_bws) ? uncond_.d_h_work : d_h_work_;
    const int32_t spark_sink_kv1 = compute_spark_sink_kv1(has_vid, vid_seg, first_vis_start);
    const int32_t spark_boundary_qb = compute_spark_boundary_qb(has_vid, vid_seg, first_vis_start);

    const bool do_aud_vel = is_uncond ? uncond_.captured_include_audio : captured_graph_include_audio_;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        H3BlockWorkspace lws = (is_uncond && uncond_.use_custom_bws)
                                   ? uncond_.custom_bws
                                   : block_ws_[static_cast<size_t>(l)];
        if (is_uncond && uncond_.use_custom_bws) {
            adaln_table_.bind_layer_to_workspace(l, lws);
        }
        bool layer_use_spark = use_spark;
        float layer_topk = spark_topk;
        kernels::SparkExecOpts sopts{};
        configure_layer_spark(
            l, S, use_spark, spark_topk, has_aud, aud_seg,
            spark_boundary_qb, /*ctrl_active=*/false, layer_use_spark, layer_topk, sopts);
        int32_t layer_q_start = 0;
        int32_t layer_q_end = -1;
        if (l == cfg_.num_layers - 1 && has_vid) {
            int32_t s0 = vid_seg.start;
            int32_t s1 = vid_seg.stop;
            if (do_aud_vel && has_aud && aud_seg.stop > aud_seg.start) {
                s0 = std::min(s0, aud_seg.start);
                s1 = std::max(s1, aud_seg.stop);
            }
            if (s0 >= 0 && s0 < s1 && s1 <= S) {
                layer_q_start = s0;
                layer_q_end = s1;
            }
        }

        auto& gr = runners[static_cast<size_t>(l)];
        if (!gr.begin_capture(stream_)) {
            for (auto& x : runners) x.reset();
            runners.clear();
            if (err) *err = "GraphRunner::begin_capture failed for chunked layer " + std::to_string(l);
            return false;
        }
        if (!blocks_[static_cast<size_t>(l)].forward_body(
                d_h_work, d_mod_segs, n_mod_segs, d_cos, d_sin, S, lws,
                layer_use_spark, layer_topk, stream_, layer_q_start,
                /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
            (void)gr.end_capture_and_instantiate(stream_);
            for (auto& x : runners) x.reset();
            runners.clear();
            if (err) *err = "forward_body failed capturing chunked layer graph " + std::to_string(l);
            return false;
        }
        if (!gr.end_capture_and_instantiate(stream_)) {
            for (auto& x : runners) x.reset();
            runners.clear();
            if (err) *err = "GraphRunner::end_capture_and_instantiate failed for chunked layer " + std::to_string(l);
            return false;
        }
    }
    return true;
}

bool H3Model::init_session(
    const H3ModelLoadOptions& opts,
    const H3CondPackage& pkg,
    const H3TimestepSchedule& sched,
    std::string* err)
{
    if (!weights_loaded_) {
        if (err) *err = "H3Model::init_session requires load_persistent_weights() first";
        return false;
    }

    const bool eff_dc_fbcache = opts.is_pass2_stage ? false : opts.dc_fbcache;
    const bool eff_taylorseer = opts.is_pass2_stage ? false : opts.taylorseer;
    const float eff_tvd_beta = (std::isfinite(opts.tvd_beta) && opts.tvd_beta > 0.0f) ? opts.tvd_beta : 0.0f;
    const float eff_attn_temp = (std::isfinite(opts.attn_temp_scale) && opts.attn_temp_scale > 0.0f)
                                    ? opts.attn_temp_scale
                                    : 1.0f;
    // v0.6.0 Wave 2: Keep session arenas & captured graphs warm across matching requests (e.g. H3-Image).
    const bool can_warm_reuse =
        session_ready_ && opts.keep_session_arena_warm &&
        seq_len_ == pkg.seq_len &&
        text_len_ == pkg.text_len &&
        unique_t_count_ == static_cast<int32_t>(sched.unique_t.size()) &&
        vid_t_ == static_cast<int32_t>(pkg.video_shape[2]) &&
        vid_h_ == static_cast<int32_t>(pkg.video_shape[3]) &&
        vid_w_ == static_cast<int32_t>(pkg.video_shape[4]) &&
        aud_t_ == static_cast<int32_t>(pkg.audio_shape[3]) &&
        video_numel_ == pkg.video_numel &&
        audio_numel_ == pkg.audio_numel &&
        opts_.reuse_kv == opts.reuse_kv &&
        opts_.lock_audio == opts.lock_audio &&
        opts_.mlp_chunk_tokens == opts.mlp_chunk_tokens &&
        opts_.spark_layer_mask_reuse == opts.spark_layer_mask_reuse &&
        opts_.cube_sparse == opts.cube_sparse &&
        opts_.cube_sparse_v2 == opts.cube_sparse_v2 &&
        opts_.layer_adaptive_topk == opts.layer_adaptive_topk &&
        opts_.layer_adaptive_action == opts.layer_adaptive_action &&
        opts_.image_fast_prefix_kv == opts.image_fast_prefix_kv &&
        opts_.cn_cache_stride == opts.cn_cache_stride &&
        opts_.cn_share_spark_mask == opts.cn_share_spark_mask &&
        opts_.taylorseer == eff_taylorseer &&
        opts_.sink_decouple == opts.sink_decouple &&
        opts_.outlier_layer_protect == opts.outlier_layer_protect &&
        opts_.ctrl_active == opts.ctrl_active &&
        opts_.dc_fbcache == eff_dc_fbcache &&
        std::abs(opts_.attn_temp_scale - eff_attn_temp) <= 1e-6f &&
        !opts.cube_sparse && (reuse_rows_ == 0) &&
        (d_t_emb_all_ != nullptr) && (d_final_adaln_table_ != nullptr) &&
        (d_h_static_ != nullptr) && (d_h_work_ != nullptr) &&
        (d_step_desc_ != nullptr) && (h_step_desc_pinned_ != nullptr);

    if (can_warm_reuse) {
        const size_t prev_n_mod_segs = expanded_spans_.size();
        if (build_expanded_mod_spans(pkg.segments, pkg.text_token_tags, text_len_, seq_len_, err) &&
            expanded_spans_.size() == prev_n_mod_segs) {
            (void)hipStreamSynchronize(stream_);
            release_uncond_branch();
            opts_.enable_step_megagraph = opts.enable_step_megagraph;
            opts_.cfg_cache = opts.cfg_cache;
            opts_.tvd_beta = eff_tvd_beta;
            opts_.enable_segmented_cn_graph = opts.enable_segmented_cn_graph;
            opts_.keep_session_arena_warm = opts.keep_session_arena_warm;
            opts_.graph_lru_capacity = opts.graph_lru_capacity;
            graph_lru_pool_.set_capacity(static_cast<size_t>(std::max<int32_t>(0, opts_.graph_lru_capacity)));

            const auto& dims = non_block_.dims();
            const int32_t hidden = dims.hidden_size;
            const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
            const size_t warm_stage_mark = act_arena_.mark();
            auto* d_ut = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(unique_t_count_) * sizeof(float), 256));
            H3ModulesWorkspace te_ws{};
            bool warm_ok = (d_ut != nullptr) &&
                           non_block_.allocate_workspace(act_arena_, unique_t_count_, 1, 1, 1, te_ws, err,
                                                         /*alloc_legacy_proj_scratch=*/false) &&
                           io_stage_.h2d(d_ut, sched.unique_t.data(),
                                         static_cast<size_t>(unique_t_count_) * sizeof(float), stream_) &&
                           non_block_.forward_time_embedder(blas_, d_ut, unique_t_count_, d_t_emb_all_,
                                                            d_t_emb_all_f32_, te_ws, stream_, err) &&
                           (hipStreamSynchronize(stream_) == hipSuccess);
            act_arena_.reset(warm_stage_mark);
            if (warm_ok) {
                const auto t_pre0 = std::chrono::steady_clock::now();
                if (has_joint_adaln_for(sched.unique_t)) {
                    std::vector<int32_t> src_idx(static_cast<size_t>(unique_t_count_), -1);
                    for (int32_t m = 0; m < unique_t_count_; ++m) {
                        for (size_t j = 0; j < joint_adaln_unique_t_.size(); ++j) {
                            if (std::abs(joint_adaln_unique_t_[j] - sched.unique_t[static_cast<size_t>(m)]) <= 1e-5f) {
                                src_idx[static_cast<size_t>(m)] = static_cast<int32_t>(j);
                                break;
                            }
                        }
                    }
                    const size_t row_group_elems = static_cast<size_t>(n_mod) * static_cast<size_t>(hidden);
                    for (int l = 0; warm_ok && l < cfg_.num_layers; ++l) {
                        const auto src_ptrs = joint_adaln_table_.layer_ptrs(l);
                        const auto dst_ptrs = adaln_table_.layer_ptrs(l);
                        for (int k = 0; warm_ok && k < 6; ++k) {
                            int32_t m = 0;
                            while (m < unique_t_count_) {
                                int32_t run = 1;
                                while (m + run < unique_t_count_ &&
                                       src_idx[static_cast<size_t>(m + run)] == src_idx[static_cast<size_t>(m)] + run) {
                                    ++run;
                                }
                                const size_t copy_bytes = static_cast<size_t>(run) * row_group_elems * sizeof(__hip_bfloat16);
                                if (hipMemcpyAsync(dst_ptrs[k] + static_cast<size_t>(m) * row_group_elems,
                                                   src_ptrs[k] + static_cast<size_t>(src_idx[static_cast<size_t>(m)]) * row_group_elems,
                                                   copy_bytes, hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                                    warm_ok = false;
                                    break;
                                }
                                m += run;
                            }
                        }
                    }
                    if (warm_ok && hipStreamSynchronize(stream_) != hipSuccess) {
                        warm_ok = false;
                    }
                } else {
                    adaln_arena_.reset(0);
                    H3AdalnPrecomputer precomp;
                    precomp.set_pack_threads(12);
                    warm_ok = precomp.precompute(model_mmap_, cfg_, d_t_emb_all_, unique_t_count_,
                                                 adaln_arena_, adaln_table_, stream_, err, nullptr, d_t_emb_all_f32_);
                    if (warm_ok) {
                        for (int l = 0; l < cfg_.num_layers; ++l) {
                            adaln_table_.bind_layer_to_workspace(l, block_ws_[static_cast<size_t>(l)]);
                        }
                    }
                }
                const auto t_pre1 = std::chrono::steady_clock::now();
                adaln_precomp_ms_ = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            }
            if (warm_ok) {
                warm_ok = non_block_.precompute_final_adaln_table(
                    blas_, d_t_emb_all_, unique_t_count_, d_final_adaln_table_,
                    mod_ws_.final_tsilu_bf16, stream_, err, d_t_emb_all_f32_);
            }
            if (warm_ok) {
                auto* d_pos = static_cast<double*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * 3 * sizeof(double), 256));
                warm_ok = (d_pos != nullptr) &&
                          io_stage_.h2d(d_pos, pkg.position_ids, static_cast<size_t>(seq_len_) * 3 * sizeof(double), stream_) &&
                          non_block_.forward_rope_from_f64(d_pos, seq_len_, d_cos_, d_sin_, stream_) &&
                          (hipStreamSynchronize(stream_) == hipSuccess);
                act_arena_.reset(warm_stage_mark);
            }
            if (warm_ok) {
                for (const auto& s : pkg.segments) {
                    const auto kind = static_cast<H3SegmentKind>(s.kind_code);
                    if (kind == H3SegmentKind::Video || kind == H3SegmentKind::Audio) {
                        continue;
                    }
                    __hip_bfloat16* dst_seg = d_h_static_ + static_cast<size_t>(s.start) * hidden;
                    if (kind == H3SegmentKind::Text) {
                        const int32_t seg_len = s.stop - s.start;
                        const size_t txt_bytes = static_cast<size_t>(seg_len) * static_cast<size_t>(pkg.text_dim) * sizeof(__hip_bfloat16);
                        if (pkg.text_dim == dims.text_dim) {
                            auto* d_txt = static_cast<__hip_bfloat16*>(act_arena_.alloc(txt_bytes, 256));
                            warm_ok = (d_txt != nullptr) &&
                                      io_stage_.h2d(d_txt, pkg.text_embeds, txt_bytes, stream_) &&
                                      non_block_.forward_token_refiner(blas_, d_txt, seg_len, dst_seg, mod_ws_, stream_, err) &&
                                      (hipStreamSynchronize(stream_) == hipSuccess);
                        } else if (pkg.text_dim == hidden) {
                            warm_ok = io_stage_.h2d(dst_seg, pkg.text_embeds, txt_bytes, stream_) &&
                                      (hipStreamSynchronize(stream_) == hipSuccess);
                        } else {
                            warm_ok = false;
                        }
                        act_arena_.reset(warm_stage_mark);
                    } else {
                        warm_ok = false;
                    }
                    if (!warm_ok) break;
                }
            }
            if (warm_ok) {
                const auto& m0 = sched.step_maps[0];
                fill_step_mod_segments(m0.idx_v, m0.idx_a, m0.idx_vcond, m0.idx_acond, h_mod_segments_pinned_);
                h_final_mod_rows_pinned_[0] = m0.idx_v;
                h_final_mod_rows_pinned_[1] = (m0.idx_a >= 0) ? m0.idx_a : 0;
                warm_ok = (hipMemcpyAsync(d_mod_segments_, h_mod_segments_pinned_,
                                          expanded_spans_.size() * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) == hipSuccess) &&
                          (hipMemcpyAsync(d_final_mod_rows_, h_final_mod_rows_pinned_,
                                          2ull * sizeof(int32_t), hipMemcpyHostToDevice, stream_) == hipSuccess) &&
                          (hipMemsetAsync(d_nan_flag_, 0, sizeof(uint32_t), stream_) == hipSuccess) &&
                          (hipStreamSynchronize(stream_) == hipSuccess);
            }
            if (warm_ok) {
                invalidate_device_prefix_kv_cache();
                cn_resid_cache_valid_ = false;
                cn_resid_cache_step_ = -1;
                taylor_prev_valid_ = false;
                graph_lru_pool_.invalidate_mismatching_epoch(session_arena_epoch_digest());
                update_peak_vram();
                return true;
            }
        }
    }

    release_session();
    struct SessFailGuard {
        H3Model* self;
        bool committed = false;
        ~SessFailGuard() {
            if (!committed) {
                self->release_session();
            }
        }
    } sess_fail_guard{this, false};

    opts_.reuse_kv = opts.reuse_kv;
    opts_.lock_audio = opts.lock_audio;
    opts_.mlp_chunk_tokens = opts.mlp_chunk_tokens;
    opts_.max_seq_len_hint = opts.max_seq_len_hint;
    opts_.max_text_len_hint = opts.max_text_len_hint;
    opts_.spark_layer_mask_reuse = opts.spark_layer_mask_reuse;
    opts_.spark_topk_max_hint = opts.spark_topk_max_hint;
    opts_.cube_sparse = opts.cube_sparse;
    opts_.sink_decouple = opts.sink_decouple;
    opts_.outlier_layer_protect = opts.outlier_layer_protect;
    opts_.outlier_qk_threshold = opts.outlier_qk_threshold;
    opts_.outlier_b2_topk = opts.outlier_b2_topk;
    opts_.ctrl_active = opts.ctrl_active;
    opts_.lora_compat = opts.lora_compat;
    opts_.enable_step_megagraph = opts.enable_step_megagraph;
    opts_.cfg_cache = opts.cfg_cache;
    opts_.is_pass2_stage = opts.is_pass2_stage;
    // Red-team hard lock: Stage B2 (is_pass2_stage == true) strictly disables DC-FBCache (+0 B VRAM).
    opts_.dc_fbcache = eff_dc_fbcache;
    opts_.tvd_beta = eff_tvd_beta;
    opts_.attn_temp_scale = eff_attn_temp;
    opts_.enable_segmented_cn_graph = opts.enable_segmented_cn_graph;
    opts_.keep_session_arena_warm = opts.keep_session_arena_warm;
    opts_.graph_lru_capacity = opts.graph_lru_capacity;
    opts_.cube_sparse_v2 = opts.cube_sparse_v2;
    opts_.layer_adaptive_topk = opts.layer_adaptive_topk;
    opts_.layer_adaptive_action = opts.layer_adaptive_action;
    opts_.outlier_b1_topk = opts.outlier_b1_topk;
    opts_.image_fast_prefix_kv = opts.image_fast_prefix_kv;
    opts_.cn_cache_stride = opts.cn_cache_stride;
    opts_.cn_share_spark_mask = opts.cn_share_spark_mask;
    opts_.taylorseer = eff_taylorseer;
    graph_lru_pool_.set_capacity(static_cast<size_t>(std::max<int32_t>(0, opts_.graph_lru_capacity)));

    const auto& dims = non_block_.dims();
    seq_len_ = pkg.seq_len;
    unique_t_count_ = static_cast<int32_t>(sched.unique_t.size());
    text_len_ = pkg.text_len;
    vid_t_ = static_cast<int32_t>(pkg.video_shape[2]);
    vid_h_ = static_cast<int32_t>(pkg.video_shape[3]);
    vid_w_ = static_cast<int32_t>(pkg.video_shape[4]);
    vid_h_pad_ = ((vid_h_ + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
    vid_w_pad_ = ((vid_w_ + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
    vid_tokens_ = (vid_t_ / dims.patch_t) * (vid_h_pad_ / dims.patch_h) * (vid_w_pad_ / dims.patch_w);
    aud_t_ = static_cast<int32_t>(pkg.audio_shape[3]);
    aud_tokens_ = dims.audio_channels * aud_t_;
    video_numel_ = pkg.video_numel;
    audio_numel_ = pkg.audio_numel;

    if (seq_len_ <= 0 || unique_t_count_ <= 0 || sched.step_maps.empty()) {
        if (err) *err = "Invalid seq_len or empty schedule in H3Model::init_session";
        return false;
    }
    if (!build_expanded_mod_spans(pkg.segments, pkg.text_token_tags, text_len_, seq_len_, err)) {
        return false;
    }
    if ((video_seg_desc_.stop - video_seg_desc_.start) != vid_tokens_) {
        if (err) *err = "Target video segment token length mismatch against video_shape";
        return false;
    }
    if (has_audio_seg_ && (audio_seg_desc_.stop - audio_seg_desc_.start) != aud_tokens_) {
        if (err) *err = "Target audio segment token length mismatch against audio_shape";
        return false;
    }
    if (!io_stage_.init()) {
        if (err) *err = "hipHostMalloc failed for H3Model io_stage_";
        return false;
    }

    // Wave 3-B.3: Outlier layer auto-detection (L00 + L49 + max(|q_w * k_w|) > threshold)
    layer_is_outlier_.assign(static_cast<size_t>(cfg_.num_layers), false);
    if (opts_.outlier_layer_protect && cfg_.num_layers > 0) {
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const float max_prod = blocks_[static_cast<size_t>(l)].qk_norm_weight_max_abs_prod();
            layer_is_outlier_[static_cast<size_t>(l)] =
                (l == 0) || (l == cfg_.num_layers - 1) || (max_prod > opts_.outlier_qk_threshold);
        }
    }

    // Determine static spans (supports both standard [Text|CondVideo|RefAudio|Audio|Video]
    // and decoupled [Text|RefAudio|Audio|CondVideo|Video] two-segment layouts) and first visual start.
    static_end_row_ = 0;
    static_spans_.clear();
    first_visual_seg_start_ = -1;
    int32_t max_static_stop = 0;
    int32_t kv_static_end_row = 0;
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if ((kind == H3SegmentKind::CondVideo || kind == H3SegmentKind::Video) && first_visual_seg_start_ < 0) {
            first_visual_seg_start_ = s.start;
        }
        if (kind != H3SegmentKind::Audio && kind != H3SegmentKind::Video) {
            if (!static_spans_.empty() && static_spans_.back().stop == s.start) {
                static_spans_.back().stop = s.stop;
            } else {
                static_spans_.push_back(StaticRowSpan{s.start, s.stop});
            }
            max_static_stop = std::max(max_static_stop, s.stop);
        }
    }
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) {
            break;
        }
        static_end_row_ = s.stop;
    }
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Video) {
            break;
        }
        if (kind == H3SegmentKind::Audio && !opts.lock_audio) {
            break;
        }
        kv_static_end_row = s.stop;
    }
    const int32_t h_static_rows = (opts.lock_audio && has_audio_seg_)
                                      ? std::max(max_static_stop, audio_seg_desc_.stop)
                                      : max_static_stop;

    // Track B opt-in Spark configuration (default OFF -> lossless Track A)
    const int32_t alloc_seq_len = std::max(seq_len_, opts.max_seq_len_hint);
    const int32_t alloc_text_len = std::max<int32_t>(std::max(text_len_, opts.max_text_len_hint), 1);
    spark_layer_mask_reuse_ = std::max<int32_t>(1, opts.spark_layer_mask_reuse);
    const bool cn_mask_share = (opts_.ctrl_active || (ctrl_ != nullptr && ctrl_->enabled())) &&
                               ((alloc_seq_len <= H3DiTBlock::kLongSeqAttnThreshold) || opts_.cn_share_spark_mask);
    const bool preserve_spark_mask = (spark_layer_mask_reuse_ >= 2) || cn_mask_share;
    spark_exact_stride_cap_ = 0;
    float effective_topk_max_hint = opts.spark_topk_max_hint;
    if ((opts_.outlier_layer_protect || opts_.cube_sparse_v2 || opts_.layer_adaptive_topk) &&
        effective_topk_max_hint > 0.0f && effective_topk_max_hint < 1.0f) {
        effective_topk_max_hint = std::max(effective_topk_max_hint, opts_.outlier_b2_topk);
        if (opts_.cube_sparse_v2) {
            effective_topk_max_hint = std::max(effective_topk_max_hint, std::max(opts_.outlier_b1_topk, anchor_min_topk_));
        }
    }
    if (effective_topk_max_hint > 0.0f && effective_topk_max_hint < 1.0f) {
        const int32_t nk = (alloc_seq_len + 63) / 64;
        const int32_t sink_kv1 = compute_spark_sink_kv1(has_video_seg_, video_seg_desc_, first_visual_seg_start_);
        int32_t cap = static_cast<int32_t>(std::ceil(
            static_cast<double>(nk) * static_cast<double>(effective_topk_max_hint))) + sink_kv1 + 16;
        cap = std::min(nk, std::max<int32_t>(cap, 16));
        if (cap < nk) {
            spark_exact_stride_cap_ = cap;
        }
    }
    reuse_rows_ = (opts.reuse_kv && alloc_seq_len <= H3DiTBlock::kLongSeqAttnThreshold)
                      ? ((kv_static_end_row / 128) * 128)
                      : 0;
    if (reuse_rows_ >= seq_len_) {
        reuse_rows_ = 0;
    }
    kv_cache_valid_ = false;
    kv_layer_elems_ = static_cast<size_t>(reuse_rows_) * 2ull *
                      static_cast<size_t>(cfg_.num_heads) * static_cast<size_t>(cfg_.head_dim);
    kv_layer_bytes_ = kv_layer_elems_ * sizeof(__hip_bfloat16);

    // -------------------------------------------------------------------------
    // Step 1: Allocate adaln_arena_ and exact act_arena_ (with union between
    // 50-block workspace and pre/post non-block workspace; zero legacy proj_f32).
    // -------------------------------------------------------------------------
    const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
    const size_t adaln_bytes = H3AdalnTable::required_bytes(
        cfg_.num_layers, unique_t_count_, n_mod, cfg_.hidden_size) + 4096ull;
    if (!adaln_arena_.init(adaln_bytes)) {
        if (err) *err = "Failed allocating adaln_arena";
        return false;
    }
    // Slice joint B1+B2 AdaLN cache into adaln_arena_ BEFORE allocating act_arena_
    // so ultra-long non-windowed Pass 2 (S > 170k, e.g. 362f) can free the ~498 MiB
    // joint_adaln_arena_ before peak Stage B2 activation allocation.
    bool adaln_sliced_from_joint = false;
    double joint_adaln_copy_ms = 0.0;
    if (has_joint_adaln_for(sched.unique_t)) {
        const auto t_jp0 = std::chrono::steady_clock::now();
        if (!adaln_table_.allocate(adaln_arena_, cfg_.num_layers, unique_t_count_, n_mod, cfg_.hidden_size)) {
            if (err) *err = "Failed allocating adaln_table_ from adaln_arena_ during joint slice copy";
            return false;
        }
        std::vector<int32_t> src_idx(static_cast<size_t>(unique_t_count_), -1);
        for (int32_t m = 0; m < unique_t_count_; ++m) {
            for (size_t j = 0; j < joint_adaln_unique_t_.size(); ++j) {
                if (std::abs(joint_adaln_unique_t_[j] - sched.unique_t[static_cast<size_t>(m)]) <= 1e-5f) {
                    src_idx[static_cast<size_t>(m)] = static_cast<int32_t>(j);
                    break;
                }
            }
            if (src_idx[static_cast<size_t>(m)] < 0) {
                if (err) *err = "Joint AdaLN index lookup failed";
                return false;
            }
        }
        const size_t row_group_elems = static_cast<size_t>(n_mod) * static_cast<size_t>(cfg_.hidden_size);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto src_ptrs = joint_adaln_table_.layer_ptrs(l);
            const auto dst_ptrs = adaln_table_.layer_ptrs(l);
            for (int k = 0; k < 6; ++k) {
                int32_t m = 0;
                while (m < unique_t_count_) {
                    int32_t run = 1;
                    while (m + run < unique_t_count_ &&
                           src_idx[static_cast<size_t>(m + run)] == src_idx[static_cast<size_t>(m)] + run) {
                        ++run;
                    }
                    const size_t copy_bytes = static_cast<size_t>(run) * row_group_elems * sizeof(__hip_bfloat16);
                    if (hipMemcpyAsync(dst_ptrs[k] + static_cast<size_t>(m) * row_group_elems,
                                       src_ptrs[k] + static_cast<size_t>(src_idx[static_cast<size_t>(m)]) * row_group_elems,
                                       copy_bytes, hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (err) *err = "GPU D2D slice copy from joint_adaln_table_ failed";
                        return false;
                    }
                    m += run;
                }
            }
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed after joint AdaLN D2D slice copy";
            return false;
        }
        if (opts.is_pass2_stage && alloc_seq_len > 170000) {
            clear_joint_adaln_cache();
        }
        adaln_sliced_from_joint = true;
        const auto t_jp1 = std::chrono::steady_clock::now();
        joint_adaln_copy_ms = std::chrono::duration<double, std::milli>(t_jp1 - t_jp0).count();
    }

    int32_t max_vid_patch_tok = vid_tokens_;
    for (const auto& cv : pkg.cond_videos) {
        const int32_t tc = static_cast<int32_t>(cv.shape[2]);
        const int32_t hc = ((static_cast<int32_t>(cv.shape[3]) + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
        const int32_t wc = ((static_cast<int32_t>(cv.shape[4]) + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
        const int32_t nt = (tc / dims.patch_t) * (hc / dims.patch_h) * (wc / dims.patch_w);
        max_vid_patch_tok = std::max(max_vid_patch_tok, nt);
    }
    int32_t max_aud_patch_tok = std::max<int32_t>(aud_tokens_, 1);
    for (const auto& ca : pkg.cond_audios) {
        max_aud_patch_tok = std::max<int32_t>(
            max_aud_patch_tok, dims.audio_channels * static_cast<int32_t>(ca.shape[3]));
    }

    const int32_t half_rot = cfg_.rot_dim / 2;
    const size_t n_mod_segs = expanded_spans_.size();
    const size_t inner  = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim;
    const size_t ffn    = static_cast<size_t>(cfg_.ffn_size);
    const size_t hidden = static_cast<size_t>(cfg_.hidden_size);
    const size_t t_emb_bytes = align256(static_cast<size_t>(unique_t_count_) * dims.time_embed_dim * sizeof(__hip_bfloat16));
    const size_t t_emb_f32_bytes = dims.use_adaln_curves
        ? align256(static_cast<size_t>(unique_t_count_) * dims.time_embed_dim * sizeof(float))
        : 0ull;
    const size_t final_adaln_bytes = align256(
        static_cast<size_t>(unique_t_count_) * dims.final_modalities * 2ull * hidden * sizeof(__hip_bfloat16));

    const int32_t cube_v2_blocks = (seq_len_ + 63) / 64;
    const size_t wave3_extra_bytes =
        (opts_.layer_adaptive_topk ? align256(static_cast<size_t>(std::max<int32_t>(cfg_.num_layers, 1)) * sizeof(float)) : 0ull) +
        ((opts_.cube_sparse && opts_.cube_sparse_v2)
             ? (align256(static_cast<size_t>(cube_v2_blocks) * 2ull * sizeof(int32_t)) +
                align256(static_cast<size_t>(cube_v2_blocks) * sizeof(float)))
             : 0ull);

    const size_t persistent_bytes =
        t_emb_bytes +                                                                              // d_t_emb_all_
        t_emb_f32_bytes +                                                                          // d_t_emb_all_f32_
        final_adaln_bytes +                                                                        // d_final_adaln_table_
        2ull * align256(static_cast<size_t>(seq_len_) * half_rot * sizeof(float)) +                // d_cos_, d_sin_
        align256(static_cast<size_t>(std::max<int32_t>(h_static_rows, 1)) * hidden * sizeof(__hip_bfloat16)) + // d_h_static_
        align256(static_cast<size_t>(alloc_seq_len) * hidden * sizeof(__hip_bfloat16)) +           // d_h_work_
        align256(n_mod_segs * sizeof(ModSegment)) +                                                // d_mod_segments_
        5ull * 256ull +                                                                            // d_spark_topk_ratio_, d_outlier_spark_topk_ratio_, d_final_mod_rows_, d_step_desc_, d_nan_flag_
        (opts_.cube_sparse ? (2ull * align256(static_cast<size_t>(seq_len_) * sizeof(int32_t))) : 0ull) + // d_perm_idx_, d_inv_perm_idx_
        wave3_extra_bytes +
        2ull * align256(std::max<size_t>(video_numel_, 1) * sizeof(float)) +                       // d_video_in_, d_video_out_
        2ull * align256(std::max<size_t>(audio_numel_, 1) * sizeof(float)) +                       // d_audio_in_, d_audio_out_
        (reuse_rows_ > 0 ? (2ull * align256(kv_layer_bytes_)) : 0ull);                             // d_kv_stage_[2]

    const size_t branch_a_bytes = blocks_[0].workspace_bytes(
        alloc_seq_len, unique_t_count_, opts.mlp_chunk_tokens,
        /*alloc_adaln_ws=*/false, spark_exact_stride_cap_, preserve_spark_mask,
        opts.ctrl_active);

    const size_t l_txt_sz = static_cast<size_t>(alloc_text_len);
    size_t max_init_stage_bytes = align256(static_cast<size_t>(alloc_seq_len) * 3 * sizeof(double));
    max_init_stage_bytes = std::max(max_init_stage_bytes,
        align256(l_txt_sz * static_cast<size_t>(std::max(dims.text_dim, dims.hidden_size)) * sizeof(__hip_bfloat16)));
    for (const auto& cv : pkg.cond_videos) {
        size_t cv_stage = align256(cv.numel * sizeof(float));
        if (opts_.cube_sparse) {
            const int32_t tc = static_cast<int32_t>(cv.shape[2]);
            const int32_t hc = ((static_cast<int32_t>(cv.shape[3]) + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
            const int32_t wc = ((static_cast<int32_t>(cv.shape[4]) + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
            const int32_t nt = (tc / dims.patch_t) * (hc / dims.patch_h) * (wc / dims.patch_w);
            cv_stage += align256(static_cast<size_t>(nt) * hidden * sizeof(__hip_bfloat16));
        }
        max_init_stage_bytes = std::max(max_init_stage_bytes, cv_stage);
    }
    if (opts_.cube_sparse) {
        const size_t rope_stage = align256(static_cast<size_t>(seq_len_) * 3 * sizeof(double)) +
                                  2ull * align256(static_cast<size_t>(seq_len_) * half_rot * sizeof(float));
        max_init_stage_bytes = std::max(max_init_stage_bytes, rope_stage);
    }
    for (const auto& ca : pkg.cond_audios) {
        max_init_stage_bytes = std::max(max_init_stage_bytes, align256(ca.numel * sizeof(float)));
    }
    // Branch B omits legacy patch_buf_f32 / proj_f32 / rows_out (~446 MiB VRAM saved via fused Wave32 kernels)
    const size_t branch_b_bytes =
        align256(static_cast<size_t>(unique_t_count_) * (dims.time_freq_dim + dims.time_hidden_dim + dims.time_embed_dim) * sizeof(float)) +
        align256(l_txt_sz * (2 * hidden + 4 * inner + 3 * ffn) * sizeof(__hip_bfloat16)) +
        align256(static_cast<size_t>(unique_t_count_) * (dims.time_embed_dim + dims.final_modalities * 2 * hidden) * sizeof(__hip_bfloat16)) +
        max_init_stage_bytes +
        (8ull * 1024ull * 1024ull);

    const size_t act_cap = persistent_bytes + std::max(branch_a_bytes, branch_b_bytes) + (16ull * 1024ull * 1024ull);
    if (!act_arena_.init(act_cap)) {
        if (err) {
            *err = "Failed allocating act_arena (" +
                   std::to_string(act_cap / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Step 2: Zero-alloc TimeEmbedder(unique_t) + 12-thread 50-layer AdaLN
    // precompute directly reusing act_arena_ above d_t_emb_all_.
    // -------------------------------------------------------------------------
    d_t_emb_all_ = static_cast<__hip_bfloat16*>(act_arena_.alloc(t_emb_bytes, 256));
    if (!d_t_emb_all_) {
        if (err) *err = "act_arena OOM carving d_t_emb_all_";
        return false;
    }
    d_t_emb_all_f32_ = nullptr;
    if (t_emb_f32_bytes > 0) {
        d_t_emb_all_f32_ = static_cast<float*>(act_arena_.alloc(t_emb_f32_bytes, 256));
        if (!d_t_emb_all_f32_) {
            if (err) *err = "act_arena OOM carving d_t_emb_all_f32_";
            return false;
        }
    }
    const size_t after_temb_mark = act_arena_.mark();
    {
        const auto t_pre0 = std::chrono::steady_clock::now();
        auto* d_ut = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(unique_t_count_) * sizeof(float), 256));
        H3ModulesWorkspace te_ws{};
        if (!d_ut || !non_block_.allocate_workspace(
                         act_arena_, unique_t_count_, 1, 1, 1, te_ws, err,
                         /*alloc_legacy_proj_scratch=*/false)) {
            return false;
        }
        if (!io_stage_.h2d(d_ut, sched.unique_t.data(),
                           static_cast<size_t>(unique_t_count_) * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D unique_t failed";
            return false;
        }
        if (!non_block_.forward_time_embedder(blas_, d_ut, unique_t_count_, d_t_emb_all_, d_t_emb_all_f32_, te_ws, stream_, err)) {
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize after TimeEmbedder failed";
            return false;
        }
        act_arena_.reset(after_temb_mark);

        if (!adaln_sliced_from_joint) {
            H3AdalnPrecomputer precomp;
            precomp.set_pack_threads(12);
            if (!precomp.precompute(model_mmap_, cfg_, d_t_emb_all_, unique_t_count_,
                                    adaln_arena_, adaln_table_, stream_, err, &act_arena_, d_t_emb_all_f32_)) {
                return false;
            }
        }
        act_arena_.reset(after_temb_mark);
        const auto t_pre1 = std::chrono::steady_clock::now();
        adaln_precomp_ms_ = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count() + joint_adaln_copy_ms;
    }

    // -------------------------------------------------------------------------
    // Step 3: Carve persistent session buffers & Union Branch A / Branch B.
    // -------------------------------------------------------------------------
    d_final_adaln_table_ = static_cast<__hip_bfloat16*>(act_arena_.alloc(final_adaln_bytes, 256));
    d_cos_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
    d_sin_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
    d_h_static_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(std::max<int32_t>(h_static_rows, 1)) * hidden * sizeof(__hip_bfloat16), 256));
    d_h_work_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(alloc_seq_len) * hidden * sizeof(__hip_bfloat16), 256));
    d_mod_segments_ = static_cast<ModSegment*>(act_arena_.alloc(n_mod_segs * sizeof(ModSegment), 256));
    d_spark_topk_ratio_ = static_cast<float*>(act_arena_.alloc(sizeof(float), 256));
    d_outlier_spark_topk_ratio_ = static_cast<float*>(act_arena_.alloc(sizeof(float), 256));
    d_final_mod_rows_ = static_cast<int32_t*>(act_arena_.alloc(2ull * sizeof(int32_t), 256));
    d_step_desc_ = static_cast<H3DeviceStepDescriptor*>(act_arena_.alloc(sizeof(H3DeviceStepDescriptor), 256));
    d_nan_flag_ = static_cast<uint32_t*>(act_arena_.alloc(sizeof(uint32_t), 256));
    if (opts_.cube_sparse) {
        d_perm_idx_ = static_cast<int32_t*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * sizeof(int32_t), 256));
        d_inv_perm_idx_ = static_cast<int32_t*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * sizeof(int32_t), 256));
        if (opts_.cube_sparse_v2) {
            d_temporal_halo_prev_next_ = static_cast<int32_t*>(
                act_arena_.alloc(static_cast<size_t>(cube_v2_blocks) * 2ull * sizeof(int32_t), 256));
            d_brick_priority_ = static_cast<float*>(
                act_arena_.alloc(static_cast<size_t>(cube_v2_blocks) * sizeof(float), 256));
        }
    }
    if (opts_.layer_adaptive_topk && cfg_.num_layers > 0) {
        d_layer_spark_topk_ = static_cast<float*>(
            act_arena_.alloc(static_cast<size_t>(cfg_.num_layers) * sizeof(float), 256));
    }
    d_video_in_  = static_cast<float*>(act_arena_.alloc(std::max<size_t>(video_numel_, 1) * sizeof(float), 256));
    d_video_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(video_numel_, 1) * sizeof(float), 256));
    d_audio_in_  = static_cast<float*>(act_arena_.alloc(std::max<size_t>(audio_numel_, 1) * sizeof(float), 256));
    d_audio_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(audio_numel_, 1) * sizeof(float), 256));

    if (!d_final_adaln_table_ || !d_cos_ || !d_sin_ || !d_h_static_ || !d_h_work_ ||
        !d_mod_segments_ || !d_spark_topk_ratio_ || !d_outlier_spark_topk_ratio_ ||
        !d_final_mod_rows_ || !d_step_desc_ || !d_nan_flag_ ||
        (opts_.cube_sparse && (!d_perm_idx_ || !d_inv_perm_idx_)) ||
        (opts_.cube_sparse && opts_.cube_sparse_v2 && (!d_temporal_halo_prev_next_ || !d_brick_priority_)) ||
        (opts_.layer_adaptive_topk && cfg_.num_layers > 0 && !d_layer_spark_topk_) ||
        !d_video_in_ || !d_video_out_ || !d_audio_in_ || !d_audio_out_) {
        if (err) *err = "act_arena OOM carving persistent session buffers";
        return false;
    }

    if (reuse_rows_ > 0) {
        d_kv_stage_[0] = static_cast<__hip_bfloat16*>(act_arena_.alloc(kv_layer_bytes_, 256));
        d_kv_stage_[1] = static_cast<__hip_bfloat16*>(act_arena_.alloc(kv_layer_bytes_, 256));
        if (!d_kv_stage_[0] || !d_kv_stage_[1]) {
            if (err) *err = "act_arena OOM carving d_kv_stage_ buffers";
            return false;
        }
        const size_t total_host_kv_bytes = static_cast<size_t>(cfg_.num_layers) * kv_layer_bytes_;
        if (hipHostMalloc(reinterpret_cast<void**>(&h_static_kv_), total_host_kv_bytes) != hipSuccess) {
            if (err) *err = "hipHostMalloc failed for h_static_kv_";
            return false;
        }
        if (hipStreamCreateWithFlags(&kv_dma_stream_, hipStreamNonBlocking) != hipSuccess) {
            if (err) *err = "hipStreamCreateWithFlags failed for kv_dma_stream_";
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (hipEventCreateWithFlags(&kv_event_a_[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&kv_event_b_[i], hipEventDisableTiming) != hipSuccess) {
                if (err) *err = "hipEventCreateWithFlags failed for static KV events";
                return false;
            }
        }
        std::printf("[H3Model] P1-E Static KV Reuse enabled: static_end=%d, reuse_rows=%d (%.2f%% of S=%d), "
                    "host_pinned=%.2f MiB, dev_stage=2x%.2f MiB\n",
                    kv_static_end_row, reuse_rows_,
                    100.0 * static_cast<double>(reuse_rows_) / static_cast<double>(seq_len_), seq_len_,
                    static_cast<double>(total_host_kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(kv_layer_bytes_) / (1024.0 * 1024.0));
    }

    // Union Branch A (H3BlockWorkspace) and Branch B (H3ModulesWorkspace without legacy proj_f32)
    const size_t union_mark = act_arena_.mark();
    H3BlockWorkspace shared_bws{};
    if (!blocks_[0].allocate_workspace(
            act_arena_, alloc_seq_len, unique_t_count_, shared_bws, err,
            opts.mlp_chunk_tokens, /*alloc_adaln_ws=*/false,
            spark_exact_stride_cap_, preserve_spark_mask, opts.ctrl_active)) {
        return false;
    }
    const size_t end_branch_a = act_arena_.mark();

    act_arena_.reset(union_mark);
    if (!non_block_.allocate_workspace(
            act_arena_, unique_t_count_, alloc_text_len,
            max_vid_patch_tok, max_aud_patch_tok, mod_ws_, err,
            /*alloc_legacy_proj_scratch=*/false)) {
        return false;
    }
    const size_t stage_mark = act_arena_.mark();

    // Precompute FinalLayer AdaLN modulation table once per session
    if (!non_block_.precompute_final_adaln_table(
            blas_, d_t_emb_all_, unique_t_count_, d_final_adaln_table_,
            mod_ws_.final_tsilu_bf16, stream_, err, d_t_emb_all_f32_)) {
        return false;
    }

    // Bind each layer's precomputed AdaLN modulation pointers
    block_ws_.assign(static_cast<size_t>(cfg_.num_layers), shared_bws);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        adaln_table_.bind_layer_to_workspace(l, block_ws_[static_cast<size_t>(l)]);
    }

    if (hipHostMalloc(reinterpret_cast<void**>(&h_mod_segments_pinned_),
                      kStepCtrlRingSlots * n_mod_segs * sizeof(ModSegment)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_spark_topk_ratio_pinned_),
                      kStepCtrlRingSlots * sizeof(float)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_outlier_spark_topk_ratio_pinned_),
                      kStepCtrlRingSlots * sizeof(float)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_final_mod_rows_pinned_),
                      kStepCtrlRingSlots * 2ull * sizeof(int32_t)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_step_desc_pinned_),
                      kStepCtrlRingSlots * sizeof(H3DeviceStepDescriptor)) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_nan_flag_pinned_),
                      sizeof(uint32_t)) != hipSuccess) {
        if (err) *err = "hipHostMalloc failed for pinned step control mirrors";
        return false;
    }
    ctrl_ring_cursor_ = 0;
    for (size_t i = 0; i < kStepCtrlRingSlots; ++i) {
        ctrl_ring_in_flight_[i] = false;
        if (hipEventCreateWithFlags(&ctrl_ring_events_[i], hipEventDisableTiming) != hipSuccess) {
            if (err) *err = "hipEventCreateWithFlags failed for step control ring";
            return false;
        }
    }
    *h_spark_topk_ratio_pinned_ = 0.20f;
    *h_outlier_spark_topk_ratio_pinned_ = std::max(0.20f, opts_.outlier_b2_topk);
    h_final_mod_rows_pinned_[0] = 0;
    h_final_mod_rows_pinned_[1] = 0;
    *h_nan_flag_pinned_ = 0u;
    for (size_t i = 0; i < kStepCtrlRingSlots; ++i) {
        h_step_desc_pinned_[i] = H3DeviceStepDescriptor{};
    }

    // v0.5.0 >362f attention temperature entropy compensation (tau = opts_.attn_temp_scale).
    // Scaling Q-RMSNorm weight linearly multiplies Q @ K^T / sqrt(D) by tau across all DiT paths;
    // release_session() restores clean base q_norm_w from model_mmap_.
    if (std::abs(applied_q_norm_temp_scale_ - 1.0f) > 1e-6f) {
        if (model_mmap_.keys().empty()) {
            if (err) *err = "Restoring dirty q_norm_w requires open model_mmap_";
            return false;
        }
        for (int l = 0; l < cfg_.num_layers && static_cast<size_t>(l) < blocks_.size(); ++l) {
            const auto keys = block_keys(l);
            const __hip_bfloat16* qw = blocks_[static_cast<size_t>(l)].q_norm_w();
            if (qw == nullptr || !model_mmap_.has(keys.q_norm_weight)) {
                continue;
            }
            const auto& eq = model_mmap_.at(keys.q_norm_weight);
            if (!io_stage_.h2d(const_cast<__hip_bfloat16*>(qw), eq.host_ptr, eq.nbytes(), stream_)) {
                if (err) *err = "Pinned H2D failed restoring base q_norm_w";
                return false;
            }
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed after restoring base q_norm_w";
            return false;
        }
        applied_q_norm_temp_scale_ = 1.0f;
    }
    if (std::abs(opts_.attn_temp_scale - 1.0f) > 1e-6f) {
        if (model_mmap_.keys().empty()) {
            if (err) *err = "attn_temp_scale != 1.0 requires open model_mmap_ to read base q_norm weights";
            return false;
        }
        applied_q_norm_temp_scale_ = opts_.attn_temp_scale;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto keys = block_keys(l);
            const __hip_bfloat16* qw = blocks_[static_cast<size_t>(l)].q_norm_w();
            if (qw == nullptr || !model_mmap_.has(keys.q_norm_weight)) {
                continue;
            }
            const auto& eq = model_mmap_.at(keys.q_norm_weight);
            const size_t n_elems = eq.nbytes() / sizeof(uint16_t);
            std::vector<uint16_t> scaled_q(n_elems);
            scale_bf16_vec_host(static_cast<const uint16_t*>(eq.host_ptr), scaled_q.data(), n_elems, opts_.attn_temp_scale);
            if (!io_stage_.h2d(const_cast<__hip_bfloat16*>(qw), scaled_q.data(), eq.nbytes(), stream_)) {
                if (err) *err = "Pinned H2D failed applying attn_temp_scale to q_norm_w";
                return false;
            }
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed after applying attn_temp_scale";
            return false;
        }
    }

    // Wave 3-B.2 / v0.5.0 / v0.6.0: Build & upload Cond-branch Cube-Sparse (v1 or 2.0) permutation + halo/anchor tables
    if (opts_.cube_sparse) {
        std::vector<H3CubePermSegment> cube_segs;
        build_cube_perm_segments_from_pkg(pkg, dims, cube_segs);
        std::vector<int32_t> h_perm_idx;
        std::vector<int32_t> h_inv_perm_idx;
        if (opts_.cube_sparse_v2) {
            H3CubePermV2Config v2_cfg{};
            v2_cfg.isolate_causal_t0 = true;
            anchor_min_topk_ = v2_cfg.t0_anchor_min_ratio;
            std::vector<int32_t> h_halo_prev_next;
            anchor_qb_start_ = 0;
            anchor_qb_end_ = 0;
            ::r9700::models::h3::build_full_sequence_cube_permutation_v2(
                seq_len_, cube_segs, v2_cfg, h_perm_idx, &h_inv_perm_idx,
                &h_halo_prev_next, &anchor_qb_start_, &anchor_qb_end_);
            const size_t expected_halo = static_cast<size_t>(cube_v2_blocks) * 2ull;
            if (h_halo_prev_next.size() < expected_halo) {
                h_halo_prev_next.resize(expected_halo, -1);
            }
            if (!io_stage_.h2d(d_temporal_halo_prev_next_, h_halo_prev_next.data(),
                               expected_halo * sizeof(int32_t), stream_) ||
                hipMemsetAsync(d_brick_priority_, 0, static_cast<size_t>(cube_v2_blocks) * sizeof(float), stream_) != hipSuccess) {
                if (err) *err = "Failed uploading Cube-Sparse 2.0 temporal halo / brick priority buffers";
                return false;
            }
            brick_priority_alpha_ = 0.0f;
        } else {
            build_full_sequence_cube_permutation_v2(seq_len_, cube_segs, h_perm_idx, &h_inv_perm_idx);
        }
        if (static_cast<int32_t>(h_perm_idx.size()) != seq_len_ ||
            static_cast<int32_t>(h_inv_perm_idx.size()) != seq_len_) {
            if (err) *err = "Failed building Cond-branch 4x4x4 cube permutation table";
            return false;
        }
        if (!io_stage_.h2d(d_perm_idx_, h_perm_idx.data(), static_cast<size_t>(seq_len_) * sizeof(int32_t), stream_) ||
            !io_stage_.h2d(d_inv_perm_idx_, h_inv_perm_idx.data(), static_cast<size_t>(seq_len_) * sizeof(int32_t), stream_)) {
            if (err) *err = "Pinned H2D failed uploading Cond-branch cube permutation tables";
            return false;
        }
    }

    // v0.6.0 Wave 3: Build & upload U-shaped per-layer Spark Top-K profile
    if (opts_.layer_adaptive_topk && cfg_.num_layers > 0 && d_layer_spark_topk_ != nullptr) {
        std::vector<uint8_t> outlier_mask(static_cast<size_t>(cfg_.num_layers), 0u);
        for (int l = 0; l < cfg_.num_layers && static_cast<size_t>(l) < layer_is_outlier_.size(); ++l) {
            outlier_mask[static_cast<size_t>(l)] = layer_is_outlier_[static_cast<size_t>(l)] ? 1u : 0u;
        }
        const bool is_high_res_sess = (seq_len_ > H3DiTBlock::kLongSeqAttnThreshold) || (vid_tokens_ >= 60000);
        const float base_topk = (opts_.spark_topk_max_hint > 0.0f && opts_.spark_topk_max_hint < 1.0f)
                                    ? opts_.spark_topk_max_hint
                                    : 0.15f;
        const bool is_action_or_cn = opts_.layer_adaptive_action || opts_.ctrl_active ||
                                     (ctrl_ != nullptr && ctrl_->enabled());
        const float outlier_topk = is_high_res_sess ? opts_.outlier_b2_topk : opts_.outlier_b1_topk;
        h_layer_spark_topk_ = build_u_shaped_layer_spark_topk(
            cfg_.num_layers, base_topk, is_action_or_cn, outlier_topk, outlier_mask);
        if (static_cast<int32_t>(h_layer_spark_topk_.size()) != cfg_.num_layers ||
            !io_stage_.h2d(d_layer_spark_topk_, h_layer_spark_topk_.data(),
                           static_cast<size_t>(cfg_.num_layers) * sizeof(float), stream_)) {
            if (err) *err = "Failed building/uploading U-shaped layer_spark_topk table";
            return false;
        }
    }

    // v0.6.0 Wave 3: Track A+ --image-fast Device VRAM 50L Prefix-KV cache (0 B Pinned Host)
    device_prefix_kv_valid_ = false;
    device_prefix_kv_rows_ = 0;
    device_prefix_kv_layer_bytes_ = 0;
    d_prefix_kv_all_ = nullptr;
    if (opts_.image_fast_prefix_kv && cfg_.num_layers > 0 && static_end_row_ > 0 && !uncond_.ready &&
        alloc_seq_len <= H3DiTBlock::kLongSeqAttnThreshold) {
        const int32_t p_rows = (static_end_row_ / 128) * 128;
        if (p_rows > 0 && p_rows < seq_len_) {
            const size_t p_layer_elems = static_cast<size_t>(p_rows) * 2ull *
                                         static_cast<size_t>(cfg_.num_heads) * static_cast<size_t>(cfg_.head_dim);
            const size_t p_layer_bytes = align256(p_layer_elems * sizeof(__hip_bfloat16));
            const size_t p_total_bytes = static_cast<size_t>(cfg_.num_layers) * p_layer_bytes;
            if (device_prefix_kv_arena_.init(p_total_bytes + 4096ull)) {
                d_prefix_kv_all_ = static_cast<__hip_bfloat16*>(device_prefix_kv_arena_.alloc(p_total_bytes, 256));
                if (d_prefix_kv_all_ != nullptr) {
                    device_prefix_kv_rows_ = p_rows;
                    device_prefix_kv_layer_bytes_ = p_layer_bytes;
                } else {
                    device_prefix_kv_arena_.release();
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 4: One-time precompute of 3-axis RoPE cos/sin, TokenRefiner(text),
    // and CondVideo / RefAudio fused PatchEmbed into d_h_static_.
    // -------------------------------------------------------------------------
    {
        act_arena_.reset(stage_mark);
        auto* d_pos = static_cast<double*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * 3 * sizeof(double), 256));
        if (!d_pos) {
            if (err) *err = "act_arena OOM staging position_ids";
            return false;
        }
        if (!io_stage_.h2d(d_pos, pkg.position_ids, static_cast<size_t>(seq_len_) * 3 * sizeof(double), stream_)) {
            if (err) *err = "Pinned H2D position_ids failed";
            return false;
        }
        if (opts_.cube_sparse) {
            auto* d_cos_lin = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
            auto* d_sin_lin = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
            if (!d_cos_lin || !d_sin_lin) {
                if (err) *err = "act_arena OOM staging linear RoPE cos/sin for cube permutation";
                return false;
            }
            if (!non_block_.forward_rope_from_f64(d_pos, seq_len_, d_cos_lin, d_sin_lin, stream_)) {
                if (err) *err = "forward_rope_from_f64 failed";
                return false;
            }
            launch_permute_rows_f32(d_cos_lin, d_cos_, d_perm_idx_, seq_len_, seq_len_, half_rot, stream_);
            launch_permute_rows_f32(d_sin_lin, d_sin_, d_perm_idx_, seq_len_, seq_len_, half_rot, stream_);
        } else {
            if (!non_block_.forward_rope_from_f64(d_pos, seq_len_, d_cos_, d_sin_, stream_)) {
                if (err) *err = "forward_rope_from_f64 failed";
                return false;
            }
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize after RoPE failed";
            return false;
        }
    }

    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) {
            continue;
        }
        __hip_bfloat16* dst_seg = d_h_static_ + static_cast<size_t>(s.start) * hidden;
        act_arena_.reset(stage_mark);

        if (kind == H3SegmentKind::Text) {
            const int32_t seg_len = s.stop - s.start;
            if (pkg.text_dim == dims.text_dim) {
                auto* d_txt_in = static_cast<__hip_bfloat16*>(
                    act_arena_.alloc(static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), 256));
                if (!d_txt_in) {
                    if (err) *err = "act_arena OOM staging text_embeds";
                    return false;
                }
                if (!io_stage_.h2d(d_txt_in, pkg.text_embeds,
                                   static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), stream_)) {
                    if (err) *err = "Pinned H2D text_embeds failed";
                    return false;
                }
                if (!non_block_.forward_token_refiner(blas_, d_txt_in, seg_len, dst_seg, mod_ws_, stream_, err)) {
                    return false;
                }
            } else if (pkg.text_dim == dims.hidden_size) {
                if (!io_stage_.h2d(dst_seg, pkg.text_embeds,
                                   static_cast<size_t>(seg_len) * hidden * sizeof(__hip_bfloat16), stream_)) {
                    if (err) *err = "Pinned H2D pre-refined text_embeds failed";
                    return false;
                }
            } else {
                if (err) *err = "Unsupported pkg.text_dim";
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after TokenRefiner failed";
                return false;
            }
        } else if (kind == H3SegmentKind::CondVideo) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= pkg.cond_videos.size()) {
                if (err) *err = "CondVideo sub_index out of range";
                return false;
            }
            const auto& cv = pkg.cond_videos[static_cast<size_t>(s.sub_index)];
            std::mt19937_64 rng(static_cast<uint64_t>(pkg.meta.seed));
            std::normal_distribution<float> ndist(0.0f, 1.0f);
            std::vector<float> aug_cv(cv.numel);
            constexpr float kAug = VISUAL_COND_TIMESTEP;
            constexpr float kNoiseScale = 1.0f - kAug;
            for (size_t i = 0; i < cv.numel; ++i) {
                aug_cv[i] = kAug * cv.data[i] + kNoiseScale * ndist(rng);
            }
            auto* d_cv = static_cast<float*>(act_arena_.alloc(cv.numel * sizeof(float), 256));
            if (!d_cv) {
                if (err) *err = "act_arena OOM staging cond_video";
                return false;
            }
            if (!io_stage_.h2d(d_cv, aug_cv.data(), cv.numel * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D cond_video failed";
                return false;
            }
            const int32_t cv_seg_len = s.stop - s.start;
            if (opts_.cube_sparse && cv_seg_len >= 64) {
                if (!non_block_.forward_video_patch_embed_fused_permuted_bf16(
                        d_cv,
                        static_cast<int32_t>(cv.shape[2]),
                        static_cast<int32_t>(cv.shape[3]),
                        static_cast<int32_t>(cv.shape[4]),
                        dst_seg, d_perm_idx_ + s.start, /*perm_index_bias=*/s.start,
                        stream_, err)) {
                    return false;
                }
            } else {
                if (!non_block_.forward_video_patch_embed_fused_bf16(
                        d_cv,
                        static_cast<int32_t>(cv.shape[2]),
                        static_cast<int32_t>(cv.shape[3]),
                        static_cast<int32_t>(cv.shape[4]),
                        dst_seg, stream_, err)) {
                    return false;
                }
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after CondVideo PatchEmbed failed";
                return false;
            }
        } else if (kind == H3SegmentKind::RefAudio) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= pkg.cond_audios.size()) {
                if (err) *err = "RefAudio segment sub_index out of range";
                return false;
            }
            const auto& ca = pkg.cond_audios[static_cast<size_t>(s.sub_index)];
            auto* d_ca = static_cast<float*>(act_arena_.alloc(ca.numel * sizeof(float), 256));
            if (!d_ca) {
                if (err) *err = "act_arena OOM staging cond_audio";
                return false;
            }
            if (!io_stage_.h2d(d_ca, ca.data, ca.numel * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D cond_audio failed";
                return false;
            }
            if (!non_block_.forward_audio_patch_embed_fused_bf16(
                    d_ca, static_cast<int32_t>(ca.shape[3]), dst_seg, stream_, err)) {
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after RefAudio PatchEmbed failed";
                return false;
            }
        } else {
            if (err) *err = "Unsupported static segment kind in H3Model::init_session";
            return false;
        }
    }

    act_arena_.reset(std::max(end_branch_a, stage_mark));

    // Seed step-0 control buffers; HIP graphs are captured lazily per-mode on first use.
    {
        const auto& m0 = sched.step_maps[0];
        fill_step_mod_segments(m0.idx_v, m0.idx_a, m0.idx_vcond, m0.idx_acond, h_mod_segments_pinned_);
        h_final_mod_rows_pinned_[0] = m0.idx_v;
        h_final_mod_rows_pinned_[1] = (m0.idx_a >= 0) ? m0.idx_a : 0;
        if (hipMemcpyAsync(d_mod_segments_, h_mod_segments_pinned_,
                           n_mod_segs * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_spark_topk_ratio_, h_spark_topk_ratio_pinned_,
                           sizeof(float), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_outlier_spark_topk_ratio_, h_outlier_spark_topk_ratio_pinned_,
                           sizeof(float), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_final_mod_rows_, h_final_mod_rows_pinned_,
                           2ull * sizeof(int32_t), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemsetAsync(d_nan_flag_, 0, sizeof(uint32_t), stream_) != hipSuccess ||
            hipMemsetAsync(d_h_work_, 0, static_cast<size_t>(seq_len_) * hidden * sizeof(__hip_bfloat16), stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "Failed initializing session buffers prior to sampling";
            return false;
        }
    }
    reset_all_graphs();
    update_peak_vram();
    session_ready_ = true;
    sess_fail_guard.committed = true;
    return true;
}

bool H3Model::init(
    const H3ModelLoadOptions& opts,
    const H3CondPackage& pkg,
    const H3TimestepSchedule& sched,
    std::string* err)
{
    if (!load_all_weights(opts, err)) {
        return false;
    }
    return init_session(opts, pkg, sched, err);
}

bool H3Model::run_step_branch_device(
    const H3StepContext& ctx,
    bool is_uncond,
    const float* d_video_x,
    const float* d_audio_x,
    float* d_v_pred_video,
    float* d_v_pred_audio,
    bool embed_audio_dynamic,
    bool compute_audio_vel,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "H3Model::run_step_branch_device called before init_session()";
        return false;
    }
    if (is_uncond && !uncond_.ready) {
        if (err) *err = "H3Model::run_step_branch_device(is_uncond=true) requires init_uncond_branch()";
        return false;
    }

    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const int32_t S = is_uncond ? uncond_.seq_len : seq_len_;
    const auto& static_spans = is_uncond ? uncond_.static_spans : static_spans_;
    const int32_t first_vis_start = is_uncond ? uncond_.first_visual_seg_start : first_visual_seg_start_;
    const bool has_aud = is_uncond ? uncond_.has_audio_seg : has_audio_seg_;
    const H3SegmentDesc aud_seg = is_uncond ? uncond_.audio_seg : audio_seg_desc_;
    const bool has_vid = is_uncond ? uncond_.has_video_seg : has_video_seg_;
    const H3SegmentDesc vid_seg = is_uncond ? uncond_.video_seg : video_seg_desc_;
    const auto& spans = is_uncond ? uncond_.expanded_spans : expanded_spans_;
    const size_t n_mod_segs = spans.size();
    const int32_t n_mod_segs_i32 = static_cast<int32_t>(n_mod_segs);
    ModSegment* h_mod_segs = is_uncond ? uncond_.h_mod_segments_pinned : h_mod_segments_pinned_;
    ModSegment* d_mod_segs = is_uncond ? uncond_.d_mod_segments : d_mod_segments_;
    const float* d_cos = is_uncond ? uncond_.d_cos : d_cos_;
    const float* d_sin = is_uncond ? uncond_.d_sin : d_sin_;
    const __hip_bfloat16* d_h_static = is_uncond ? uncond_.d_h_static : d_h_static_;
    __hip_bfloat16* d_h_work = (is_uncond && uncond_.use_custom_bws) ? uncond_.d_h_work : d_h_work_;
    const int32_t* d_perm_idx = is_uncond ? uncond_.d_perm_idx : d_perm_idx_;
    const bool cube_perm_vid = opts_.cube_sparse && (d_perm_idx != nullptr) && has_vid && vid_tokens_ > 0;
    const bool locked_aud_embedded = is_uncond ? uncond_.locked_audio_embedded : locked_audio_embedded_;
    const bool use_chunked_attn = (is_uncond && uncond_.use_custom_bws)
                                      ? uncond_.custom_bws.chunked_attn
                                      : (!block_ws_.empty() && block_ws_[0].chunked_attn);
    const int32_t spark_sink_kv1 = compute_spark_sink_kv1(has_vid, vid_seg, first_vis_start);
    const int32_t spark_boundary_qb = compute_spark_boundary_qb(has_vid, vid_seg, first_vis_start);

    const bool do_locked_aud_copy = has_aud && locked_aud_embedded;
    const bool do_aud_embed = has_aud && audio_numel_ > 0 && d_audio_x != nullptr &&
                              embed_audio_dynamic && !locked_aud_embedded;
    const bool do_aud_vel = has_aud && audio_numel_ > 0 && d_v_pred_audio != nullptr &&
                            compute_audio_vel && !ctx.lock_audio;

    // Fun-ControlNet Union 2.0 step activation (no mid-sampling host sync; CN graphs are released at session teardown)
    const bool ctrl_active = (ctrl_ != nullptr && ctrl_->enabled() && ctrl_->embed_ready() &&
                              ctrl_->is_step_active(ctx.step));

    const bool allow_kv_reuse = !is_uncond && !uncond_.ready && !use_chunked_attn && !ctrl_active;
    const bool dev_prefix_kv_session = opts_.image_fast_prefix_kv && allow_kv_reuse &&
                                       (device_prefix_kv_rows_ > 0) && (d_prefix_kv_all_ != nullptr);
    const bool populate_dev_prefix_kv_step = dev_prefix_kv_session && !device_prefix_kv_valid_;
    const bool use_dev_prefix_kv_step = dev_prefix_kv_session && device_prefix_kv_valid_;
    const bool kv_reuse_session = allow_kv_reuse && !dev_prefix_kv_session && (reuse_rows_ > 0);
    const bool use_kv_reuse_step = kv_reuse_session && kv_cache_valid_ && ctx.reuse_kv;
    const bool populate_kv_cache_step = kv_reuse_session && !kv_cache_valid_;

    // Async upload of per-step ModSegments, dynamic Spark Top-K scalar, and FinalLayer mod_rows (zero recapture!)
    // Use a per-step pinned ring slot so back-to-back async Euler steps never overwrite an in-flight H2D buffer.
    const size_t ctrl_slot = ctrl_ring_cursor_ % kStepCtrlRingSlots;
    ctrl_ring_cursor_++;
    if (ctrl_ring_in_flight_[ctrl_slot] && ctrl_ring_events_[ctrl_slot] != nullptr) {
        (void)hipEventSynchronize(ctrl_ring_events_[ctrl_slot]);
        ctrl_ring_in_flight_[ctrl_slot] = false;
    }
    ModSegment* h_mod_segs_slot = h_mod_segs + ctrl_slot * n_mod_segs;
    float* h_topk_slot = h_spark_topk_ratio_pinned_ + ctrl_slot;
    float* h_outlier_topk_slot = h_outlier_spark_topk_ratio_pinned_ + ctrl_slot;
    int32_t* h_final_rows_slot = h_final_mod_rows_pinned_ + ctrl_slot * 2ull;
    for (size_t i = 0; i < n_mod_segs; ++i) {
        const auto& sp = spans[i];
        int32_t t_idx = ctx.tmap.idx_v;
        switch (sp.kind) {
            case H3SegmentKind::Text:      t_idx = ctx.tmap.idx_v; break;
            case H3SegmentKind::Video:     t_idx = ctx.tmap.idx_v; break;
            case H3SegmentKind::Audio:     t_idx = ctx.tmap.idx_a; break;
            case H3SegmentKind::CondVideo: t_idx = (ctx.tmap.idx_vcond >= 0) ? ctx.tmap.idx_vcond : ctx.tmap.idx_v; break;
            case H3SegmentKind::RefAudio:  t_idx = (ctx.tmap.idx_acond >= 0) ? ctx.tmap.idx_acond : ctx.tmap.idx_a; break;
        }
        h_mod_segs_slot[i] = ModSegment{sp.start, sp.stop, t_idx * 3 + sp.tag};
    }
    const float effective_topk = (ctx.spark_topk > 0.0f && ctx.spark_topk <= 1.0f) ? ctx.spark_topk : 0.20f;
    const bool is_high_res_step = (S > H3DiTBlock::kLongSeqAttnThreshold) || (vid_tokens_ >= 60000);
    const float target_outlier_topk = (!is_high_res_step && opts_.cube_sparse_v2) ? opts_.outlier_b1_topk : opts_.outlier_b2_topk;
    *h_topk_slot = effective_topk;
    *h_outlier_topk_slot = std::max(effective_topk, target_outlier_topk);
    h_final_rows_slot[0] = ctx.tmap.idx_v;
    h_final_rows_slot[1] = (ctx.tmap.idx_a >= 0) ? ctx.tmap.idx_a : 0;

    if (h_step_desc_pinned_ != nullptr && d_step_desc_ != nullptr) {
        H3DeviceStepDescriptor& desc = h_step_desc_pinned_[ctrl_slot];
        desc.step_idx = ctx.step;
        desc.vid_mod_row = ctx.tmap.idx_v;
        desc.aud_mod_row = (ctx.tmap.idx_a >= 0) ? ctx.tmap.idx_a : 0;
        desc.spark_topk = effective_topk;
        desc.outlier_spark_topk = std::max(effective_topk, target_outlier_topk);
        desc.vid_t_len = vid_t_;
        desc.window_id = 0;
        desc.flags = (ctx.use_spark ? 1u : 0u) |
                     (is_uncond ? 2u : 0u) |
                     (ctrl_active ? 4u : 0u) |
                     (ctx.lock_audio ? 8u : 0u);
    }
    if (hipMemcpyAsync(d_mod_segs, h_mod_segs_slot,
                       n_mod_segs * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) != hipSuccess ||
        hipMemcpyAsync(d_spark_topk_ratio_, h_topk_slot,
                       sizeof(float), hipMemcpyHostToDevice, stream_) != hipSuccess ||
        hipMemcpyAsync(d_outlier_spark_topk_ratio_, h_outlier_topk_slot,
                       sizeof(float), hipMemcpyHostToDevice, stream_) != hipSuccess ||
        hipMemcpyAsync(d_final_mod_rows_, h_final_rows_slot,
                       2ull * sizeof(int32_t), hipMemcpyHostToDevice, stream_) != hipSuccess ||
        (h_step_desc_pinned_ != nullptr && d_step_desc_ != nullptr &&
         hipMemcpyAsync(d_step_desc_, &h_step_desc_pinned_[ctrl_slot],
                        sizeof(H3DeviceStepDescriptor), hipMemcpyHostToDevice, stream_) != hipSuccess)) {
        if (err) *err = "hipMemcpyAsync step control scalars failed";
        return false;
    }
    if (ctrl_ring_events_[ctrl_slot] != nullptr) {
        (void)hipEventRecord(ctrl_ring_events_[ctrl_slot], stream_);
        ctrl_ring_in_flight_[ctrl_slot] = true;
    }

    if (ctrl_active) {
        if (!ctrl_->prepare_step_segments(is_uncond, h_mod_segs_slot, n_mod_segs_i32, stream_, err)) {
            return false;
        }
    }

    auto get_layer_ws = [&](int l) -> H3BlockWorkspace {
        if (is_uncond && uncond_.use_custom_bws) {
            H3BlockWorkspace lws = uncond_.custom_bws;
            adaln_table_.bind_layer_to_workspace(l, lws);
            return lws;
        }
        return block_ws_[static_cast<size_t>(l)];
    };
    auto resolve_layer_active_rows = [&](int l, int32_t& q_start, int32_t& q_end) {
        q_start = 0;
        q_end = -1;
        if (l != cfg_.num_layers - 1 || ctrl_active || !has_vid) {
            return;
        }
        int32_t s0 = vid_seg.start;
        int32_t s1 = vid_seg.stop;
        if (do_aud_vel && has_aud && aud_seg.stop > aud_seg.start) {
            s0 = std::min(s0, aud_seg.start);
            s1 = std::max(s1, aud_seg.stop);
        }
        if (s0 >= 0 && s0 < s1 && s1 <= S) {
            q_start = s0;
            q_end = s1;
        }
    };

    // -------------------------------------------------------------------------
    // Path 1: Full-step HIP Graph (S <= 96k, no KV reuse, ControlNet graph-safe)
    // Captures: static D2D + PatchEmbed + [ControlNet] + 50L DiT + FinalLayer.
    // -------------------------------------------------------------------------
    const uint64_t cur_epoch_digest = session_arena_epoch_digest();
    graph_lru_pool_.invalidate_mismatching_epoch(cur_epoch_digest);
    if (ctrl_active && ctrl_->arena_generation() != captured_cn_arena_gen_) {
        for (auto& g : seg_cn_graphs_dense_) g.reset();
        seg_cn_graphs_dense_.clear();
        for (auto& g : seg_cn_graphs_spark_) g.reset();
        seg_cn_graphs_spark_.clear();
        captured_cn_arena_gen_ = ctrl_->arena_generation();
    }
    const bool graph_capture_allowed = graph_lru_pool_.allow_capture();
    const bool can_use_full_graph = graph_capture_allowed && !use_chunked_attn && !kv_reuse_session &&
                                    !dev_prefix_kv_session &&
                                    (!ctrl_active || ctrl_->supports_graph_capture());
    if (can_use_full_graph) {
        uint64_t shape_h = 0xcbf29ce484222325ULL;
        shape_h = graph_key_mix(shape_h, static_cast<uint64_t>(S));
        shape_h = graph_key_mix(shape_h, (static_cast<uint64_t>(vid_t_) << 32) | static_cast<uint32_t>(vid_h_));
        shape_h = graph_key_mix(shape_h, (static_cast<uint64_t>(vid_w_) << 32) | static_cast<uint32_t>(aud_t_));
        shape_h = graph_key_mix(shape_h, (static_cast<uint64_t>(n_mod_segs) << 32) | static_cast<uint32_t>(spark_layer_mask_reuse_));
        const uint32_t vflags =
            (is_uncond ? (1u << 0) : 0u) |
            (ctrl_active ? (1u << 1) : 0u) |
            (ctx.use_spark ? (1u << 2) : 0u) |
            (do_aud_vel ? (1u << 3) : 0u) |
            (do_aud_embed ? (1u << 4) : 0u) |
            (do_locked_aud_copy ? (1u << 5) : 0u) |
            (cube_perm_vid ? (1u << 6) : 0u) |
            ((opts_.enable_step_megagraph && !is_uncond) ? (1u << 7) : 0u) |
            ((ctrl_active && ctrl_->resident_blocks_mode()) ? (1u << 8) : 0u);
        const GraphPoolKey pool_key{shape_h, cur_epoch_digest, vflags, 0u};
        if (d_video_x != d_video_in_ && video_numel_ > 0) {
            if (hipMemcpyAsync(d_video_in_, d_video_x, video_numel_ * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                if (err) *err = "D2D video_x -> d_video_in_ failed";
                return false;
            }
        }
        if (do_aud_embed && d_audio_x != d_audio_in_ && audio_numel_ > 0) {
            if (hipMemcpyAsync(d_audio_in_, d_audio_x, audio_numel_ * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                if (err) *err = "D2D audio_x -> d_audio_in_ failed";
                return false;
            }
        }
        auto copy_outputs_fast = [&]() -> bool {
            if (d_v_pred_video != d_video_out_ && video_numel_ > 0) {
                if (hipMemcpyAsync(d_v_pred_video, d_video_out_, video_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D d_video_out_ -> d_v_pred_video failed";
                    return false;
                }
            }
            if (do_aud_vel && d_v_pred_audio != d_audio_out_ && audio_numel_ > 0) {
                if (hipMemcpyAsync(d_v_pred_audio, d_audio_out_, audio_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D d_audio_out_ -> d_v_pred_audio failed";
                    return false;
                }
            }
            return true;
        };
        if (GraphRunner* lru_hit = graph_lru_pool_.find(pool_key); lru_hit != nullptr && lru_hit->valid()) {
            if (lru_hit->launch(stream_)) {
                return copy_outputs_fast();
            }
            graph_lru_pool_.erase(pool_key);
        }

        bool& cap_full = is_uncond ? uncond_.captured_full_step : captured_graph_full_step_;
        bool& cap_aud  = is_uncond ? uncond_.captured_include_audio : captured_graph_include_audio_;
        int32_t& cap_mr = is_uncond ? uncond_.captured_spark_mask_reuse : captured_spark_mask_reuse_;
        float& cap_topk = is_uncond ? uncond_.captured_spark_topk : captured_spark_topk_;

        if (!cap_full || cap_aud != do_aud_vel || cap_mr != spark_layer_mask_reuse_) {
            if (is_uncond) {
                uncond_.graph_dense.reset();
                uncond_.graph_spark.reset();
                uncond_.graph_ctrl_dense.reset();
                uncond_.graph_ctrl_spark.reset();
            } else {
                graph_dense_.reset();
                graph_spark_.reset();
                graph_ctrl_dense_.reset();
                graph_ctrl_spark_.reset();
                mega_graph_dense_.reset();
                mega_graph_spark_.reset();
                mega_graph_ctrl_dense_.reset();
                mega_graph_ctrl_spark_.reset();
                for (auto& g : child_block_graphs_dense_) {
                    g.reset();
                }
                child_block_graphs_dense_.clear();
                for (auto& g : child_block_graphs_spark_) {
                    g.reset();
                }
                child_block_graphs_spark_.clear();
            }
            cap_full = true;
            cap_aud = do_aud_vel;
            cap_mr = spark_layer_mask_reuse_;
            cap_topk = -1.0f;
        }

        auto emit_pre_step_ops = [&](std::string* op_err) -> bool {
            for (const auto& sp : static_spans) {
                if (sp.stop > sp.start) {
                    if (hipMemcpyAsync(d_h_work + static_cast<size_t>(sp.start) * hidden,
                                       d_h_static + static_cast<size_t>(sp.start) * hidden,
                                       static_cast<size_t>(sp.stop - sp.start) * hidden * sizeof(__hip_bfloat16),
                                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                        if (op_err) *op_err = "Static span D2D failed during full-step graph capture";
                        return false;
                    }
                }
            }
            if (do_locked_aud_copy) {
                if (hipMemcpyAsync(d_h_work + static_cast<size_t>(aud_seg.start) * hidden,
                                   d_h_static + static_cast<size_t>(aud_seg.start) * hidden,
                                   static_cast<size_t>(aud_seg.stop - aud_seg.start) * hidden * sizeof(__hip_bfloat16),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (op_err) *op_err = "Locked audio D2D failed during full-step graph capture";
                    return false;
                }
            } else if (do_aud_embed) {
                if (!non_block_.forward_audio_patch_embed_fused_bf16(
                        d_audio_in_, aud_t_,
                        d_h_work + static_cast<size_t>(aud_seg.start) * hidden,
                        stream_, op_err)) {
                    return false;
                }
            }
            if (cube_perm_vid) {
                if (!non_block_.forward_video_patch_embed_fused_permuted_bf16(
                        d_video_in_, vid_t_, vid_h_, vid_w_,
                        d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
                        d_perm_idx + vid_seg.start, /*perm_index_bias=*/vid_seg.start,
                        stream_, op_err)) {
                    return false;
                }
            } else {
                if (!non_block_.forward_video_patch_embed_fused_bf16(
                        d_video_in_, vid_t_, vid_h_, vid_w_,
                        d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
                        stream_, op_err)) {
                    return false;
                }
            }
            return true;
        };

        auto emit_post_step_ops = [&](std::string* op_err) -> bool {
            const ModSegment final_aud_seg{aud_seg.start, aud_seg.stop, 0};
            if (cube_perm_vid) {
                __hip_bfloat16* d_vid_lin_tmp = get_layer_ws(0).proj_out_bf16;
                launch_unpermute_tokens_bf16(
                    d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
                    d_vid_lin_tmp,
                    d_perm_idx + vid_seg.start,
                    vid_tokens_, vid_tokens_, hidden,
                    stream_, /*index_bias=*/vid_seg.start);
                const ModSegment final_vid_seg_lin{0, vid_tokens_, 0};
                if (!non_block_.forward_final_layer_fused_unpatchify(
                        d_vid_lin_tmp, d_final_adaln_table_,
                        final_vid_seg_lin, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, d_video_out_,
                        nullptr, 0, nullptr,
                        stream_, op_err,
                        &d_final_mod_rows_[0], nullptr)) {
                    return false;
                }
                if (do_aud_vel) {
                    const ModSegment empty_vid_seg{0, 0, 0};
                    if (!non_block_.forward_final_layer_fused_unpatchify(
                            d_h_work, d_final_adaln_table_,
                            empty_vid_seg, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, nullptr,
                            &final_aud_seg, aud_t_, d_audio_out_,
                            stream_, op_err,
                            nullptr, &d_final_mod_rows_[1])) {
                        return false;
                    }
                }
            } else {
                const ModSegment final_vid_seg{vid_seg.start, vid_seg.stop, 0};
                if (!non_block_.forward_final_layer_fused_unpatchify(
                        d_h_work, d_final_adaln_table_,
                        final_vid_seg, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, d_video_out_,
                        do_aud_vel ? &final_aud_seg : nullptr, aud_t_,
                        do_aud_vel ? d_audio_out_ : nullptr,
                        stream_, op_err,
                        &d_final_mod_rows_[0],
                        do_aud_vel ? &d_final_mod_rows_[1] : nullptr)) {
                    return false;
                }
            }
            return true;
        };

        auto copy_outputs_if_needed = [&]() -> bool {
            if (d_v_pred_video != d_video_out_ && video_numel_ > 0) {
                if (hipMemcpyAsync(d_v_pred_video, d_video_out_, video_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D d_video_out_ -> d_v_pred_video failed";
                    return false;
                }
            }
            if (do_aud_vel && d_v_pred_audio != d_audio_out_ && audio_numel_ > 0) {
                if (hipMemcpyAsync(d_v_pred_audio, d_audio_out_, audio_numel_ * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    if (err) *err = "D2D d_audio_out_ -> d_v_pred_audio failed";
                    return false;
                }
            }
            return true;
        };

        // v0.5.0 100% lossless StepMegaGraph (ChildGraph hierarchy: pre -> [50x layer | ctrl_backbone] -> post).
        // If any ChildGraph capture/assembly/instantiation step fails, cleanly resets and falls back to flat graph_*_.
        if (opts_.enable_step_megagraph && !is_uncond) {
            GraphRunner& mega_runner = ctrl_active
                ? (ctx.use_spark ? mega_graph_ctrl_spark_ : mega_graph_ctrl_dense_)
                : (ctx.use_spark ? mega_graph_spark_ : mega_graph_dense_);
            bool mega_ok = mega_runner.valid();
            if (!mega_ok) {
                mega_runner.reset();
                std::string mega_err;
                auto abort_child = [&](GraphRunner& cg) {
                    (void)cg.end_capture_graph_only(stream_);
                    cg.reset();
                };

                bool build_ok = mega_runner.create_empty_graph();
                hipGraphNode_t prev_node = nullptr;

                // 1) Pre-step child graph (static D2D + PatchEmbed + optional resident CN before_block0)
                if (build_ok) {
                    GraphRunner pre_child;
                    if (!pre_child.begin_capture(stream_)) {
                        build_ok = false;
                    } else {
                        if (!emit_pre_step_ops(&mega_err)) {
                            abort_child(pre_child);
                            build_ok = false;
                        } else if (ctrl_active && ctrl_->resident_blocks_mode()) {
                            const H3BlockWorkspace bws0 = get_layer_ws(0);
                            if (!ctrl_->before_block0(is_uncond, d_h_work, bws0, blas_, stream_, &mega_err,
                                                      opts_.cube_sparse ? d_perm_idx : nullptr)) {
                                abort_child(pre_child);
                                build_ok = false;
                            }
                        }
                        if (build_ok && !pre_child.end_capture_graph_only(stream_)) {
                            pre_child.reset();
                            build_ok = false;
                        }
                        if (build_ok) {
                            hipGraphNode_t node = nullptr;
                            build_ok = mega_runner.add_child_graph(pre_child, &node, nullptr, 0);
                            prev_node = node;
                        }
                    }
                }

                // 2) Backbone child graph(s)
                if (build_ok) {
                    if (ctrl_active && !ctrl_->resident_blocks_mode()) {
                        // Streaming DMA ControlNet forks ctrl_dma_stream_ across layers and joins after L49;
                        // keep entire backbone + CN DMA fork/join inside one child graph.
                        GraphRunner backbone_ctrl_child;
                        if (!backbone_ctrl_child.begin_capture(stream_)) {
                            build_ok = false;
                        } else {
                            const H3BlockWorkspace bws0 = get_layer_ws(0);
                            if (!ctrl_->before_block0(is_uncond, d_h_work, bws0, blas_, stream_, &mega_err,
                                                      opts_.cube_sparse ? d_perm_idx : nullptr)) {
                                abort_child(backbone_ctrl_child);
                                build_ok = false;
                            }
                            for (int l = 0; build_ok && l < cfg_.num_layers; ++l) {
                                const H3BlockWorkspace lws = get_layer_ws(l);
                                bool layer_use_spark = ctx.use_spark;
                                float layer_topk = effective_topk;
                                kernels::SparkExecOpts sopts{};
                                configure_layer_spark(
                                    l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                                    spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
                                int32_t layer_q_start = 0;
                                int32_t layer_q_end = -1;
                                resolve_layer_active_rows(l, layer_q_start, layer_q_end);
                                if (!blocks_[static_cast<size_t>(l)].forward_body(
                                        d_h_work, d_mod_segs, n_mod_segs_i32, d_cos, d_sin, S, lws,
                                        layer_use_spark, layer_topk, stream_, layer_q_start,
                                        /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
                                    abort_child(backbone_ctrl_child);
                                    build_ok = false;
                                    break;
                                }
                                const int32_t ci = ctrl_->control_index_for_base_layer(l);
                                if (ci >= 0) {
                                    const bool share_spark_mask = ctx.use_spark && layer_use_spark &&
                                                                  (!lws.chunked_attn || opts_.cn_share_spark_mask) && lws.preserve_spark_mask;
                                    if (!ctrl_->after_block(
                                            ci, is_uncond, d_h_work, d_cos, d_sin, lws, blas_,
                                            ctx.use_spark, effective_topk, /*spark_sink_kv0=*/0, spark_sink_kv1,
                                            stream_, &mega_err, d_spark_topk_ratio_, share_spark_mask)) {
                                        abort_child(backbone_ctrl_child);
                                        build_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (build_ok && !ctrl_->join_dma_on_compute_stream(stream_, &mega_err)) {
                                abort_child(backbone_ctrl_child);
                                build_ok = false;
                            }
                            if (build_ok && !backbone_ctrl_child.end_capture_graph_only(stream_)) {
                                backbone_ctrl_child.reset();
                                build_ok = false;
                            }
                            if (build_ok) {
                                hipGraphNode_t node = nullptr;
                                build_ok = mega_runner.add_child_graph(
                                    backbone_ctrl_child, &node, &prev_node, prev_node ? 1u : 0u);
                                prev_node = node;
                            }
                        }
                    } else {
                        // Non-CN or VRAM-resident CN (0 DMA fork): assemble 50 per-layer ChildGraphs.
                        auto& cached_children = ctx.use_spark ? child_block_graphs_spark_ : child_block_graphs_dense_;
                        if (!ctrl_active && static_cast<int>(cached_children.size()) != cfg_.num_layers) {
                            for (auto& g : cached_children) {
                                g.reset();
                            }
                            cached_children.resize(static_cast<size_t>(cfg_.num_layers));
                        }
                        for (int l = 0; build_ok && l < cfg_.num_layers; ++l) {
                            const H3BlockWorkspace lws = get_layer_ws(l);
                            bool layer_use_spark = ctx.use_spark;
                            float layer_topk = effective_topk;
                            kernels::SparkExecOpts sopts{};
                            configure_layer_spark(
                                l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                                spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);

                            GraphRunner local_child;
                            GraphRunner& layer_child = ctrl_active ? local_child : cached_children[static_cast<size_t>(l)];
                            if (!layer_child.has_graph()) {
                                if (!layer_child.begin_capture(stream_)) {
                                    build_ok = false;
                                    break;
                                }
                                int32_t layer_q_start = 0;
                                int32_t layer_q_end = -1;
                                resolve_layer_active_rows(l, layer_q_start, layer_q_end);
                                if (!blocks_[static_cast<size_t>(l)].forward_body(
                                        d_h_work, d_mod_segs, n_mod_segs_i32, d_cos, d_sin, S, lws,
                                        layer_use_spark, layer_topk, stream_, layer_q_start,
                                        /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
                                    abort_child(layer_child);
                                    build_ok = false;
                                    break;
                                }
                                if (ctrl_active) {
                                    const int32_t ci = ctrl_->control_index_for_base_layer(l);
                                    if (ci >= 0) {
                                        const bool share_spark_mask = ctx.use_spark && layer_use_spark &&
                                                                      (!lws.chunked_attn || opts_.cn_share_spark_mask) && lws.preserve_spark_mask;
                                        if (!ctrl_->after_block(
                                                ci, is_uncond, d_h_work, d_cos, d_sin, lws, blas_,
                                                ctx.use_spark, effective_topk, /*spark_sink_kv0=*/0, spark_sink_kv1,
                                                stream_, &mega_err, d_spark_topk_ratio_, share_spark_mask)) {
                                            abort_child(layer_child);
                                            build_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (!layer_child.end_capture_graph_only(stream_)) {
                                    layer_child.reset();
                                    build_ok = false;
                                    break;
                                }
                            }
                            hipGraphNode_t node = nullptr;
                            build_ok = mega_runner.add_child_graph(
                                layer_child, &node, &prev_node, prev_node ? 1u : 0u);
                            prev_node = node;
                        }
                    }
                }

                // 3) Post-step child graph (FinalLayer + unpatchify)
                if (build_ok) {
                    GraphRunner post_child;
                    if (!post_child.begin_capture(stream_)) {
                        build_ok = false;
                    } else {
                        if (!emit_post_step_ops(&mega_err)) {
                            abort_child(post_child);
                            build_ok = false;
                        } else if (!post_child.end_capture_graph_only(stream_)) {
                            post_child.reset();
                            build_ok = false;
                        }
                        if (build_ok) {
                            hipGraphNode_t node = nullptr;
                            build_ok = mega_runner.add_child_graph(
                                post_child, &node, &prev_node, prev_node ? 1u : 0u);
                            prev_node = node;
                        }
                    }
                }

                if (build_ok && mega_runner.instantiate_from_graph()) {
                    mega_ok = true;
                    if (ctrl_active && ctx.use_spark) {
                        cap_topk = effective_topk;
                    }
                } else {
                    mega_runner.reset();
                    mega_ok = false;
                }
            }

            if (mega_ok) {
                if (graph_lru_pool_.capacity() > 0) {
                    if (GraphRunner* slot = graph_lru_pool_.emplace(pool_key, std::move(mega_runner));
                        slot != nullptr && slot->valid() && slot->launch(stream_)) {
                        return copy_outputs_if_needed();
                    }
                } else if (mega_runner.launch(stream_)) {
                    return copy_outputs_if_needed();
                }
            }
            // Cleanly fall back to legacy flat graph_*_ on ChildGraph failure
            mega_runner.reset();
        }

        GraphRunner& runner = is_uncond
            ? (ctrl_active ? (ctx.use_spark ? uncond_.graph_ctrl_spark : uncond_.graph_ctrl_dense)
                           : (ctx.use_spark ? uncond_.graph_spark : uncond_.graph_dense))
            : (ctrl_active ? (ctx.use_spark ? graph_ctrl_spark_ : graph_ctrl_dense_)
                           : (ctx.use_spark ? graph_spark_ : graph_dense_));

        // Both base and ControlNet Spark graphs read d_spark_topk_ratio_ on GPU (0 recapture on dynamic schedules).
        if (!runner.valid()) {
            runner.reset();
            if (!runner.begin_capture(stream_)) {
                if (err) *err = "GraphRunner::begin_capture failed for full-step graph";
                return false;
            }
            auto abort_capture = [&]() {
                (void)runner.end_capture_and_instantiate(stream_);
                runner.reset();
            };

            if (!emit_pre_step_ops(err)) {
                abort_capture();
                return false;
            }
            if (ctrl_active) {
                const H3BlockWorkspace bws0 = get_layer_ws(0);
                if (!ctrl_->before_block0(is_uncond, d_h_work, bws0, blas_, stream_, err,
                                          opts_.cube_sparse ? d_perm_idx : nullptr)) {
                    abort_capture();
                    return false;
                }
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const H3BlockWorkspace lws = get_layer_ws(l);
                bool layer_use_spark = ctx.use_spark;
                float layer_topk = effective_topk;
                kernels::SparkExecOpts sopts{};
                configure_layer_spark(
                    l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                    spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
                int32_t layer_q_start = 0;
                int32_t layer_q_end = -1;
                resolve_layer_active_rows(l, layer_q_start, layer_q_end);
                if (!blocks_[static_cast<size_t>(l)].forward_body(
                        d_h_work, d_mod_segs, n_mod_segs_i32, d_cos, d_sin, S, lws,
                        layer_use_spark, layer_topk, stream_, layer_q_start,
                        /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
                    abort_capture();
                    if (err) *err = "forward_body failed capturing full-step graph at layer " + std::to_string(l);
                    return false;
                }
                if (ctrl_active) {
                    const int32_t ci = ctrl_->control_index_for_base_layer(l);
                    if (ci >= 0) {
                        const bool share_spark_mask = ctx.use_spark && layer_use_spark &&
                                                      !lws.chunked_attn && lws.preserve_spark_mask;
                        if (!ctrl_->after_block(
                                ci, is_uncond, d_h_work, d_cos, d_sin, lws, blas_,
                                ctx.use_spark, effective_topk, /*spark_sink_kv0=*/0, spark_sink_kv1,
                                stream_, err, d_spark_topk_ratio_, share_spark_mask)) {
                            abort_capture();
                            return false;
                        }
                    }
                }
            }
            if (ctrl_active) {
                if (!ctrl_->join_dma_on_compute_stream(stream_, err)) {
                    abort_capture();
                    return false;
                }
            }
            if (!emit_post_step_ops(err)) {
                abort_capture();
                return false;
            }
            if (!runner.end_capture_and_instantiate(stream_)) {
                if (err) *err = "GraphRunner::end_capture_and_instantiate failed for full-step graph";
                return false;
            }
            if (ctrl_active && ctx.use_spark) {
                cap_topk = effective_topk;
            }
        }

        if (graph_lru_pool_.capacity() > 0) {
            if (GraphRunner* slot = graph_lru_pool_.emplace(pool_key, std::move(runner));
                slot != nullptr && slot->valid()) {
                if (!slot->launch(stream_)) {
                    if (err) *err = "Full-step HIP Graph (LRU) launch failed";
                    return false;
                }
                return copy_outputs_if_needed();
            }
        }
        if (!runner.launch(stream_)) {
            if (err) *err = "Full-step HIP Graph launch failed";
            return false;
        }
        return copy_outputs_if_needed();
    }

    // -------------------------------------------------------------------------
    // Path 2: Chunked 50-layer per-block HIP Graphs (S > 96k), KV-reuse, or
    // non-graph ControlNet fallback.
    // -------------------------------------------------------------------------
    if (use_kv_reuse_step) {
        const int init_prefetch = std::min(2, cfg_.num_layers);
        for (int p = 0; p < init_prefetch; ++p) {
            if (hipMemcpyAsync(d_kv_stage_[p],
                               h_static_kv_ + static_cast<size_t>(p) * kv_layer_elems_,
                               kv_layer_bytes_,
                               hipMemcpyHostToDevice,
                               kv_dma_stream_) != hipSuccess ||
                hipEventRecord(kv_event_a_[p], kv_dma_stream_) != hipSuccess) {
                if (err) *err = "Initial async static KV H2D prefetch failed";
                return false;
            }
        }
    }

    const int32_t prefix_skip_rows = use_dev_prefix_kv_step
                                         ? device_prefix_kv_rows_
                                         : (use_kv_reuse_step ? reuse_rows_ : 0);
    for (const auto& sp : static_spans) {
        const int32_t copy_start = (prefix_skip_rows > 0) ? std::max(sp.start, std::min(prefix_skip_rows, sp.stop)) : sp.start;
        if (sp.stop > copy_start) {
            if (hipMemcpyAsync(d_h_work + static_cast<size_t>(copy_start) * hidden,
                               d_h_static + static_cast<size_t>(copy_start) * hidden,
                               static_cast<size_t>(sp.stop - copy_start) * hidden * sizeof(__hip_bfloat16),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                if (err) *err = "hipMemcpyAsync static span D2D failed";
                return false;
            }
        }
    }
    if (do_locked_aud_copy) {
        const int32_t aud_copy_start = (prefix_skip_rows > 0) ? std::max(aud_seg.start, std::min(prefix_skip_rows, aud_seg.stop)) : aud_seg.start;
        if (aud_seg.stop > aud_copy_start) {
            if (hipMemcpyAsync(d_h_work + static_cast<size_t>(aud_copy_start) * hidden,
                               d_h_static + static_cast<size_t>(aud_copy_start) * hidden,
                               static_cast<size_t>(aud_seg.stop - aud_copy_start) * hidden * sizeof(__hip_bfloat16),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                if (err) *err = "hipMemcpyAsync locked audio D2D failed";
                return false;
            }
        }
    } else if (do_aud_embed) {
        if (!non_block_.forward_audio_patch_embed_fused_bf16(
                d_audio_x, aud_t_,
                d_h_work + static_cast<size_t>(aud_seg.start) * hidden,
                stream_, err)) {
            return false;
        }
    }
    if (cube_perm_vid) {
        if (!non_block_.forward_video_patch_embed_fused_permuted_bf16(
                d_video_x, vid_t_, vid_h_, vid_w_,
                d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
                d_perm_idx + vid_seg.start, /*perm_index_bias=*/vid_seg.start,
                stream_, err)) {
            return false;
        }
    } else {
        if (!non_block_.forward_video_patch_embed_fused_bf16(
                d_video_x, vid_t_, vid_h_, vid_w_,
                d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
                stream_, err)) {
            return false;
        }
    }

    if (populate_dev_prefix_kv_step) {
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    d_cos, d_sin, S, ws, stream_, /*q_row_start=*/0)) {
                if (err) *err = "forward_qkv_rope failed populating device Prefix-KV at layer " + std::to_string(l);
                return false;
            }
            auto* d_layer_kv = reinterpret_cast<__hip_bfloat16*>(
                reinterpret_cast<uint8_t*>(d_prefix_kv_all_) +
                static_cast<size_t>(l) * device_prefix_kv_layer_bytes_);
            launch_pack_kv_prefix_bf16(ws.qkv_bf16, d_layer_kv, device_prefix_kv_rows_, inner, stream_);
            bool layer_use_spark = ctx.use_spark;
            float layer_topk = effective_topk;
            kernels::SparkExecOpts sopts{};
            configure_layer_spark(
                l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                spark_boundary_qb, /*ctrl_active=*/false, layer_use_spark, layer_topk, sopts);
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    S, ws, layer_use_spark, layer_topk, stream_, /*q_row_start=*/0,
                    /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts)) {
                if (err) *err = "forward_attn_mlp failed populating device Prefix-KV at layer " + std::to_string(l);
                return false;
            }
        }
        device_prefix_kv_valid_ = true;
    } else if (use_dev_prefix_kv_step) {
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    d_cos, d_sin, S, ws, stream_, device_prefix_kv_rows_)) {
                if (err) *err = "forward_qkv_rope failed reusing device Prefix-KV at layer " + std::to_string(l);
                return false;
            }
            const auto* d_layer_kv = reinterpret_cast<const __hip_bfloat16*>(
                reinterpret_cast<const uint8_t*>(d_prefix_kv_all_) +
                static_cast<size_t>(l) * device_prefix_kv_layer_bytes_);
            launch_unpack_kv_prefix_bf16(d_layer_kv, ws.qkv_bf16, device_prefix_kv_rows_, inner, stream_);
            bool layer_use_spark = ctx.use_spark;
            float layer_topk = effective_topk;
            kernels::SparkExecOpts sopts{};
            configure_layer_spark(
                l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                spark_boundary_qb, /*ctrl_active=*/false, layer_use_spark, layer_topk, sopts);
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    S, ws, layer_use_spark, layer_topk, stream_, device_prefix_kv_rows_,
                    /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts)) {
                if (err) *err = "forward_attn_mlp failed reusing device Prefix-KV at layer " + std::to_string(l);
                return false;
            }
        }
    } else if (populate_kv_cache_step) {
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const int slot = l & 1;
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    d_cos, d_sin, S, ws, stream_, /*q_row_start=*/0)) {
                if (err) *err = "forward_qkv_rope failed at step 0 layer " + std::to_string(l);
                return false;
            }
            if (l >= 2) {
                if (hipStreamWaitEvent(stream_, kv_event_b_[slot], 0) != hipSuccess) {
                    if (err) *err = "hipStreamWaitEvent kv_event_b_ failed in step 0";
                    return false;
                }
            }
            launch_pack_kv_prefix_bf16(ws.qkv_bf16, d_kv_stage_[slot], reuse_rows_, inner, stream_);
            if (hipEventRecord(kv_event_a_[slot], stream_) != hipSuccess ||
                hipStreamWaitEvent(kv_dma_stream_, kv_event_a_[slot], 0) != hipSuccess ||
                hipMemcpyAsync(h_static_kv_ + static_cast<size_t>(l) * kv_layer_elems_,
                               d_kv_stage_[slot], kv_layer_bytes_,
                               hipMemcpyDeviceToHost, kv_dma_stream_) != hipSuccess ||
                hipEventRecord(kv_event_b_[slot], kv_dma_stream_) != hipSuccess) {
                if (err) *err = "Async static KV D2H cache population failed at layer " + std::to_string(l);
                return false;
            }
            bool layer_use_spark = ctx.use_spark;
            float layer_topk = effective_topk;
            kernels::SparkExecOpts sopts{};
            configure_layer_spark(
                l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                spark_boundary_qb, /*ctrl_active=*/false, layer_use_spark, layer_topk, sopts);
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    S, ws, layer_use_spark, layer_topk, stream_, /*q_row_start=*/0,
                    /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts)) {
                if (err) *err = "forward_attn_mlp failed at step 0 layer " + std::to_string(l);
                return false;
            }
        }
        for (int s = 0; s < std::min(2, cfg_.num_layers); ++s) {
            if (hipStreamWaitEvent(stream_, kv_event_b_[s], 0) != hipSuccess) {
                if (err) *err = "hipStreamWaitEvent final D2H join failed at step 0";
                return false;
            }
        }
        kv_cache_valid_ = true;
    } else if (use_kv_reuse_step) {
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const int slot = l & 1;
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    d_cos, d_sin, S, ws, stream_, reuse_rows_)) {
                if (err) *err = "forward_qkv_rope failed at layer " + std::to_string(l);
                return false;
            }
            if (hipStreamWaitEvent(stream_, kv_event_a_[slot], 0) != hipSuccess) {
                if (err) *err = "hipStreamWaitEvent kv_event_a_ failed at layer " + std::to_string(l);
                return false;
            }
            launch_unpack_kv_prefix_bf16(d_kv_stage_[slot], ws.qkv_bf16, reuse_rows_, inner, stream_);
            if (l + 2 < cfg_.num_layers) {
                if (hipEventRecord(kv_event_b_[slot], stream_) != hipSuccess ||
                    hipStreamWaitEvent(kv_dma_stream_, kv_event_b_[slot], 0) != hipSuccess ||
                    hipMemcpyAsync(d_kv_stage_[slot],
                                   h_static_kv_ + static_cast<size_t>(l + 2) * kv_layer_elems_,
                                   kv_layer_bytes_, hipMemcpyHostToDevice, kv_dma_stream_) != hipSuccess ||
                    hipEventRecord(kv_event_a_[slot], kv_dma_stream_) != hipSuccess) {
                    if (err) *err = "Async static KV H2D prefetch failed for layer " + std::to_string(l + 2);
                    return false;
                }
            }
            kernels::SparkExecOpts sopts{};
            sopts.d_topk_ratio = d_spark_topk_ratio_;
            sopts.exact_stride_cap = spark_exact_stride_cap_;
            sopts.boundary_qb = spark_boundary_qb;
            sopts.reuse_exact_mask = ctx.use_spark && (spark_layer_mask_reuse_ >= 2) &&
                                     ((l % spark_layer_mask_reuse_) != 0);
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work, d_mod_segs, n_mod_segs_i32,
                    S, ws, ctx.use_spark, effective_topk, stream_, reuse_rows_,
                    /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts)) {
                if (err) *err = "forward_attn_mlp failed at layer " + std::to_string(l);
                return false;
            }
        }
    } else if (graph_capture_allowed && use_chunked_attn && !ctrl_active) {
        int32_t& cap_mr = is_uncond ? uncond_.captured_spark_mask_reuse : captured_spark_mask_reuse_;
        bool& cap_aud   = is_uncond ? uncond_.captured_include_audio : captured_graph_include_audio_;
        auto& runners = is_uncond
                            ? (ctx.use_spark ? uncond_.chunked_graphs_spark : uncond_.chunked_graphs_dense)
                            : (ctx.use_spark ? chunked_graphs_spark_ : chunked_graphs_dense_);
        if (cap_mr != spark_layer_mask_reuse_ || cap_aud != do_aud_vel) {
            for (auto& g : (is_uncond ? uncond_.chunked_graphs_dense : chunked_graphs_dense_)) g.reset();
            for (auto& g : (is_uncond ? uncond_.chunked_graphs_spark : chunked_graphs_spark_)) g.reset();
            (is_uncond ? uncond_.chunked_graphs_dense : chunked_graphs_dense_).clear();
            (is_uncond ? uncond_.chunked_graphs_spark : chunked_graphs_spark_).clear();
            cap_mr = spark_layer_mask_reuse_;
            cap_aud = do_aud_vel;
        }
        if (runners.size() != static_cast<size_t>(cfg_.num_layers) || !runners[0].valid()) {
            if (!capture_chunked_layer_graphs(runners, is_uncond, ctx.use_spark, effective_topk, err)) {
                return false;
            }
        }
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (!runners[static_cast<size_t>(l)].launch(stream_)) {
                if (err) *err = "Chunked layer HIP Graph launch failed at layer " + std::to_string(l);
                return false;
            }
        }
    } else {
        // v0.6.0 Wave 2: 12-Seg SuperBlock HIP Graph chain for S > 48k + ControlNet.
        // Splits 50 DiT layers + 10 CN injections into <= 5-layer segments (<= 3,000 nodes/seg),
        // supporting both resident CN and streaming CN (explicit cross-stream Event rejoin per segment).
        // Gracefully falls back to Eager on any capture or launch error.
        bool ran_seg_cn_graph = false;
        if (graph_capture_allowed && use_chunked_attn && ctrl_active && !is_uncond &&
            opts_.enable_segmented_cn_graph && ctrl_->supports_graph_capture()) {
            if (captured_spark_mask_reuse_ != spark_layer_mask_reuse_ ||
                captured_graph_include_audio_ != do_aud_vel ||
                captured_cn_arena_gen_ != ctrl_->arena_generation()) {
                for (auto& g : seg_cn_graphs_dense_) g.reset();
                seg_cn_graphs_dense_.clear();
                for (auto& g : seg_cn_graphs_spark_) g.reset();
                seg_cn_graphs_spark_.clear();
                captured_spark_mask_reuse_ = spark_layer_mask_reuse_;
                captured_graph_include_audio_ = do_aud_vel;
                captured_cn_arena_gen_ = ctrl_->arena_generation();
            }
            auto& seg_runners = ctx.use_spark ? seg_cn_graphs_spark_ : seg_cn_graphs_dense_;
            bool seg_ready = !seg_runners.empty();
            if (seg_ready) {
                for (const auto& g : seg_runners) {
                    if (!g.valid()) {
                        seg_ready = false;
                        break;
                    }
                }
            }
            if (!seg_ready) {
                for (auto& g : seg_runners) g.reset();
                seg_runners.clear();
                std::string seg_err;

                // Partition [0, cfg_.num_layers) at ControlNet injection points (<= 5 layers/segment).
                struct CnSegSpan {
                    int start_layer = 0;
                    int end_layer = 0;         // exclusive
                    int32_t pre_ctrl_idx = -1; // optional CN after_block executed at segment start
                    bool run_before_block0 = false;
                };
                std::vector<CnSegSpan> seg_plans;
                seg_plans.reserve(14);
                std::vector<int> inj_layers;
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    if (ctrl_->control_index_for_base_layer(l) >= 0) {
                        inj_layers.push_back(l);
                    }
                }
                int cur_l = 0;
                if (!inj_layers.empty()) {
                    int first_end = inj_layers[0] + 1;
                    if (first_end - cur_l <= 5) {
                        seg_plans.push_back(CnSegSpan{cur_l, first_end, -1, true});
                        cur_l = first_end;
                    } else {
                        seg_plans.push_back(CnSegSpan{0, 0, -1, true});
                        while (cur_l < first_end) {
                            const int nxt = std::min(first_end, cur_l + 5);
                            seg_plans.push_back(CnSegSpan{cur_l, nxt, -1, false});
                            cur_l = nxt;
                        }
                    }
                    for (size_t idx = 0; idx < inj_layers.size(); ++idx) {
                        const int32_t ci = ctrl_->control_index_for_base_layer(inj_layers[idx]);
                        const int next_end = (idx + 1 < inj_layers.size()) ? (inj_layers[idx + 1] + 1) : cfg_.num_layers;
                        const int seg_end = std::min(next_end, cur_l + 5);
                        seg_plans.push_back(CnSegSpan{cur_l, seg_end, ci, false});
                        cur_l = seg_end;
                        while (cur_l < next_end) {
                            const int nxt = std::min(next_end, cur_l + 5);
                            seg_plans.push_back(CnSegSpan{cur_l, nxt, -1, false});
                            cur_l = nxt;
                        }
                    }
                } else {
                    seg_plans.push_back(CnSegSpan{0, 0, -1, true});
                    while (cur_l < cfg_.num_layers) {
                        const int nxt = std::min(cfg_.num_layers, cur_l + 5);
                        seg_plans.push_back(CnSegSpan{cur_l, nxt, -1, false});
                        cur_l = nxt;
                    }
                }

                seg_runners.resize(seg_plans.size());
                bool cap_ok = !seg_plans.empty();
                for (size_t si = 0; cap_ok && si < seg_plans.size(); ++si) {
                    const auto& sp = seg_plans[si];
                    auto& gr = seg_runners[si];
                    if (!gr.begin_capture(stream_)) {
                        cap_ok = false;
                        break;
                    }
                    auto abort_seg = [&]() {
                        (void)gr.end_capture_and_instantiate(stream_);
                        gr.reset();
                    };
                    if (sp.run_before_block0) {
                        const H3BlockWorkspace bws0 = get_layer_ws(0);
                        if (!ctrl_->before_block0(is_uncond, d_h_work, bws0, blas_, stream_, &seg_err,
                                                  opts_.cube_sparse ? d_perm_idx : nullptr)) {
                            abort_seg();
                            cap_ok = false;
                            break;
                        }
                    }
                    if (sp.pre_ctrl_idx >= 0) {
                        const int inj_l = (sp.start_layer > 0) ? (sp.start_layer - 1) : 0;
                        const H3BlockWorkspace lws = get_layer_ws(inj_l);
                        bool layer_use_spark = ctx.use_spark;
                        float layer_topk = effective_topk;
                        kernels::SparkExecOpts sopts{};
                        configure_layer_spark(
                            inj_l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                            spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
                        const bool share_spark_mask = ctx.use_spark && layer_use_spark &&
                                                      !lws.chunked_attn && lws.preserve_spark_mask;
                        if (!ctrl_->after_block(
                                sp.pre_ctrl_idx, is_uncond, d_h_work, d_cos, d_sin, lws, blas_,
                                ctx.use_spark, effective_topk, /*spark_sink_kv0=*/0, spark_sink_kv1,
                                stream_, &seg_err, d_spark_topk_ratio_, share_spark_mask)) {
                            abort_seg();
                            cap_ok = false;
                            break;
                        }
                    }
                    for (int l = sp.start_layer; cap_ok && l < sp.end_layer; ++l) {
                        const H3BlockWorkspace lws = get_layer_ws(l);
                        bool layer_use_spark = ctx.use_spark;
                        float layer_topk = effective_topk;
                        kernels::SparkExecOpts sopts{};
                        configure_layer_spark(
                            l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                            spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
                        int32_t layer_q_start = 0;
                        int32_t layer_q_end = -1;
                        resolve_layer_active_rows(l, layer_q_start, layer_q_end);
                        if (!blocks_[static_cast<size_t>(l)].forward_body(
                                d_h_work, d_mod_segs, n_mod_segs_i32, d_cos, d_sin, S, lws,
                                layer_use_spark, layer_topk, stream_, layer_q_start,
                                /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
                            abort_seg();
                            cap_ok = false;
                            break;
                        }
                    }
                    if (cap_ok && !ctrl_->join_dma_on_compute_stream(stream_, &seg_err)) {
                        abort_seg();
                        cap_ok = false;
                        break;
                    }
                    if (cap_ok && !gr.end_capture_and_instantiate(stream_)) {
                        gr.reset();
                        cap_ok = false;
                        break;
                    }
                }
                if (!cap_ok) {
                    for (auto& g : seg_runners) g.reset();
                    seg_runners.clear();
                    (void)ctrl_->preload_block0(stream_, nullptr);
                } else {
                    seg_ready = true;
                    captured_cn_arena_gen_ = ctrl_->arena_generation();
                }
            }
            if (seg_ready) {
                bool launch_ok = true;
                for (const auto& g : seg_runners) {
                    if (!g.launch(stream_)) {
                        launch_ok = false;
                        break;
                    }
                }
                if (launch_ok) {
                    ran_seg_cn_graph = true;
                } else {
                    for (auto& g : seg_runners) g.reset();
                    seg_runners.clear();
                }
            }
        }
        if (!ran_seg_cn_graph) {
            if (ctrl_active) {
                const H3BlockWorkspace bws0 = get_layer_ws(0);
                if (!ctrl_->before_block0(is_uncond, d_h_work, bws0, blas_, stream_, err,
                                          opts_.cube_sparse ? d_perm_idx : nullptr)) {
                    return false;
                }
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const H3BlockWorkspace lws = get_layer_ws(l);
                bool layer_use_spark = ctx.use_spark;
                float layer_topk = effective_topk;
                kernels::SparkExecOpts sopts{};
                configure_layer_spark(
                    l, S, ctx.use_spark, effective_topk, has_aud, aud_seg,
                    spark_boundary_qb, ctrl_active, layer_use_spark, layer_topk, sopts);
                int32_t layer_q_start = 0;
                int32_t layer_q_end = -1;
                resolve_layer_active_rows(l, layer_q_start, layer_q_end);
                if (!blocks_[static_cast<size_t>(l)].forward_body(
                        d_h_work, d_mod_segs, n_mod_segs_i32, d_cos, d_sin, S, lws,
                        layer_use_spark, layer_topk, stream_, layer_q_start,
                        /*spark_sink_kv0=*/0, spark_sink_kv1, &sopts, layer_q_end)) {
                    if (err) *err = "forward_body failed at layer " + std::to_string(l);
                    return false;
                }
                if (ctrl_active) {
                    const int32_t ci = ctrl_->control_index_for_base_layer(l);
                    if (ci >= 0) {
                        const bool share_spark_mask = ctx.use_spark && layer_use_spark &&
                                                      !lws.chunked_attn && lws.preserve_spark_mask;
                        if (!ctrl_->after_block(
                                ci, is_uncond, d_h_work, d_cos, d_sin, lws, blas_,
                                ctx.use_spark, effective_topk, /*spark_sink_kv0=*/0, spark_sink_kv1,
                                stream_, err, d_spark_topk_ratio_, share_spark_mask)) {
                            return false;
                        }
                    }
                }
            }
            if (ctrl_active) {
                if (!ctrl_->join_dma_on_compute_stream(stream_, err)) {
                    return false;
                }
            }
        }
    }

    // Fused FinalLayer + unpatchify/unpack (-out velocity convention)
    const ModSegment final_aud_seg{aud_seg.start, aud_seg.stop, 0};
    if (cube_perm_vid) {
        __hip_bfloat16* d_vid_lin_tmp = get_layer_ws(0).proj_out_bf16;
        launch_unpermute_tokens_bf16(
            d_h_work + static_cast<size_t>(vid_seg.start) * hidden,
            d_vid_lin_tmp,
            d_perm_idx + vid_seg.start,
            vid_tokens_, vid_tokens_, hidden,
            stream_, /*index_bias=*/vid_seg.start);
        const ModSegment final_vid_seg_lin{0, vid_tokens_, 0};
        if (!non_block_.forward_final_layer_fused_unpatchify(
                d_vid_lin_tmp, d_final_adaln_table_,
                final_vid_seg_lin, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, d_v_pred_video,
                nullptr, 0, nullptr,
                stream_, err,
                &d_final_mod_rows_[0], nullptr)) {
            return false;
        }
        if (do_aud_vel) {
            const ModSegment empty_vid_seg{0, 0, 0};
            if (!non_block_.forward_final_layer_fused_unpatchify(
                    d_h_work, d_final_adaln_table_,
                    empty_vid_seg, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, nullptr,
                    &final_aud_seg, aud_t_, d_v_pred_audio,
                    stream_, err,
                    nullptr, &d_final_mod_rows_[1])) {
                return false;
            }
        }
    } else {
        const ModSegment final_vid_seg{vid_seg.start, vid_seg.stop, 0};
        if (!non_block_.forward_final_layer_fused_unpatchify(
                d_h_work, d_final_adaln_table_,
                final_vid_seg, vid_t_, vid_h_, vid_w_, vid_h_pad_, vid_w_pad_, d_v_pred_video,
                do_aud_vel ? &final_aud_seg : nullptr, aud_t_,
                do_aud_vel ? d_v_pred_audio : nullptr,
                stream_, err,
                &d_final_mod_rows_[0],
                do_aud_vel ? &d_final_mod_rows_[1] : nullptr)) {
            return false;
        }
    }
    return true;
}

bool H3Model::run_step(
    const H3StepContext& ctx,
    const float* video_x_host,
    const float* audio_x_host,
    float* v_pred_video_host,
    float* v_pred_audio_host,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "H3Model::run_step called before init()";
        return false;
    }
    const bool need_audio_in = has_audio_seg_ && audio_numel_ > 0 && audio_x_host != nullptr && !locked_audio_embedded_;
    const bool need_audio_vel = has_audio_seg_ && !ctx.lock_audio && v_pred_audio_host != nullptr && audio_numel_ > 0;

    if (need_audio_in) {
        if (!io_stage_.h2d(d_audio_in_, audio_x_host, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D audio_x failed";
            return false;
        }
    }
    if (video_numel_ > 0) {
        if (!io_stage_.h2d(d_video_in_, video_x_host, video_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D video_x failed";
            return false;
        }
    }

    if (!run_step_branch_device(
            ctx, /*is_uncond=*/false,
            d_video_in_, need_audio_in ? d_audio_in_ : nullptr,
            d_video_out_, need_audio_vel ? d_audio_out_ : nullptr,
            /*embed_audio_dynamic=*/need_audio_in,
            /*compute_audio_vel=*/need_audio_vel,
            err)) {
        return false;
    }

    if (video_numel_ > 0) {
        if (!io_stage_.d2h(v_pred_video_host, d_video_out_, video_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H v_pred_video failed";
            return false;
        }
    }
    if (need_audio_vel) {
        if (!io_stage_.d2h(v_pred_audio_host, d_audio_out_, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H v_pred_audio failed";
            return false;
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of H3Model::run_step";
        return false;
    }
    return true;
}

bool H3Model::sample_e2e(
    H3DualPassScheduleConfig sample_cfg,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    const KeyframeReinjectEngine* reinject_engine,
    int32_t* out_model_evals,
    std::string* err)
{
    if (sample_cfg.cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
    }
    return sample_mode_runtime(
        sample_cfg, t_sched,
        video_noise, video_init, video_out,
        audio_noise, audio_init, audio_out,
        reinject_engine, out_model_evals, nullptr, nullptr, err);
}

bool H3Model::sample_e2e(
    H3SampleConfig sample_cfg,
    float cfg_scale,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    std::string* err)
{
    if (cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
    }
    H3DualPassScheduleConfig dual_cfg{};
    dual_cfg.steps = sample_cfg.steps;
    dual_cfg.denoise = sample_cfg.denoise;
    dual_cfg.cfg_scale = cfg_scale;
    dual_cfg.shift_v = sample_cfg.shift_v;
    dual_cfg.shift_a = sample_cfg.shift_a;
    dual_cfg.dense_steps = sample_cfg.dense_steps;
    dual_cfg.spark_topk = sample_cfg.spark_topk;
    dual_cfg.lock_audio = sample_cfg.lock_audio;
    dual_cfg.reuse_kv = sample_cfg.reuse_kv;
    if (dual_cfg.cfg_scale > 1.0f) {
        dual_cfg.reuse_kv = false;
    }
    return sample_mode_runtime(
        dual_cfg, t_sched,
        video_noise, video_init, video_out,
        audio_noise, audio_init, audio_out,
        nullptr, nullptr, nullptr, nullptr, err);
}

bool H3Model::run_single_step_oracle(
    const H3OracleStepInputs& in,
    bool use_spark,
    float spark_topk,
    bool use_hip_graph,
    H3OracleStepOutputs& out,
    std::string* err)
{
    if (!weights_loaded_) {
        if (err) *err = "run_single_step_oracle requires init_weights_only() first";
        return false;
    }
    release_session();

    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const int32_t half_rot = cfg_.rot_dim / 2;
    const int32_t vid_h_pad = ((in.vid_h + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
    const int32_t vid_w_pad = ((in.vid_w + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
    const int32_t vid_tokens = (in.vid_t / dims.patch_t) * (vid_h_pad / dims.patch_h) * (vid_w_pad / dims.patch_w);
    const int32_t aud_tokens = dims.audio_channels * in.aud_t;
    const size_t vid_numel = static_cast<size_t>(dims.video_channels) * in.vid_t * in.vid_h * in.vid_w;
    const size_t aud_numel = static_cast<size_t>(dims.audio_patch_dim) * dims.audio_channels * in.aud_t;

    seq_len_ = in.seq_len;
    unique_t_count_ = in.num_unique_t;
    std::vector<H3SegmentDesc> seg_vec(in.segments, in.segments + in.num_segments);
    if (!build_expanded_mod_spans(seg_vec, in.text_token_tags, in.text_len, in.seq_len, err)) {
        return false;
    }

    const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
    const size_t adaln_bytes = H3AdalnTable::required_bytes(
        cfg_.num_layers, in.num_unique_t, n_mod, hidden) + 4096ull;
    if (!adaln_arena_.init(adaln_bytes)) {
        if (err) *err = "Failed allocating adaln_arena in oracle";
        return false;
    }

    const size_t act_cap = 2048ull * 1024ull * 1024ull; // 2 GiB ample for oracle S<=16K
    if (!act_arena_.init(act_cap)) {
        if (err) *err = "Failed allocating act_arena in oracle";
        return false;
    }

    auto* d_ut = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.num_unique_t) * sizeof(float), 256));
    d_t_emb_all_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.num_unique_t) * dims.time_embed_dim * sizeof(__hip_bfloat16), 256));
    d_t_emb_all_f32_ = dims.use_adaln_curves
        ? static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.num_unique_t) * dims.time_embed_dim * sizeof(float), 256))
        : nullptr;
    d_cos_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * half_rot * sizeof(float), 256));
    d_sin_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * half_rot * sizeof(float), 256));
    d_h_work_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.seq_len) * hidden * sizeof(__hip_bfloat16), 256));
    d_mod_segments_ = static_cast<ModSegment*>(
        act_arena_.alloc(expanded_spans_.size() * sizeof(ModSegment), 256));
    auto* d_pos = static_cast<double*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * 3 * sizeof(double), 256));
    auto* d_txt_in = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.text_len) * in.text_dim * sizeof(__hip_bfloat16), 256));
    d_video_in_ = static_cast<float*>(act_arena_.alloc(vid_numel * sizeof(float), 256));
    d_audio_in_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(aud_numel, 1) * sizeof(float), 256));
    d_video_rows_out_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(vid_tokens) * dims.video_patch_dim * sizeof(float), 256));
    d_audio_rows_out_ = static_cast<float*>(act_arena_.alloc(
        static_cast<size_t>(std::max<int32_t>(aud_tokens, 1)) * std::max<int32_t>(dims.audio_patch_dim, 1) * sizeof(float), 256));
    d_video_out_ = static_cast<float*>(act_arena_.alloc(vid_numel * sizeof(float), 256));
    d_audio_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(aud_numel, 1) * sizeof(float), 256));

    if (!non_block_.allocate_workspace(
            act_arena_, in.num_unique_t, in.text_len, vid_tokens, std::max<int32_t>(aud_tokens, 1), mod_ws_, err,
            /*alloc_legacy_proj_scratch=*/true)) {
        return false;
    }
    H3BlockWorkspace shared_bws{};
    if (!blocks_[0].allocate_workspace(
            act_arena_, in.seq_len, in.num_unique_t, shared_bws, err,
            opts_.mlp_chunk_tokens, /*alloc_adaln_ws=*/false)) {
        return false;
    }

    // 1. TimeEmbedder + 50-layer AdaLN Precompute
    (void)hipMemcpyAsync(d_ut, in.unique_t, static_cast<size_t>(in.num_unique_t) * sizeof(float), hipMemcpyHostToDevice, stream_);
    if (!non_block_.forward_time_embedder(blas_, d_ut, in.num_unique_t, d_t_emb_all_, d_t_emb_all_f32_, mod_ws_, stream_, err)) {
        return false;
    }
    (void)hipStreamSynchronize(stream_);

    out.t_emb.resize(static_cast<size_t>(in.num_unique_t) * dims.time_embed_dim);
    (void)hipMemcpy(out.t_emb.data(), d_t_emb_all_, out.t_emb.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    H3AdalnPrecomputer precomp;
    precomp.set_pack_threads(12);
    if (!precomp.precompute(model_mmap_, cfg_, d_t_emb_all_, in.num_unique_t,
                            adaln_arena_, adaln_table_, stream_, err, &act_arena_, d_t_emb_all_f32_)) {
        return false;
    }
    adaln_precomp_ms_ = precomp.last_stats().total_wall_ms;

    block_ws_.assign(static_cast<size_t>(cfg_.num_layers), shared_bws);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        adaln_table_.bind_layer_to_workspace(l, block_ws_[static_cast<size_t>(l)]);
    }

    // 2. TokenRefiner + PatchEmbed + RoPE
    (void)hipMemcpyAsync(d_pos, in.position_ids, static_cast<size_t>(in.seq_len) * 3 * sizeof(double), hipMemcpyHostToDevice, stream_);
    if (!non_block_.forward_rope_from_f64(d_pos, in.seq_len, d_cos_, d_sin_, stream_)) {
        if (err) *err = "forward_rope_from_f64 failed";
        return false;
    }

    for (const auto& s : seg_vec) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        __hip_bfloat16* dst = d_h_work_ + static_cast<size_t>(s.start) * hidden;
        if (kind == H3SegmentKind::Text) {
            (void)hipMemcpyAsync(d_txt_in, in.text_embeds,
                                 static_cast<size_t>(in.text_len) * in.text_dim * sizeof(__hip_bfloat16),
                                 hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_token_refiner(blas_, d_txt_in, in.text_len, dst, mod_ws_, stream_, err)) {
                return false;
            }
            out.h_after_refiner.resize(static_cast<size_t>(in.text_len) * hidden);
            (void)hipMemcpyAsync(out.h_after_refiner.data(), dst,
                                 out.h_after_refiner.size() * sizeof(__hip_bfloat16),
                                 hipMemcpyDeviceToHost, stream_);
        } else if (kind == H3SegmentKind::Audio) {
            (void)hipMemcpyAsync(d_audio_in_, in.x_audio, aud_numel * sizeof(float), hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_audio_patch_embed(blas_, d_audio_in_, in.aud_t, dst, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
        } else if (kind == H3SegmentKind::Video) {
            (void)hipMemcpyAsync(d_video_in_, in.x_video, vid_numel * sizeof(float), hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_video_patch_embed(
                    blas_, d_video_in_, in.vid_t, in.vid_h, in.vid_w, dst, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
        }
    }

    std::vector<ModSegment> h_mod_segs(expanded_spans_.size());
    fill_step_mod_segments(in.idx_v, in.idx_a, in.idx_vcond, in.idx_acond, h_mod_segs.data());
    (void)hipMemcpyAsync(d_mod_segments_, h_mod_segs.data(), h_mod_segs.size() * sizeof(ModSegment), hipMemcpyHostToDevice, stream_);
    (void)hipStreamSynchronize(stream_);

    out.h_packed_in.resize(static_cast<size_t>(in.seq_len) * hidden);
    (void)hipMemcpy(out.h_packed_in.data(), d_h_work_, out.h_packed_in.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    // 3. 50-layer DiTBlock forward (Eager or HIP Graph)
    if (use_hip_graph) {
        GraphRunner g;
        if (!capture_backbone_graph(g, use_spark, spark_topk, /*with_controlnet=*/false, err)) {
            return false;
        }
        if (!g.launch(stream_)) {
            if (err) *err = "GraphRunner::launch failed in run_single_step_oracle";
            return false;
        }
    } else {
        const int32_t n_mod_segs = static_cast<int32_t>(expanded_spans_.size());
        const int32_t spark_sink_kv1 = has_video_seg_ ? ((video_seg_desc_.start + 63) / 64) : 0;
        const size_t layer_elems = static_cast<size_t>(in.seq_len) * hidden;
        out.h_layers.resize(static_cast<size_t>(cfg_.num_layers) * layer_elems);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (!blocks_[static_cast<size_t>(l)].forward_body(
                    d_h_work_, d_mod_segments_, n_mod_segs, d_cos_, d_sin_,
                    in.seq_len, block_ws_[static_cast<size_t>(l)], use_spark, spark_topk, stream_,
                    /*q_row_start=*/0, /*spark_sink_kv0=*/0, spark_sink_kv1)) {
                if (err) *err = "Eager forward_body failed at layer " + std::to_string(l);
                return false;
            }
            (void)hipStreamSynchronize(stream_);
            (void)hipMemcpy(out.h_layers.data() + static_cast<size_t>(l) * layer_elems,
                            d_h_work_, layer_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);
            if (l == 0) {
                out.h_after_b0.assign(out.h_layers.begin(), out.h_layers.begin() + layer_elems);
            } else if (l == 24) {
                out.h_after_b24.assign(out.h_layers.begin() + 24 * layer_elems,
                                       out.h_layers.begin() + 25 * layer_elems);
            }
        }
    }
    (void)hipStreamSynchronize(stream_);

    out.h_final.resize(static_cast<size_t>(in.seq_len) * hidden);
    (void)hipMemcpy(out.h_final.data(), d_h_work_, out.h_final.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    // 4. FinalLayer + unpatchify/unpack (-out)
    if (in.pdd_block_weights != nullptr && in.pdd_num_weights > 0) {
        if (!update_pdd_video_head(in.pdd_block_weights, in.pdd_num_weights, err)) {
            return false;
        }
    }
    const ModSegment final_vid_seg{video_seg_desc_.start, video_seg_desc_.stop, in.idx_v};
    const ModSegment final_aud_seg{audio_seg_desc_.start, audio_seg_desc_.stop, in.idx_a};
    if (!non_block_.forward_final_layer(
            blas_, d_h_work_, d_t_emb_all_, in.num_unique_t,
            final_vid_seg, d_video_rows_out_,
            has_audio_seg_ ? &final_aud_seg : nullptr,
            has_audio_seg_ ? d_audio_rows_out_ : nullptr,
            mod_ws_, stream_, err, d_t_emb_all_f32_)) {
        return false;
    }

    launch_unpatchify_video_f32(
        d_video_rows_out_, d_video_out_,
        dims.video_channels, in.vid_t / dims.patch_t, vid_h_pad / dims.patch_h, vid_w_pad / dims.patch_w,
        dims.patch_t, dims.patch_h, dims.patch_w, in.vid_t, in.vid_h, in.vid_w,
        /*negate_output=*/true, stream_);
    if (has_audio_seg_) {
        launch_unpack_audio_f32(
            d_audio_rows_out_, d_audio_out_,
            dims.audio_patch_dim, dims.audio_channels, in.aud_t,
            /*negate_output=*/true, stream_);
    }
    (void)hipStreamSynchronize(stream_);

    out.out_video.resize(vid_numel);
    (void)hipMemcpy(out.out_video.data(), d_video_out_, vid_numel * sizeof(float), hipMemcpyDeviceToHost);
    if (has_audio_seg_) {
        out.out_audio.resize(aud_numel);
        (void)hipMemcpy(out.out_audio.data(), d_audio_out_, aud_numel * sizeof(float), hipMemcpyDeviceToHost);
    }

    update_peak_vram();
    return true;
}

} // namespace r9700::models::h3

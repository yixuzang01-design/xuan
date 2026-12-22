#include "models/h3/h3_controlnet_gpu.hpp"
#include "models/h3/h3_modules.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

namespace r9700::models::h3 {

namespace {

constexpr size_t align256(size_t x) noexcept {
    return (x + 255ULL) & ~255ULL;
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

// Resolve checkpoint key with optional "diffusion_model." / "model.diffusion_model." prefix.
std::string resolve_ctrl_key(const SafetensorsMmap& st, const std::string& suffix) {
    if (st.has(suffix)) return suffix;
    const std::string p1 = "diffusion_model." + suffix;
    if (st.has(p1)) return p1;
    const std::string p2 = "model.diffusion_model." + suffix;
    if (st.has(p2)) return p2;
    return {};
}

bool require_tensor(
    const SafetensorsMmap& st,
    const std::string& suffix,
    DType expected_dtype,
    const std::vector<int64_t>& expected_shape,
    const SafetensorEntry*& out_entry,
    std::string* err)
{
    const std::string key = resolve_ctrl_key(st, suffix);
    if (key.empty()) {
        set_err(err, "Missing ControlNet tensor key: " + suffix);
        return false;
    }
    const auto& e = st.at(key);
    if (e.dtype != expected_dtype) {
        set_err(err, "Unexpected dtype for ControlNet tensor: " + key);
        return false;
    }
    if (e.shape != expected_shape) {
        std::ostringstream oss;
        oss << "Unexpected shape for ControlNet tensor " << key << ": got [";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i) oss << ", ";
            oss << e.shape[i];
        }
        oss << "], expected [";
        for (size_t i = 0; i < expected_shape.size(); ++i) {
            if (i) oss << ", ";
            oss << expected_shape[i];
        }
        oss << "]";
        set_err(err, oss.str());
        return false;
    }
    out_entry = &e;
    return true;
}

// Query Linux host MemAvailable in bytes from /proc/meminfo (ZERO popen/system).
size_t query_host_mem_available_bytes() noexcept {
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) return 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            size_t kib = 0;
            if (iss >> kib) {
                return kib * 1024ULL;
            }
        }
    }
    return 0;
}

// Multi-threaded host memcpy into pinned memory (used once at init to stage 10 blocks fast).
void parallel_memcpy_host(void* dst, const void* src, size_t nbytes, int num_threads) {
    if (nbytes == 0) return;
    if (num_threads <= 1 || nbytes < (4ULL << 20)) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const int threads = std::min(num_threads, 8);
    const size_t chunk = ((nbytes + static_cast<size_t>(threads) - 1ULL) /
                          static_cast<size_t>(threads) + 4095ULL) & ~4095ULL;
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads - 1));
    for (int t = 1; t < threads; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        if (begin >= nbytes) break;
        const size_t len = std::min(chunk, nbytes - begin);
        pool.emplace_back([d, s, begin, len]() { std::memcpy(d + begin, s + begin, len); });
    }
    const size_t len0 = std::min(chunk, nbytes);
    std::memcpy(d, s, len0);
    for (auto& th : pool) {
        if (th.joinable()) th.join();
    }
}

// Pack one ControlNet block's streamed BF16 tensors into a contiguous 256B-aligned host packet.
bool pack_block_host_packet(
    const SafetensorsMmap& st,
    int32_t k,
    int32_t hidden,
    int32_t inner,
    int32_t ffn,
    bool fc1_swiglu_swapped,
    const H3ControlNetBlockPacketLayout& layout,
    uint8_t* dst_packet,
    int copy_threads,
    std::string* err)
{
    const std::string pfx = "control_blocks." + std::to_string(k) + ".";
    const SafetensorEntry* e_qkv = nullptr;
    const SafetensorEntry* e_out = nullptr;
    const SafetensorEntry* e_fc1 = nullptr;
    const SafetensorEntry* e_fc2 = nullptr;
    const SafetensorEntry* e_aw  = nullptr;
    const SafetensorEntry* e_ab  = nullptr;

    if (!require_tensor(st, pfx + "attn.qkv_proj.weight", DType::BF16, {3LL * inner, hidden}, e_qkv, err) ||
        !require_tensor(st, pfx + "attn.out_proj.weight", DType::BF16, {hidden, inner}, e_out, err) ||
        !require_tensor(st, pfx + "mlp.fc1.weight", DType::BF16, {2LL * ffn, hidden}, e_fc1, err) ||
        !require_tensor(st, pfx + "mlp.fc2.weight", DType::BF16, {hidden, ffn}, e_fc2, err) ||
        !require_tensor(st, pfx + "after_proj.weight", DType::BF16, {hidden, hidden}, e_aw, err) ||
        !require_tensor(st, pfx + "after_proj.bias", DType::BF16, {hidden}, e_ab, err)) {
        return false;
    }

    parallel_memcpy_host(dst_packet + layout.qkv_off, e_qkv->host_ptr, layout.qkv_bytes, copy_threads);
    parallel_memcpy_host(dst_packet + layout.out_off, e_out->host_ptr, layout.out_bytes, copy_threads);

    if (fc1_swiglu_swapped) {
        // Disk layout is ALREADY [gate(:ffn), up(ffn:)] matching launch_swiglu_bf16.
        parallel_memcpy_host(dst_packet + layout.fc1_off, e_fc1->host_ptr, layout.fc1_bytes, copy_threads);
    } else {
        // Official unswapped diffusers layout [up(:ffn), gate(ffn:)] -> swap halves on host staging.
        const size_t half_bytes = layout.fc1_bytes / 2ULL;
        const auto* src_fc1 = static_cast<const uint8_t*>(e_fc1->host_ptr);
        parallel_memcpy_host(dst_packet + layout.fc1_off, src_fc1 + half_bytes, half_bytes, copy_threads);
        parallel_memcpy_host(dst_packet + layout.fc1_off + half_bytes, src_fc1, half_bytes, copy_threads);
    }

    parallel_memcpy_host(dst_packet + layout.fc2_off, e_fc2->host_ptr, layout.fc2_bytes, copy_threads);
    parallel_memcpy_host(dst_packet + layout.after_w_off, e_aw->host_ptr, layout.after_w_bytes, copy_threads);
    std::memcpy(dst_packet + layout.after_b_off, e_ab->host_ptr, layout.after_b_bytes);
    return true;
}

struct ScopedAdalnTemp {
    DoublePinnedStagingBuffer stage;
    StaticArena dev_arena;
    __hip_bfloat16* d_w = nullptr;
    __hip_bfloat16* d_b = nullptr;
    int32_t* d_indices = nullptr;
    __hip_bfloat16* d_t_gather = nullptr;
    __hip_bfloat16* d_t_silu = nullptr;
    __hip_bfloat16* d_adaln_raw = nullptr;
};

struct ScopedEmbedTemp {
    PinnedStagingBuffer stage;
    StaticArena dev_arena;
    float* d_ctrl_lat = nullptr;
    float* d_patches = nullptr;
    float* d_proj_chunk = nullptr;
};

} // namespace

// =============================================================================
// H3ControlNetBranchState
// =============================================================================

H3ControlNetBranchState::H3ControlNetBranchState(H3ControlNetBranchState&& other) noexcept
    : ready(other.ready),
      seq_len(other.seq_len),
      num_mod_segments(other.num_mod_segments),
      video_start(other.video_start),
      video_stop(other.video_stop),
      zero_cond_img_spans(std::move(other.zero_cond_img_spans)),
      arena(std::move(other.arena)),
      d_ctrl_stream(other.d_ctrl_stream),
      d_non_audio_mask(other.d_non_audio_mask),
      d_row_kind(other.d_row_kind),
      d_mod_segments(other.d_mod_segments),
      h_mod_segments_pinned(other.h_mod_segments_pinned),
      mod_seg_ring_cursor(other.mod_seg_ring_cursor)
{
    for (size_t i = 0; i < kModSegRingSlots; ++i) {
        mod_seg_ring_events[i] = other.mod_seg_ring_events[i];
        mod_seg_ring_in_flight[i] = other.mod_seg_ring_in_flight[i];
        other.mod_seg_ring_events[i] = nullptr;
        other.mod_seg_ring_in_flight[i] = false;
    }
    other.mod_seg_ring_cursor = 0;
    other.ready = false;
    other.seq_len = 0;
    other.num_mod_segments = 0;
    other.video_start = 0;
    other.video_stop = 0;
    other.d_ctrl_stream = nullptr;
    other.d_non_audio_mask = nullptr;
    other.d_row_kind = nullptr;
    other.d_mod_segments = nullptr;
    other.h_mod_segments_pinned = nullptr;
}

H3ControlNetBranchState& H3ControlNetBranchState::operator=(H3ControlNetBranchState&& other) noexcept {
    if (this != &other) {
        release();
        ready = other.ready;
        seq_len = other.seq_len;
        num_mod_segments = other.num_mod_segments;
        video_start = other.video_start;
        video_stop = other.video_stop;
        zero_cond_img_spans = std::move(other.zero_cond_img_spans);
        arena = std::move(other.arena);
        d_ctrl_stream = other.d_ctrl_stream;
        d_non_audio_mask = other.d_non_audio_mask;
        d_row_kind = other.d_row_kind;
        d_mod_segments = other.d_mod_segments;
        h_mod_segments_pinned = other.h_mod_segments_pinned;
        mod_seg_ring_cursor = other.mod_seg_ring_cursor;
        for (size_t i = 0; i < kModSegRingSlots; ++i) {
            mod_seg_ring_events[i] = other.mod_seg_ring_events[i];
            mod_seg_ring_in_flight[i] = other.mod_seg_ring_in_flight[i];
            other.mod_seg_ring_events[i] = nullptr;
            other.mod_seg_ring_in_flight[i] = false;
        }
        other.mod_seg_ring_cursor = 0;

        other.ready = false;
        other.seq_len = 0;
        other.num_mod_segments = 0;
        other.video_start = 0;
        other.video_stop = 0;
        other.d_ctrl_stream = nullptr;
        other.d_non_audio_mask = nullptr;
        other.d_row_kind = nullptr;
        other.d_mod_segments = nullptr;
        other.h_mod_segments_pinned = nullptr;
    }
    return *this;
}

void H3ControlNetBranchState::release() noexcept {
    for (size_t i = 0; i < kModSegRingSlots; ++i) {
        if (mod_seg_ring_events[i] != nullptr) {
            (void)hipEventDestroy(mod_seg_ring_events[i]);
            mod_seg_ring_events[i] = nullptr;
        }
        mod_seg_ring_in_flight[i] = false;
    }
    mod_seg_ring_cursor = 0;
    if (h_mod_segments_pinned) {
        (void)hipHostFree(h_mod_segments_pinned);
        h_mod_segments_pinned = nullptr;
    }
    arena.release();
    d_ctrl_stream = nullptr;
    d_non_audio_mask = nullptr;
    d_row_kind = nullptr;
    d_mod_segments = nullptr;
    zero_cond_img_spans.clear();
    ready = false;
    seq_len = 0;
    num_mod_segments = 0;
    video_start = 0;
    video_stop = 0;
}

// =============================================================================
// H3ControlNetGpu
// =============================================================================

H3ControlNetBlockPacketLayout H3ControlNetGpu::compute_block_packet_layout(
    int32_t hidden,
    int32_t inner,
    int32_t ffn) noexcept
{
    H3ControlNetBlockPacketLayout l{};
    if (hidden <= 0 || inner <= 0 || ffn <= 0) return l;
    const size_t h = static_cast<size_t>(hidden);
    const size_t in = static_cast<size_t>(inner);
    const size_t f = static_cast<size_t>(ffn);
    size_t off = 0;

    l.qkv_off = off;
    l.qkv_bytes = 3ULL * in * h * sizeof(__hip_bfloat16);
    off = align256(off + l.qkv_bytes);

    l.out_off = off;
    l.out_bytes = h * in * sizeof(__hip_bfloat16);
    off = align256(off + l.out_bytes);

    l.fc1_off = off;
    l.fc1_bytes = 2ULL * f * h * sizeof(__hip_bfloat16);
    off = align256(off + l.fc1_bytes);

    l.fc2_off = off;
    l.fc2_bytes = h * f * sizeof(__hip_bfloat16);
    off = align256(off + l.fc2_bytes);

    l.after_w_off = off;
    l.after_w_bytes = h * h * sizeof(__hip_bfloat16);
    off = align256(off + l.after_w_bytes);

    l.after_b_off = off;
    l.after_b_bytes = h * sizeof(__hip_bfloat16);
    off = align256(off + l.after_b_bytes);

    l.total_bytes = off;
    return l;
}

void H3ControlNetGpu::release() noexcept {
    if (ctrl_dma_stream_) {
        (void)hipStreamSynchronize(ctrl_dma_stream_);
    }
    for (int i = 0; i < 2; ++i) {
        if (slot_ready_ev_[i]) {
            (void)hipEventDestroy(slot_ready_ev_[i]);
            slot_ready_ev_[i] = nullptr;
        }
        if (slot_done_ev_[i]) {
            (void)hipEventDestroy(slot_done_ev_[i]);
            slot_done_ev_[i] = nullptr;
        }
    }
    if (dma_fork_ev_) {
        (void)hipEventDestroy(dma_fork_ev_);
        dma_fork_ev_ = nullptr;
    }
    if (ctrl_dma_stream_) {
        (void)hipStreamDestroy(ctrl_dma_stream_);
        ctrl_dma_stream_ = nullptr;
    }

    cond_branch_.release();
    uncond_branch_.release();

    embed_arena_.release();
    d_ctrl_embed_ = nullptr;
    d_ctrl_zero_bias_ = nullptr;

    fallback_stage_.release();
    fallback_st_.close();
    if (h_blocks_pinned_) {
        (void)hipHostFree(h_blocks_pinned_);
        h_blocks_pinned_ = nullptr;
    }
    h_blocks_pinned_bytes_ = 0;

    slot_arena_.release();
    d_slot_[0] = nullptr;
    d_slot_[1] = nullptr;

    resident_arena_.release();
    d_control_proj_in_w_ = nullptr;
    d_control_proj_in_b_ = nullptr;
    d_before_proj_w_ = nullptr;
    d_before_proj_b_ = nullptr;
    resident_norms_.clear();

    ctrl_adaln_arena_.release();
    ctrl_adaln_table_ = H3AdalnTable{};

    active_steps_.clear();
    active_base_t_indices_.clear();
    base_to_ctrl_t_idx_.clear();

    schema_ = H3FunControlNetSchema{};
    stats_ = H3ControlNetGpuStats{};
    block_layout_ = H3ControlNetBlockPacketLayout{};

    enabled_ = false;
    embed_ready_ = false;
    pinned_blocks_mode_ = false;
    block0_preloaded_ = false;
    dma_forked_in_step_ = false;
    last_prefetched_slot_ = 0;
    strength_ = 0.0f;
    num_blocks_ = 0;
    hidden_ = 0;
    num_heads_ = 0;
    head_dim_ = 0;
    inner_ = 0;
    ffn_ = 0;
    control_in_dim_ = 0;
    adaln_in_dim_ = 0;
    adaln_out_features_ = 0;
    n_modalities_ = 3;
    rot_dim_ = 96;
    M_all_ = 0;
    M_ctrl_ = 0;
    n_vid_tokens_ = 0;
}

bool H3ControlNetGpu::is_step_active(int32_t step) const noexcept {
    if (!enabled_ || step < 0 || static_cast<size_t>(step) >= active_steps_.size()) {
        return false;
    }
    return active_steps_[static_cast<size_t>(step)] != 0u;
}

int32_t H3ControlNetGpu::control_index_for_base_layer(int32_t base_layer) const noexcept {
    if (!enabled_) return -1;
    for (size_t i = 0; i < schema_.injection_layers.size(); ++i) {
        if (schema_.injection_layers[i] == base_layer) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

H3ControlNetGpu::StreamedBlockView H3ControlNetGpu::slot_view(int slot) const noexcept {
    const uint8_t* base = d_slot_[slot & 1];
    if (!base) return StreamedBlockView{};
    return StreamedBlockView{
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.qkv_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.out_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.fc1_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.fc2_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.after_w_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.after_b_off),
    };
}

const uint8_t* H3ControlNetGpu::pinned_block_ptr(int32_t ctrl_idx) const noexcept {
    if (!h_blocks_pinned_ || ctrl_idx < 0 || ctrl_idx >= num_blocks_) return nullptr;
    return h_blocks_pinned_ + static_cast<size_t>(ctrl_idx) * block_layout_.total_bytes;
}

bool H3ControlNetGpu::stage_block_to_slot_fallback(
    int32_t ctrl_idx,
    int slot,
    hipStream_t stream,
    std::string* err)
{
    if (ctrl_idx < 0 || ctrl_idx >= num_blocks_ || !d_slot_[slot & 1]) {
        set_err(err, "Invalid fallback stage arguments in H3ControlNetGpu");
        return false;
    }
    uint8_t* dst = d_slot_[slot & 1];
    const std::string pfx = "control_blocks." + std::to_string(ctrl_idx) + ".";
    const SafetensorEntry* e_qkv = nullptr;
    const SafetensorEntry* e_out = nullptr;
    const SafetensorEntry* e_fc1 = nullptr;
    const SafetensorEntry* e_fc2 = nullptr;
    const SafetensorEntry* e_aw  = nullptr;
    const SafetensorEntry* e_ab  = nullptr;

    if (!require_tensor(fallback_st_, pfx + "attn.qkv_proj.weight", DType::BF16, {3LL * inner_, hidden_}, e_qkv, err) ||
        !require_tensor(fallback_st_, pfx + "attn.out_proj.weight", DType::BF16, {hidden_, inner_}, e_out, err) ||
        !require_tensor(fallback_st_, pfx + "mlp.fc1.weight", DType::BF16, {2LL * ffn_, hidden_}, e_fc1, err) ||
        !require_tensor(fallback_st_, pfx + "mlp.fc2.weight", DType::BF16, {hidden_, ffn_}, e_fc2, err) ||
        !require_tensor(fallback_st_, pfx + "after_proj.weight", DType::BF16, {hidden_, hidden_}, e_aw, err) ||
        !require_tensor(fallback_st_, pfx + "after_proj.bias", DType::BF16, {hidden_}, e_ab, err)) {
        return false;
    }

    if (!fallback_stage_.h2d_async(dst + block_layout_.qkv_off, e_qkv->host_ptr, block_layout_.qkv_bytes, stream) ||
        !fallback_stage_.h2d_async(dst + block_layout_.out_off, e_out->host_ptr, block_layout_.out_bytes, stream)) {
        set_err(err, "Fallback pinned H2D failed for ControlNet qkv/out");
        return false;
    }

    if (schema_.fc1_swiglu_swapped) {
        if (!fallback_stage_.h2d_async(dst + block_layout_.fc1_off, e_fc1->host_ptr, block_layout_.fc1_bytes, stream)) {
            set_err(err, "Fallback pinned H2D failed for ControlNet fc1");
            return false;
        }
    } else {
        const size_t half_bytes = block_layout_.fc1_bytes / 2ULL;
        const auto* src_fc1 = static_cast<const uint8_t*>(e_fc1->host_ptr);
        if (!fallback_stage_.h2d_async(dst + block_layout_.fc1_off, src_fc1 + half_bytes, half_bytes, stream) ||
            !fallback_stage_.h2d_async(dst + block_layout_.fc1_off + half_bytes, src_fc1, half_bytes, stream)) {
            set_err(err, "Fallback pinned H2D failed for swapped ControlNet fc1");
            return false;
        }
    }

    if (!fallback_stage_.h2d_async(dst + block_layout_.fc2_off, e_fc2->host_ptr, block_layout_.fc2_bytes, stream) ||
        !fallback_stage_.h2d_async(dst + block_layout_.after_w_off, e_aw->host_ptr, block_layout_.after_w_bytes, stream) ||
        !fallback_stage_.h2d_async(dst + block_layout_.after_b_off, e_ab->host_ptr, block_layout_.after_b_bytes, stream) ||
        !fallback_stage_.flush()) {
        set_err(err, "Fallback pinned H2D failed for ControlNet fc2/after_proj");
        return false;
    }
    return true;
}

bool H3ControlNetGpu::load_and_precompute_adaln(
    const std::string& safetensors_path,
    float strength,
    const H3TimestepSchedule& sched,
    std::span<const uint8_t> active_steps,
    const __hip_bfloat16* d_t_emb_all_bf16,
    int32_t M_all,
    const kernels::BlasLtContext& blas,
    hipStream_t compute_stream,
    std::string* err,
    int32_t rot_dim,
    float norm_eps,
    float qk_norm_eps)
{
    release();

    if (safetensors_path.empty()) {
        return true;
    }
    if (!validate_h3_fun_controlnet_union20(safetensors_path, schema_, err)) {
        return false;
    }

    // Short-circuit with 0 GPU/host allocations when strength == 0 or zero active steps.
    int32_t active_count = 0;
    const size_t n_steps = std::min(sched.step_maps.size(), active_steps.size());
    for (size_t s = 0; s < n_steps; ++s) {
        if (active_steps[s] != 0u) ++active_count;
    }
    if (strength == 0.0f || active_count == 0) {
        enabled_ = false;
        return true;
    }

    if (!d_t_emb_all_bf16 || M_all <= 0 || !blas.valid()) {
        set_err(err, "Invalid d_t_emb_all_bf16 / M_all / BlasLtContext in H3ControlNetGpu::load_and_precompute_adaln");
        return false;
    }

    // Collect unique base t_idx referenced across active steps only (e.g. 22 out of 52).
    std::set<int32_t> uniq_t;
    for (size_t s = 0; s < n_steps; ++s) {
        if (active_steps[s] == 0u) continue;
        const auto& sm = sched.step_maps[s];
        if (sm.idx_v >= 0) uniq_t.insert(sm.idx_v);
        if (sm.idx_a >= 0) uniq_t.insert(sm.idx_a);
        if (sm.idx_vcond >= 0) uniq_t.insert(sm.idx_vcond);
        if (sm.idx_acond >= 0) uniq_t.insert(sm.idx_acond);
    }
    if (uniq_t.empty()) {
        enabled_ = false;
        return true;
    }
    for (int32_t idx : uniq_t) {
        if (idx < 0 || idx >= M_all) {
            set_err(err, "Active timestep index out of range [0, M_all) in H3ControlNetGpu");
            return false;
        }
    }

    active_steps_.assign(active_steps.begin(), active_steps.end());
    active_base_t_indices_.assign(uniq_t.begin(), uniq_t.end());
    base_to_ctrl_t_idx_.assign(static_cast<size_t>(M_all), -1);
    for (size_t i = 0; i < active_base_t_indices_.size(); ++i) {
        base_to_ctrl_t_idx_[static_cast<size_t>(active_base_t_indices_[i])] = static_cast<int32_t>(i);
    }

    strength_ = strength;
    num_blocks_ = schema_.num_control_blocks;
    hidden_ = schema_.hidden_size;
    num_heads_ = schema_.num_attention_heads;
    head_dim_ = schema_.attention_head_dim;
    inner_ = num_heads_ * head_dim_;
    ffn_ = schema_.ffn_hidden_size;
    control_in_dim_ = schema_.control_in_dim;
    adaln_in_dim_ = schema_.adaln_in_dim;
    adaln_out_features_ = schema_.adaln_out_features;
    const int32_t denom = 6 * hidden_;
    if (hidden_ <= 0 || inner_ <= 0 || ffn_ <= 0 || control_in_dim_ <= 0 ||
        adaln_in_dim_ <= 0 || adaln_out_features_ <= 0 || (adaln_out_features_ % denom) != 0) {
        set_err(err, "Invalid Fun-ControlNet dimensions in schema");
        release();
        return false;
    }
    n_modalities_ = adaln_out_features_ / denom;
    rot_dim_ = rot_dim;
    norm_eps_ = norm_eps;
    qk_norm_eps_ = qk_norm_eps;
    M_all_ = M_all;
    M_ctrl_ = static_cast<int32_t>(active_base_t_indices_.size());
    block_layout_ = compute_block_packet_layout(hidden_, inner_, ffn_);

    stats_.active_step_count = active_count;
    stats_.unique_active_t_count = M_ctrl_;

    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) {
        release();
        return false;
    }

    // -------------------------------------------------------------------------
    // 1. Precompute active-step ControlNet AdaLN table (~40.6 MiB @ M_ctrl=22)
    //    Temporary ~496.3 MiB device buffer is freed BEFORE returning!
    // -------------------------------------------------------------------------
    const auto t_adaln0 = std::chrono::steady_clock::now();
    const size_t adaln_table_cap =
        H3AdalnTable::required_bytes(num_blocks_, M_ctrl_, n_modalities_, hidden_) + 4096ULL;
    if (!ctrl_adaln_arena_.init(adaln_table_cap) ||
        !ctrl_adaln_table_.allocate(ctrl_adaln_arena_, num_blocks_, M_ctrl_, n_modalities_, hidden_)) {
        set_err(err, "Failed allocating ctrl_adaln_arena_");
        release();
        return false;
    }
    stats_.adaln_table_bytes = ctrl_adaln_table_.total_bytes;

    {
        ScopedAdalnTemp tmp;
        const size_t w_bytes = static_cast<size_t>(adaln_out_features_) * static_cast<size_t>(adaln_in_dim_) * sizeof(__hip_bfloat16);
        const size_t b_bytes = static_cast<size_t>(adaln_out_features_) * sizeof(__hip_bfloat16);
        const size_t idx_bytes = align256(static_cast<size_t>(M_ctrl_) * sizeof(int32_t));
        const size_t t_bytes = align256(static_cast<size_t>(M_ctrl_) * static_cast<size_t>(adaln_in_dim_) * sizeof(__hip_bfloat16));
        const size_t raw_bytes = align256(static_cast<size_t>(M_ctrl_) * static_cast<size_t>(adaln_out_features_) * sizeof(__hip_bfloat16));
        const size_t tmp_dev_cap = align256(w_bytes) + align256(b_bytes) + idx_bytes + 2ULL * t_bytes + raw_bytes + 4096ULL;

        if (!tmp.stage.init(DoublePinnedStagingBuffer::kDefaultSlotBytes) ||
            !tmp.dev_arena.init(tmp_dev_cap)) {
            set_err(err, "Failed allocating temporary AdaLN precompute buffers (~496 MiB)");
            release();
            return false;
        }
        tmp.d_w = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(w_bytes, 256));
        tmp.d_b = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(b_bytes, 256));
        tmp.d_indices = static_cast<int32_t*>(tmp.dev_arena.alloc(idx_bytes, 256));
        tmp.d_t_gather = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(t_bytes, 256));
        tmp.d_t_silu = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(t_bytes, 256));
        tmp.d_adaln_raw = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(raw_bytes, 256));
        if (!tmp.d_w || !tmp.d_b || !tmp.d_indices || !tmp.d_t_gather || !tmp.d_t_silu || !tmp.d_adaln_raw) {
            set_err(err, "ScopedAdalnTemp arena allocation failed");
            release();
            return false;
        }

        if (!tmp.stage.h2d(tmp.d_indices, active_base_t_indices_.data(),
                           static_cast<size_t>(M_ctrl_) * sizeof(int32_t), compute_stream)) {
            set_err(err, "Pinned H2D failed for active_base_t_indices_");
            release();
            return false;
        }
        launch_ctrl_gather_rows_bf16(d_t_emb_all_bf16, tmp.d_indices, tmp.d_t_gather, M_ctrl_, adaln_in_dim_, compute_stream);
        launch_silu_bf16(tmp.d_t_gather, tmp.d_t_silu, static_cast<int64_t>(M_ctrl_) * adaln_in_dim_, compute_stream);

        const int32_t mod_rows = M_ctrl_ * n_modalities_;
        for (int32_t k = 0; k < num_blocks_; ++k) {
            const std::string pfx = "control_blocks." + std::to_string(k) + ".adaln_proj.linear.";
            const SafetensorEntry* ew = nullptr;
            const SafetensorEntry* eb = nullptr;
            if (!require_tensor(st, pfx + "weight", DType::BF16, {adaln_out_features_, adaln_in_dim_}, ew, err) ||
                !require_tensor(st, pfx + "bias", DType::BF16, {adaln_out_features_}, eb, err)) {
                release();
                return false;
            }
            if (!tmp.stage.h2d_async(tmp.d_w, ew->host_ptr, w_bytes, compute_stream) ||
                !tmp.stage.h2d_async(tmp.d_b, eb->host_ptr, b_bytes, compute_stream) ||
                !tmp.stage.flush()) {
                set_err(err, "Pinned H2D failed for ControlNet adaln_proj block " + std::to_string(k));
                release();
                return false;
            }
            if (!blas.linear_bf16(tmp.d_t_silu, tmp.d_w, tmp.d_b, tmp.d_adaln_raw,
                                  M_ctrl_, adaln_out_features_, adaln_in_dim_, compute_stream, err)) {
                release();
                return false;
            }
            const auto ptrs = ctrl_adaln_table_.layer_ptrs(k);
            launch_split_adaln_6_bf16(
                tmp.d_adaln_raw,
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                mod_rows, hidden_, compute_stream);
        }
        if (hipStreamSynchronize(compute_stream) != hipSuccess) {
            set_err(err, "hipStreamSynchronize failed after ControlNet AdaLN precompute");
            release();
            return false;
        }
    } // ScopedAdalnTemp frees temporary ~496.3 MiB VRAM + 64 MiB pinned staging here.

    const auto t_adaln1 = std::chrono::steady_clock::now();
    stats_.adaln_precomp_ms = std::chrono::duration<double, std::milli>(t_adaln1 - t_adaln0).count();

    // -------------------------------------------------------------------------
    // 2. Stage permanently resident weights (~59.39 MiB):
    //    control_proj_in.{w,b} F32, before_proj.{w,b} BF16, 10x {norm1,norm2,q_norm,k_norm} BF16
    // -------------------------------------------------------------------------
    const auto t_wt0 = std::chrono::steady_clock::now();
    const SafetensorEntry* e_proj_w = nullptr;
    const SafetensorEntry* e_proj_b = nullptr;
    const SafetensorEntry* e_bef_w = nullptr;
    const SafetensorEntry* e_bef_b = nullptr;
    if (!require_tensor(st, "control_proj_in.weight", DType::F32, {hidden_, control_in_dim_}, e_proj_w, err) ||
        !require_tensor(st, "control_proj_in.bias", DType::F32, {hidden_}, e_proj_b, err) ||
        !require_tensor(st, "control_blocks.0.before_proj.weight", DType::BF16, {hidden_, hidden_}, e_bef_w, err) ||
        !require_tensor(st, "control_blocks.0.before_proj.bias", DType::BF16, {hidden_}, e_bef_b, err)) {
        release();
        return false;
    }

    std::vector<const SafetensorEntry*> e_n1(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_n2(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_qn(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_kn(static_cast<size_t>(num_blocks_), nullptr);
    size_t resident_cap =
        align256(e_proj_w->nbytes()) + align256(e_proj_b->nbytes()) +
        align256(e_bef_w->nbytes()) + align256(e_bef_b->nbytes()) + 4096ULL;

    for (int32_t k = 0; k < num_blocks_; ++k) {
        const std::string pfx = "control_blocks." + std::to_string(k) + ".";
        if (!require_tensor(st, pfx + "norm1.weight", DType::BF16, {hidden_}, e_n1[static_cast<size_t>(k)], err) ||
            !require_tensor(st, pfx + "norm2.weight", DType::BF16, {hidden_}, e_n2[static_cast<size_t>(k)], err) ||
            !require_tensor(st, pfx + "attn.q_norm.weight", DType::BF16, {head_dim_}, e_qn[static_cast<size_t>(k)], err) ||
            !require_tensor(st, pfx + "attn.k_norm.weight", DType::BF16, {head_dim_}, e_kn[static_cast<size_t>(k)], err)) {
            release();
            return false;
        }
        resident_cap += align256(e_n1[static_cast<size_t>(k)]->nbytes()) +
                        align256(e_n2[static_cast<size_t>(k)]->nbytes()) +
                        align256(e_qn[static_cast<size_t>(k)]->nbytes()) +
                        align256(e_kn[static_cast<size_t>(k)]->nbytes());
    }

    if (!resident_arena_.init(resident_cap)) {
        set_err(err, "Failed allocating resident_arena_ for ControlNet");
        release();
        return false;
    }
    PinnedStagingBuffer res_stage;
    if (!res_stage.init(PinnedStagingBuffer::kDefaultChunkBytes)) {
        set_err(err, "Failed allocating PinnedStagingBuffer for ControlNet resident weights");
        release();
        return false;
    }

    auto upload_resident = [&](const SafetensorEntry* e, const void** out_ptr) -> bool {
        void* d = resident_arena_.alloc(e->nbytes(), 256);
        if (!d) return false;
        if (!res_stage.h2d(d, e->host_ptr, e->nbytes(), compute_stream)) return false;
        *out_ptr = d;
        return true;
    };

    const void* p_tmp = nullptr;
    if (!upload_resident(e_proj_w, &p_tmp)) { set_err(err, "Upload control_proj_in.weight failed"); release(); return false; }
    d_control_proj_in_w_ = static_cast<const float*>(p_tmp);
    if (!upload_resident(e_proj_b, &p_tmp)) { set_err(err, "Upload control_proj_in.bias failed"); release(); return false; }
    d_control_proj_in_b_ = static_cast<const float*>(p_tmp);
    if (!upload_resident(e_bef_w, &p_tmp)) { set_err(err, "Upload before_proj.weight failed"); release(); return false; }
    d_before_proj_w_ = static_cast<const __hip_bfloat16*>(p_tmp);
    if (!upload_resident(e_bef_b, &p_tmp)) { set_err(err, "Upload before_proj.bias failed"); release(); return false; }
    d_before_proj_b_ = static_cast<const __hip_bfloat16*>(p_tmp);

    resident_norms_.resize(static_cast<size_t>(num_blocks_));
    for (int32_t k = 0; k < num_blocks_; ++k) {
        auto& rn = resident_norms_[static_cast<size_t>(k)];
        if (!upload_resident(e_n1[static_cast<size_t>(k)], &p_tmp)) { set_err(err, "Upload norm1 failed"); release(); return false; }
        rn.norm1_w = static_cast<const __hip_bfloat16*>(p_tmp);
        if (!upload_resident(e_n2[static_cast<size_t>(k)], &p_tmp)) { set_err(err, "Upload norm2 failed"); release(); return false; }
        rn.norm2_w = static_cast<const __hip_bfloat16*>(p_tmp);
        if (!upload_resident(e_qn[static_cast<size_t>(k)], &p_tmp)) { set_err(err, "Upload q_norm failed"); release(); return false; }
        rn.q_norm_w = static_cast<const __hip_bfloat16*>(p_tmp);
        if (!upload_resident(e_kn[static_cast<size_t>(k)], &p_tmp)) { set_err(err, "Upload k_norm failed"); release(); return false; }
        rn.k_norm_w = static_cast<const __hip_bfloat16*>(p_tmp);
    }
    res_stage.release();
    stats_.resident_weight_bytes = resident_arena_.used();

    // -------------------------------------------------------------------------
    // 3. Allocate 2 x 790.14 MiB device BF16 block slots & stage 10 blocks
    //    into pinned host RAM (with automatic DoublePinnedStagingBuffer fallback
    //    if host MemAvailable < 12 GiB).
    // -------------------------------------------------------------------------
    const size_t slot_cap = 2ULL * align256(block_layout_.total_bytes) + 4096ULL;
    if (!slot_arena_.init(slot_cap)) {
        set_err(err, "Failed allocating 2-slot ControlNet BF16 device arena (~1.54 GiB)");
        release();
        return false;
    }
    d_slot_[0] = static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
    d_slot_[1] = static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
    if (!d_slot_[0] || !d_slot_[1]) {
        set_err(err, "ControlNet slot_arena_ alloc failed");
        release();
        return false;
    }
    stats_.slot_vram_bytes = slot_arena_.used();

    const size_t total_host_bytes = static_cast<size_t>(num_blocks_) * block_layout_.total_bytes;
    const size_t mem_avail = query_host_mem_available_bytes();
    constexpr size_t kMinHostFreeForPinnedBytes = 12ULL << 30; // 12 GiB
    const bool try_full_pinned =
        (mem_avail == 0 || (mem_avail >= kMinHostFreeForPinnedBytes && mem_avail >= total_host_bytes + (4ULL << 30)));

    pinned_blocks_mode_ = false;
    if (try_full_pinned) {
        void* ptr = nullptr;
        if (hipHostMalloc(&ptr, total_host_bytes, hipHostMallocDefault) == hipSuccess && ptr != nullptr) {
            h_blocks_pinned_ = static_cast<uint8_t*>(ptr);
            h_blocks_pinned_bytes_ = total_host_bytes;
            pinned_blocks_mode_ = true;
        }
    }

    if (pinned_blocks_mode_) {
        const int copy_threads = 6;
        for (int32_t k = 0; k < num_blocks_; ++k) {
            uint8_t* dst_pkt = h_blocks_pinned_ + static_cast<size_t>(k) * block_layout_.total_bytes;
            if (!pack_block_host_packet(
                    st, k, hidden_, inner_, ffn_, schema_.fc1_swiglu_swapped,
                    block_layout_, dst_pkt, copy_threads, err)) {
                release();
                return false;
            }
        }
        stats_.pinned_host_bytes = h_blocks_pinned_bytes_;
        stats_.pinned_blocks_mode = true;
    } else {
        // Clean fallback: keep mmap open + chunked DoublePinnedStagingBuffer (NEVER hipMemcpyAsync on pageable mmap!).
        if (!fallback_st_.open(safetensors_path, err) ||
            !fallback_stage_.init(DoublePinnedStagingBuffer::kDefaultSlotBytes)) {
            set_err(err, "Failed initializing ControlNet fallback staging buffer");
            release();
            return false;
        }
        stats_.pinned_host_bytes = 2ULL * fallback_stage_.slot_capacity();
        stats_.pinned_blocks_mode = false;
    }

    // -------------------------------------------------------------------------
    // 4. Create non-blocking ctrl_dma_stream_ + cross-stream HIP events
    // -------------------------------------------------------------------------
    if (hipStreamCreateWithFlags(&ctrl_dma_stream_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&dma_fork_ev_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_ready_ev_[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_ready_ev_[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_done_ev_[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_done_ev_[1], hipEventDisableTiming) != hipSuccess) {
        set_err(err, "Failed creating ControlNet async DMA stream or events");
        release();
        return false;
    }

    const auto t_wt1 = std::chrono::steady_clock::now();
    stats_.weight_stage_ms = std::chrono::duration<double, std::milli>(t_wt1 - t_wt0).count();

    enabled_ = true;
    return true;
}

bool H3ControlNetGpu::init_control_embed(
    const kernels::BlasLtContext& blas,
    const float* control_latent_host_f32,
    int32_t c_ctrl,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_) return true;
    if (!blas.valid() || !control_latent_host_f32 || (c_ctrl != 24 && c_ctrl != 49) ||
        t_lat <= 0 || h_lat <= 0 || w_lat <= 0) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::init_control_embed (expected C_ctrl in {24, 49})");
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    constexpr int32_t kPt = 1;
    constexpr int32_t kPh = 2;
    constexpr int32_t kPw = 2;
    const int32_t t_pad = ((t_lat + kPt - 1) / kPt) * kPt;
    const int32_t h_pad = ((h_lat + kPh - 1) / kPh) * kPh;
    const int32_t w_pad = ((w_lat + kPw - 1) / kPw) * kPw;
    const int32_t n_vid = (t_pad / kPt) * (h_pad / kPh) * (w_pad / kPw);
    if (n_vid <= 0) {
        set_err(err, "Invalid video token count in init_control_embed");
        return false;
    }

    const size_t embed_bytes = static_cast<size_t>(n_vid) * static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);
    const size_t zbias_bytes = static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);
    if (!embed_arena_.init(align256(embed_bytes) + align256(zbias_bytes) + 4096ULL)) {
        set_err(err, "Failed allocating embed_arena_ for d_ctrl_embed_");
        return false;
    }
    d_ctrl_embed_ = static_cast<__hip_bfloat16*>(embed_arena_.alloc(embed_bytes, 256));
    d_ctrl_zero_bias_ = static_cast<__hip_bfloat16*>(embed_arena_.alloc(zbias_bytes, 256));
    if (!d_ctrl_embed_ || !d_ctrl_zero_bias_) {
        set_err(err, "embed_arena_ alloc failed");
        return false;
    }

    {
        ScopedEmbedTemp tmp;
        const size_t lat_bytes = static_cast<size_t>(c_ctrl) * static_cast<size_t>(t_lat) *
                                 static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat) * sizeof(float);
        const size_t patch_bytes = static_cast<size_t>(n_vid) * static_cast<size_t>(control_in_dim_) * sizeof(float);
        const int32_t proj_chunk = std::min<int32_t>(n_vid, 4096);
        const size_t proj_bytes = static_cast<size_t>(proj_chunk) * static_cast<size_t>(hidden_) * sizeof(float);

        const size_t stage_bytes = std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes,
                                                    std::max<size_t>(lat_bytes, 64ULL << 10));
        if (!tmp.stage.init(stage_bytes) ||
            !tmp.dev_arena.init(align256(lat_bytes) + align256(patch_bytes) + align256(proj_bytes) + 4096ULL)) {
            set_err(err, "Failed allocating temporary stem buffers in init_control_embed");
            return false;
        }
        tmp.d_ctrl_lat = static_cast<float*>(tmp.dev_arena.alloc(lat_bytes, 256));
        tmp.d_patches = static_cast<float*>(tmp.dev_arena.alloc(patch_bytes, 256));
        tmp.d_proj_chunk = static_cast<float*>(tmp.dev_arena.alloc(proj_bytes, 256));
        if (!tmp.d_ctrl_lat || !tmp.d_patches || !tmp.d_proj_chunk) {
            set_err(err, "ScopedEmbedTemp alloc failed");
            return false;
        }

        if (!tmp.stage.h2d(tmp.d_ctrl_lat, control_latent_host_f32, lat_bytes, compute_stream)) {
            set_err(err, "Pinned H2D failed for control_latent");
            return false;
        }
        launch_patchify_control_latent_f32(
            tmp.d_ctrl_lat, tmp.d_patches,
            c_ctrl, t_lat, h_lat, w_lat, h_pad, w_pad,
            kPt, kPh, kPw, control_in_dim_, compute_stream);

        for (int32_t r0 = 0; r0 < n_vid; r0 += proj_chunk) {
            const int32_t c_len = std::min(proj_chunk, n_vid - r0);
            if (!blas.linear_f32(
                    tmp.d_patches + static_cast<int64_t>(r0) * control_in_dim_,
                    d_control_proj_in_w_, d_control_proj_in_b_, tmp.d_proj_chunk,
                    c_len, hidden_, control_in_dim_, compute_stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                tmp.d_proj_chunk,
                d_ctrl_embed_ + static_cast<int64_t>(r0) * hidden_,
                static_cast<int64_t>(c_len) * hidden_,
                compute_stream);
        }
        launch_f32_to_bf16(d_control_proj_in_b_, d_ctrl_zero_bias_, hidden_, compute_stream);

        if (hipStreamSynchronize(compute_stream) != hipSuccess) {
            set_err(err, "hipStreamSynchronize failed in init_control_embed");
            return false;
        }
    } // Temporary control_latent + patch + FP32 projection buffers freed immediately.

    n_vid_tokens_ = n_vid;
    embed_ready_ = true;
    stats_.embed_vram_bytes = embed_arena_.used();
    const auto t1 = std::chrono::steady_clock::now();
    stats_.embed_precomp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool H3ControlNetGpu::preload_block0(hipStream_t compute_stream, std::string* err) {
    if (!enabled_) return true;
    if (dma_forked_in_step_) {
        if (!join_dma_on_compute_stream(compute_stream, err)) return false;
    }
    if (pinned_blocks_mode_) {
        if (hipMemcpyAsync(d_slot_[0], pinned_block_ptr(0), block_layout_.total_bytes,
                           hipMemcpyHostToDevice, ctrl_dma_stream_) != hipSuccess ||
            hipStreamSynchronize(ctrl_dma_stream_) != hipSuccess) {
            set_err(err, "Failed preloading control_blocks[0] into slot[0]");
            return false;
        }
    } else {
        if (!stage_block_to_slot_fallback(0, 0, ctrl_dma_stream_, err) ||
            hipStreamSynchronize(ctrl_dma_stream_) != hipSuccess) {
            return false;
        }
    }
    block0_preloaded_ = true;
    dma_forked_in_step_ = false;
    last_prefetched_slot_ = 0;
    return true;
}

bool H3ControlNetGpu::init_branch(
    H3ControlNetBranchState& branch,
    int32_t seq_len,
    std::span<const H3SegmentDesc> segments,
    int32_t num_mod_segments,
    hipStream_t compute_stream,
    std::string* err)
{
    branch.release();
    if (!enabled_) return true;
    if (seq_len <= 0 || segments.empty() || num_mod_segments <= 0) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::init_branch");
        return false;
    }

    std::vector<uint8_t> h_non_audio_mask(static_cast<size_t>(seq_len), 1u);
    std::vector<uint8_t> h_row_kind(static_cast<size_t>(seq_len), 0u);
    bool has_video = false;
    int32_t expected_start = 0;

    for (const auto& s : segments) {
        if (s.start != expected_start || s.stop < s.start || s.stop > seq_len) {
            set_err(err, "Segments must cover [0, seq_len) contiguously in H3ControlNetGpu::init_branch");
            return false;
        }
        expected_start = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        const size_t len = static_cast<size_t>(s.stop - s.start);
        if (kind == H3SegmentKind::RefAudio || kind == H3SegmentKind::Audio) {
            // ComfyUI nodes_minimax_h3.py:559: zero cond_audio, ref_audio, and target audio skip rows.
            std::fill_n(h_non_audio_mask.data() + s.start, len, uint8_t{0});
            std::fill_n(h_row_kind.data() + s.start, len, uint8_t{0});
        } else if (kind == H3SegmentKind::CondVideo) {
            // ComfyUI controlnet.py:63-68: cond/ref_img rows get BF16(control_proj_in.bias).
            std::fill_n(h_non_audio_mask.data() + s.start, len, uint8_t{1});
            std::fill_n(h_row_kind.data() + s.start, len, uint8_t{1});
            if (s.stop > s.start) {
                branch.zero_cond_img_spans.push_back(H3ControlNetRowSpan{s.start, s.stop});
            }
        } else if (kind == H3SegmentKind::Video) {
            if (has_video) {
                set_err(err, "Multiple target Video segments in H3ControlNetGpu::init_branch");
                return false;
            }
            has_video = true;
            branch.video_start = s.start;
            branch.video_stop = s.stop;
            std::fill_n(h_non_audio_mask.data() + s.start, len, uint8_t{1});
            std::fill_n(h_row_kind.data() + s.start, len, uint8_t{2});
        } else {
            // Text: non_audio_mask = 1, copy pristine h_in.
            std::fill_n(h_non_audio_mask.data() + s.start, len, uint8_t{1});
            std::fill_n(h_row_kind.data() + s.start, len, uint8_t{0});
        }
    }
    if (expected_start != seq_len || !has_video) {
        set_err(err, "Segments incomplete or missing target Video segment in H3ControlNetGpu::init_branch");
        return false;
    }
    if (embed_ready_ && (branch.video_stop - branch.video_start) != n_vid_tokens_) {
        set_err(err, "ControlNet video segment length mismatch against d_ctrl_embed_ token count");
        return false;
    }

    const size_t stream_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);
    const size_t mask_bytes = static_cast<size_t>(seq_len) * sizeof(uint8_t);
    const size_t seg_bytes = static_cast<size_t>(num_mod_segments) * sizeof(ModSegment);
    const size_t cap = align256(stream_bytes) + 2ULL * align256(mask_bytes) + align256(seg_bytes) + 4096ULL;

    if (!branch.arena.init(cap)) {
        set_err(err, "Failed allocating H3ControlNetBranchState device arena");
        branch.release();
        return false;
    }
    branch.d_ctrl_stream = static_cast<__hip_bfloat16*>(branch.arena.alloc(stream_bytes, 256));
    branch.d_non_audio_mask = static_cast<uint8_t*>(branch.arena.alloc(mask_bytes, 256));
    branch.d_row_kind = static_cast<uint8_t*>(branch.arena.alloc(mask_bytes, 256));
    branch.d_mod_segments = static_cast<ModSegment*>(branch.arena.alloc(seg_bytes, 256));
    if (!branch.d_ctrl_stream || !branch.d_non_audio_mask || !branch.d_row_kind || !branch.d_mod_segments) {
        set_err(err, "Branch arena sub-allocation failed");
        branch.release();
        return false;
    }

    void* h_seg = nullptr;
    const size_t h_seg_ring_bytes = std::max<size_t>(H3ControlNetBranchState::kModSegRingSlots * seg_bytes, 256ULL);
    if (hipHostMalloc(&h_seg, h_seg_ring_bytes, hipHostMallocDefault) != hipSuccess || !h_seg) {
        set_err(err, "hipHostMalloc failed for branch h_mod_segments_pinned");
        branch.release();
        return false;
    }
    branch.h_mod_segments_pinned = static_cast<ModSegment*>(h_seg);
    branch.mod_seg_ring_cursor = 0;
    for (size_t i = 0; i < H3ControlNetBranchState::kModSegRingSlots; ++i) {
        branch.mod_seg_ring_in_flight[i] = false;
        if (hipEventCreateWithFlags(&branch.mod_seg_ring_events[i], hipEventDisableTiming) != hipSuccess) {
            set_err(err, "hipEventCreateWithFlags failed for branch mod_seg ring");
            branch.release();
            return false;
        }
    }

    PinnedStagingBuffer stage;
    if (!stage.init(std::max<size_t>(mask_bytes, 64ULL << 10)) ||
        !stage.h2d(branch.d_non_audio_mask, h_non_audio_mask.data(), mask_bytes, compute_stream) ||
        !stage.h2d(branch.d_row_kind, h_row_kind.data(), mask_bytes, compute_stream)) {
        set_err(err, "Pinned H2D failed uploading ControlNet branch masks");
        branch.release();
        return false;
    }

    branch.seq_len = seq_len;
    branch.num_mod_segments = num_mod_segments;
    branch.ready = true;

    if (!block0_preloaded_) {
        if (!preload_block0(compute_stream, err)) {
            branch.release();
            return false;
        }
    }
    return true;
}

bool H3ControlNetGpu::init_branch(
    bool is_uncond,
    int32_t seq_len,
    std::span<const H3SegmentDesc> segments,
    int32_t num_mod_segments,
    const kernels::BlasLtContext* blas_opt,
    const float* control_latent_host_f32_opt,
    int32_t c_ctrl,
    int32_t t_lat,
    int32_t h_lat,
    int32_t w_lat,
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_) return true;
    if (!embed_ready_ && control_latent_host_f32_opt != nullptr) {
        if (!blas_opt || !init_control_embed(*blas_opt, control_latent_host_f32_opt,
                                             c_ctrl, t_lat, h_lat, w_lat, compute_stream, err)) {
            return false;
        }
    }
    return init_branch(branch(is_uncond), seq_len, segments, num_mod_segments, compute_stream, err);
}

bool H3ControlNetGpu::prepare_step_segments(
    H3ControlNetBranchState& branch,
    const ModSegment* base_mod_segments_host,
    int32_t num_segments,
    hipStream_t compute_stream,
    std::string* err) const
{
    if (!enabled_) return true;
    if (!branch.ready || !base_mod_segments_host || num_segments <= 0 || num_segments > branch.num_mod_segments) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::prepare_step_segments");
        return false;
    }
    const size_t ring_slot = branch.mod_seg_ring_cursor % H3ControlNetBranchState::kModSegRingSlots;
    branch.mod_seg_ring_cursor++;
    if (branch.mod_seg_ring_in_flight[ring_slot] && branch.mod_seg_ring_events[ring_slot] != nullptr) {
        (void)hipEventSynchronize(branch.mod_seg_ring_events[ring_slot]);
        branch.mod_seg_ring_in_flight[ring_slot] = false;
    }
    ModSegment* h_seg_slot = branch.h_mod_segments_pinned + ring_slot * static_cast<size_t>(branch.num_mod_segments);
    for (int32_t i = 0; i < num_segments; ++i) {
        const ModSegment& src = base_mod_segments_host[i];
        if (src.mod_row < 0) {
            h_seg_slot[i] = src;
            continue;
        }
        const int32_t base_t = src.mod_row / n_modalities_;
        const int32_t tag = src.mod_row % n_modalities_;
        if (base_t < 0 || base_t >= M_all_) {
            set_err(err, "Base mod_row t_idx out of range in prepare_step_segments");
            return false;
        }
        const int32_t ctrl_t = base_to_ctrl_t_idx_[static_cast<size_t>(base_t)];
        if (ctrl_t < 0) {
            set_err(err, "prepare_step_segments called with inactive timestep index " + std::to_string(base_t));
            return false;
        }
        h_seg_slot[i] = ModSegment{src.start, src.stop, ctrl_t * n_modalities_ + tag};
    }
    if (hipMemcpyAsync(branch.d_mod_segments, h_seg_slot,
                       static_cast<size_t>(num_segments) * sizeof(ModSegment),
                       hipMemcpyHostToDevice, compute_stream) != hipSuccess) {
        set_err(err, "hipMemcpyAsync failed uploading ControlNet ModSegments");
        return false;
    }
    if (branch.mod_seg_ring_events[ring_slot] != nullptr) {
        (void)hipEventRecord(branch.mod_seg_ring_events[ring_slot], compute_stream);
        branch.mod_seg_ring_in_flight[ring_slot] = true;
    }
    return true;
}

bool H3ControlNetGpu::prepare_step_segments(
    bool is_uncond,
    const ModSegment* base_mod_segments_host,
    int32_t num_segments,
    hipStream_t compute_stream,
    std::string* err)
{
    return prepare_step_segments(branch(is_uncond), base_mod_segments_host, num_segments, compute_stream, err);
}

bool H3ControlNetGpu::before_block0(
    H3ControlNetBranchState& branch,
    const __hip_bfloat16* d_h_work,
    const H3BlockWorkspace& shared_block_ws,
    const kernels::BlasLtContext& blas,
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_) return true;
    if (!branch.ready || !embed_ready_ || !d_h_work || !blas.valid()) {
        set_err(err, "H3ControlNetGpu::before_block0 called before init_control_embed/init_branch");
        return false;
    }
    if (dma_forked_in_step_) {
        if (!join_dma_on_compute_stream(compute_stream, err)) return false;
    }

    const int32_t S = branch.seq_len;
    if (S <= 0 || S > shared_block_ws.max_s) {
        set_err(err, "Branch seq_len exceeds shared_block_ws.max_s in before_block0");
        return false;
    }

    // Build c_init in shared_block_ws without allocating a separate pristine_stream buffer:
    //   text/audio -> d_h_work, cond/ref_img -> d_ctrl_zero_bias_, video -> d_ctrl_embed_.
    // Then branch.d_ctrl_stream = BF16(before_proj(c_init)) + d_h_work.
    if (!shared_block_ws.chunked_attn) {
        __hip_bfloat16* d_c_init = shared_block_ws.qkv_bf16;
        launch_ctrl_scatter_init_stream_bf16(
            d_h_work, d_ctrl_embed_, d_ctrl_zero_bias_, branch.d_row_kind,
            d_c_init, S, hidden_, /*row_offset=*/0, branch.video_start, compute_stream);
        if (!blas.linear_bf16(d_c_init, d_before_proj_w_, d_before_proj_b_,
                              branch.d_ctrl_stream, S, hidden_, hidden_, compute_stream, err)) {
            return false;
        }
    } else {
        const int32_t chunk = std::min(shared_block_ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows);
        __hip_bfloat16* d_c_init = shared_block_ws.proj_out_bf16;
        for (int32_t r0 = 0; r0 < S; r0 += chunk) {
            const int32_t c_len = std::min(chunk, S - r0);
            launch_ctrl_scatter_init_stream_bf16(
                d_h_work, d_ctrl_embed_, d_ctrl_zero_bias_, branch.d_row_kind,
                d_c_init, c_len, hidden_, r0, branch.video_start, compute_stream);
            if (!blas.linear_bf16(d_c_init, d_before_proj_w_, d_before_proj_b_,
                                  branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_,
                                  c_len, hidden_, hidden_, compute_stream, err)) {
                return false;
            }
        }
    }
    launch_add_inplace_bf16(
        branch.d_ctrl_stream, d_h_work, static_cast<int64_t>(S) * hidden_, compute_stream);
    return true;
}

bool H3ControlNetGpu::before_block0(
    bool is_uncond,
    const __hip_bfloat16* d_h_work,
    const H3BlockWorkspace& shared_block_ws,
    const kernels::BlasLtContext& blas,
    hipStream_t compute_stream,
    std::string* err)
{
    return before_block0(branch(is_uncond), d_h_work, shared_block_ws, blas, compute_stream, err);
}

bool H3ControlNetGpu::forward_block_body_standard(
    int32_t ctrl_idx,
    const StreamedBlockView& bw,
    H3ControlNetBranchState& branch,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& ws,
    const kernels::BlasLtContext& blas,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    hipStream_t compute_stream,
    std::string* err) const
{
    const int32_t S = branch.seq_len;
    const auto& norms = resident_norms_[static_cast<size_t>(ctrl_idx)];
    const auto adaln = ctrl_adaln_table_.layer_ptrs(ctrl_idx);

    // 1. Norm1 + Segmented AdaLN Modulation -> ws.attn_out_bf16 (slab1), QKV GEMM -> ws.qkv_bf16 (slab0)
    launch_ctrl_rmsnorm_mod_bf16(
        branch.d_ctrl_stream, norms.norm1_w, adaln[0], adaln[1],
        branch.d_mod_segments, branch.num_mod_segments,
        ws.attn_out_bf16, S, hidden_, norm_eps_, /*row_offset=*/0, compute_stream);
    if (!blas.linear_bf16(ws.attn_out_bf16, bw.qkv_w, nullptr, ws.qkv_bf16,
                          S, 3 * inner_, hidden_, compute_stream, err)) {
        return false;
    }

    // 2. Per-head QK RMSNorm + 3-axis Split-Half RoPE in-place on ws.qkv_bf16
    kernels::launch_qk_rmsnorm_rope_split_half_inplace(
        ws.qkv_bf16, norms.q_norm_w, norms.k_norm_w, d_cos, d_sin,
        S, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);

    // 3. Native gfx1201 Wave32 WMMA Attention (Dense or Spark) -> ws.attn_out_bf16 (slab1)
    const kernels::AttnQKVDesc qkv_desc{
        ws.qkv_bf16,
        ws.qkv_bf16 + inner_,
        ws.qkv_bf16 + 2 * inner_,
        3 * static_cast<int64_t>(inner_)
    };
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    if (use_spark) {
        kernels::launch_attn_spark_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, num_heads_, head_dim_, attn_scale, spark_topk,
            spark_sink_kv0, spark_sink_kv1, /*include_tail=*/true, compute_stream, /*q_row_start=*/0);
    } else {
        kernels::launch_attn_dense_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, num_heads_, head_dim_, attn_scale, compute_stream, /*q_row_start=*/0);
    }

    // 4. Out Projection -> ws.proj_out_bf16 (slab0) + Segmented Gated Residual 1
    if (!blas.linear_bf16(ws.attn_out_bf16, bw.out_w, nullptr, ws.proj_out_bf16,
                          S, hidden_, inner_, compute_stream, err)) {
        return false;
    }
    kernels::launch_segmented_gated_residual_inplace(
        branch.d_ctrl_stream, ws.proj_out_bf16, adaln[2],
        branch.d_mod_segments, branch.num_mod_segments,
        S, hidden_, compute_stream, /*row_offset=*/0);

    // 5. BF16 SwiGLU MLP reusing slab0 (fc1/proj_out) & slab1 (attn_out/swiglu_mid) with 0 extra VRAM.
    //    slab1 holds [ws.max_s, max(inner, hidden)] BF16 -> fits (ws.max_s * max(inner, hidden) / ffn) SwiGLU rows.
    const int32_t base_chunk = (ws.mlp_chunk_tokens > 0 && ws.mlp_chunk_tokens < S) ? ws.mlp_chunk_tokens : S;
    const int64_t slab1_ffn_rows =
        (static_cast<int64_t>(ws.max_s) * std::max(inner_, hidden_)) / static_cast<int64_t>(ffn_);
    const bool use_slab1_swiglu = (slab1_ffn_rows >= 1);
    const int32_t mlp_chunk = use_slab1_swiglu
        ? std::min<int32_t>(base_chunk, static_cast<int32_t>(std::min<int64_t>(slab1_ffn_rows, S)))
        : std::min<int32_t>(base_chunk, 64); // act_q_i8 holds >= 128*ffn bytes = 64*ffn BF16 elems
    __hip_bfloat16* swiglu_buf = use_slab1_swiglu
        ? ws.attn_out_bf16
        : reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8);

    for (int32_t r0 = 0; r0 < S; r0 += mlp_chunk) {
        const int32_t c_len = std::min(mlp_chunk, S - r0);
        __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;

        launch_ctrl_rmsnorm_mod_bf16(
            x_chunk, norms.norm2_w, adaln[3], adaln[4],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.attn_out_bf16, c_len, hidden_, norm_eps_, r0, compute_stream);
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.fc1_w, nullptr, ws.fc1_bf16,
                              c_len, 2 * ffn_, hidden_, compute_stream, err)) {
            return false;
        }
        launch_swiglu_bf16(ws.fc1_bf16, swiglu_buf, c_len, ffn_, compute_stream);
        if (!blas.linear_bf16(swiglu_buf, bw.fc2_w, nullptr, ws.proj_out_bf16,
                              c_len, hidden_, ffn_, compute_stream, err)) {
            return false;
        }
        kernels::launch_segmented_gated_residual_inplace(
            x_chunk, ws.proj_out_bf16, adaln[5],
            branch.d_mod_segments, branch.num_mod_segments,
            c_len, hidden_, compute_stream, r0);
    }
    return true;
}

bool H3ControlNetGpu::forward_block_body_chunked(
    int32_t ctrl_idx,
    const StreamedBlockView& bw,
    H3ControlNetBranchState& branch,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& ws,
    const kernels::BlasLtContext& blas,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    hipStream_t compute_stream,
    std::string* err) const
{
    const int32_t S = branch.seq_len;
    const int32_t half_rot = rot_dim_ / 2;
    const int32_t attn_chunk = std::min(ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows);
    const int32_t n_chunks = (S + attn_chunk - 1) / attn_chunk;
    if (n_chunks <= 0 || n_chunks > 128) {
        set_err(err, "Invalid chunk count in H3ControlNetGpu::forward_block_body_chunked");
        return false;
    }
    const int32_t slots_per_chunk = std::max<int32_t>(1, 128 / n_chunks);
    const int64_t qkv_stride = 3 * static_cast<int64_t>(inner_);
    const size_t qkv_bytes = align256(static_cast<size_t>(attn_chunk) * 3ULL * static_cast<size_t>(inner_) * sizeof(__hip_bfloat16));
    void* kv_workspace = ws.attn_workspace;
    void* q_workspace = reinterpret_cast<uint8_t*>(ws.qkv_bf16) + qkv_bytes;

    const auto& norms = resident_norms_[static_cast<size_t>(ctrl_idx)];
    const auto adaln = ctrl_adaln_table_.layer_ptrs(ctrl_idx);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    // KV Pass 1: chunked global K-mean & V-max statistics across [0, S)
    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        const int32_t r0 = ci * attn_chunk;
        const int32_t c_len = std::min(attn_chunk, S - r0);
        const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
        const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

        launch_ctrl_rmsnorm_mod_bf16(
            x_chunk, norms.norm1_w, adaln[0], adaln[1],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.attn_out_bf16, c_len, hidden_, norm_eps_, r0, compute_stream);
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.qkv_w, nullptr, ws.qkv_bf16,
                              c_len, 3 * inner_, hidden_, compute_stream, err)) {
            return false;
        }
        kernels::launch_single_rmsnorm_rope_split_half_inplace(
            ws.qkv_bf16 + inner_, qkv_stride, norms.k_norm_w, cos_chunk, sin_chunk,
            c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
        kernels::launch_attn_kv_stats_chunk(
            ws.qkv_bf16 + inner_, ws.qkv_bf16 + 2 * inner_, qkv_stride,
            kv_workspace, c_len, num_heads_, head_dim_,
            ci * slots_per_chunk, slots_per_chunk, compute_stream);
    }
    kernels::launch_attn_kv_reduce_stats(
        kv_workspace, S, num_heads_, head_dim_, n_chunks * slots_per_chunk, compute_stream);

    // KV Pass 2: chunked K INT8 + V FP8 quantize & optional Spark block stats
    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        const int32_t r0 = ci * attn_chunk;
        const int32_t c_len = std::min(attn_chunk, S - r0);
        const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
        const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

        launch_ctrl_rmsnorm_mod_bf16(
            x_chunk, norms.norm1_w, adaln[0], adaln[1],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.attn_out_bf16, c_len, hidden_, norm_eps_, r0, compute_stream);
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.qkv_w, nullptr, ws.qkv_bf16,
                              c_len, 3 * inner_, hidden_, compute_stream, err)) {
            return false;
        }
        kernels::launch_single_rmsnorm_rope_split_half_inplace(
            ws.qkv_bf16 + inner_, qkv_stride, norms.k_norm_w, cos_chunk, sin_chunk,
            c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
        kernels::launch_attn_preprocess_kv_chunk(
            ws.qkv_bf16 + inner_, ws.qkv_bf16 + 2 * inner_, qkv_stride,
            kv_workspace, c_len, S, num_heads_, head_dim_,
            r0, /*write_block_stats=*/use_spark, compute_stream);
    }

    // Q + Attention + OutProj + Gated Residual 1 (writes OutProj into ws.qkv_bf16 to preserve kv_workspace!)
    for (int32_t r0 = 0; r0 < S; r0 += attn_chunk) {
        const int32_t c_len = std::min(attn_chunk, S - r0);
        __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
        const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

        launch_ctrl_rmsnorm_mod_bf16(
            x_chunk, norms.norm1_w, adaln[0], adaln[1],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.attn_out_bf16, c_len, hidden_, norm_eps_, r0, compute_stream);
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.qkv_w, nullptr, ws.qkv_bf16,
                              c_len, 3 * inner_, hidden_, compute_stream, err)) {
            return false;
        }
        kernels::launch_single_rmsnorm_rope_split_half_inplace(
            ws.qkv_bf16, qkv_stride, norms.q_norm_w, cos_chunk, sin_chunk,
            c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
        if (use_spark) {
            kernels::launch_attn_spark_wmma_qchunk(
                ws.qkv_bf16, qkv_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                c_len, S, num_heads_, head_dim_, attn_scale, spark_topk,
                spark_sink_kv0, spark_sink_kv1, /*include_tail=*/true,
                /*qb_diag_offset=*/r0 / 64, compute_stream);
        } else {
            kernels::launch_attn_dense_wmma_qchunk(
                ws.qkv_bf16, qkv_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                c_len, S, num_heads_, head_dim_, attn_scale, compute_stream);
        }
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.out_w, nullptr, ws.qkv_bf16,
                              c_len, hidden_, inner_, compute_stream, err)) {
            return false;
        }
        kernels::launch_segmented_gated_residual_inplace(
            x_chunk, ws.qkv_bf16, adaln[2],
            branch.d_mod_segments, branch.num_mod_segments,
            c_len, hidden_, compute_stream, r0);
    }

    // Chunked MLP (kv_workspace is no longer live -> full slab0 & slab1 available)
    const int32_t base_chunk = (ws.mlp_chunk_tokens > 0 && ws.mlp_chunk_tokens < attn_chunk)
                                   ? ws.mlp_chunk_tokens
                                   : attn_chunk;
    const int64_t slab1_ffn_rows =
        (static_cast<int64_t>(attn_chunk) * std::max(inner_, hidden_)) / static_cast<int64_t>(ffn_);
    const bool use_slab1_swiglu = (slab1_ffn_rows >= 1);
    const int32_t mlp_chunk = use_slab1_swiglu
        ? std::min<int32_t>(base_chunk, static_cast<int32_t>(std::min<int64_t>(slab1_ffn_rows, S)))
        : std::min<int32_t>(base_chunk, 64);
    __hip_bfloat16* swiglu_buf = use_slab1_swiglu
        ? ws.attn_out_bf16
        : reinterpret_cast<__hip_bfloat16*>(ws.act_q_i8);

    for (int32_t r0 = 0; r0 < S; r0 += mlp_chunk) {
        const int32_t c_len = std::min(mlp_chunk, S - r0);
        __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;

        launch_ctrl_rmsnorm_mod_bf16(
            x_chunk, norms.norm2_w, adaln[3], adaln[4],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.attn_out_bf16, c_len, hidden_, norm_eps_, r0, compute_stream);
        if (!blas.linear_bf16(ws.attn_out_bf16, bw.fc1_w, nullptr, ws.fc1_bf16,
                              c_len, 2 * ffn_, hidden_, compute_stream, err)) {
            return false;
        }
        launch_swiglu_bf16(ws.fc1_bf16, swiglu_buf, c_len, ffn_, compute_stream);
        if (!blas.linear_bf16(swiglu_buf, bw.fc2_w, nullptr, ws.proj_out_bf16,
                              c_len, hidden_, ffn_, compute_stream, err)) {
            return false;
        }
        kernels::launch_segmented_gated_residual_inplace(
            x_chunk, ws.proj_out_bf16, adaln[5],
            branch.d_mod_segments, branch.num_mod_segments,
            c_len, hidden_, compute_stream, r0);
    }
    return true;
}

bool H3ControlNetGpu::after_block(
    int32_t ctrl_idx,
    H3ControlNetBranchState& branch,
    __hip_bfloat16* d_h_work,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& shared_block_ws,
    const kernels::BlasLtContext& blas,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_) return true;
    if (!branch.ready || !d_h_work || !d_cos || !d_sin || !blas.valid() ||
        ctrl_idx < 0 || ctrl_idx >= num_blocks_) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::after_block");
        return false;
    }

    const int slot = ctrl_idx & 1;
    const int next_slot = slot ^ 1;
    const int32_t next_k = (ctrl_idx + 1) % num_blocks_;

    if (pinned_blocks_mode_) {
        // Cross-stream HIP-Graph-safe double-buffered async PCIe Gen5 DMA:
        // - At ctrl_idx == 0: slot[0] is ALREADY preloaded before step start (from preload_block0 or
        //   prior step's joined wrap-around prefetch). Fork ctrl_dma_stream_ from compute_stream via dma_fork_ev_.
        // - At ctrl_idx > 0: wait on slot_ready_ev_[slot] (recorded inside THIS step/capture), and
        //   gate ctrl_dma_stream_ on slot_done_ev_[next_slot] (also recorded inside THIS step/capture).
        if (ctrl_idx > 0) {
            if (hipStreamWaitEvent(compute_stream, slot_ready_ev_[slot], 0) != hipSuccess) {
                set_err(err, "hipStreamWaitEvent(slot_ready_ev_) failed");
                return false;
            }
        }
        if (num_blocks_ > 1) {
            if (ctrl_idx == 0) {
                if (hipEventRecord(dma_fork_ev_, compute_stream) != hipSuccess ||
                    hipStreamWaitEvent(ctrl_dma_stream_, dma_fork_ev_, 0) != hipSuccess) {
                    set_err(err, "Failed forking ctrl_dma_stream_ from compute_stream");
                    return false;
                }
            } else {
                if (hipStreamWaitEvent(ctrl_dma_stream_, slot_done_ev_[next_slot], 0) != hipSuccess) {
                    set_err(err, "hipStreamWaitEvent(slot_done_ev_) failed on ctrl_dma_stream_");
                    return false;
                }
            }
            if (hipMemcpyAsync(d_slot_[next_slot], pinned_block_ptr(next_k), block_layout_.total_bytes,
                               hipMemcpyHostToDevice, ctrl_dma_stream_) != hipSuccess ||
                hipEventRecord(slot_ready_ev_[next_slot], ctrl_dma_stream_) != hipSuccess) {
                set_err(err, "Async ControlNet block H2D prefetch failed for block " + std::to_string(next_k));
                return false;
            }
            dma_forked_in_step_ = true;
            last_prefetched_slot_ = next_slot;
        }
    } else {
        // Low-RAM fallback: stage current block synchronously via DoublePinnedStagingBuffer.
        if (ctrl_idx > 0 || !block0_preloaded_) {
            if (!stage_block_to_slot_fallback(ctrl_idx, slot, compute_stream, err)) {
                return false;
            }
        }
    }

    const StreamedBlockView bw = slot_view(slot);
    const bool ok = shared_block_ws.chunked_attn
        ? forward_block_body_chunked(
              ctrl_idx, bw, branch, d_cos, d_sin, shared_block_ws, blas,
              use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1, compute_stream, err)
        : forward_block_body_standard(
              ctrl_idx, bw, branch, d_cos, d_sin, shared_block_ws, blas,
              use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1, compute_stream, err);
    if (!ok) return false;

    // Skip projection: skip = after_proj(branch.d_ctrl_stream), inject d_h_work += strength * mask_non_audio(skip)
    const int32_t S = branch.seq_len;
    if (!shared_block_ws.chunked_attn) {
        if (!blas.linear_bf16(branch.d_ctrl_stream, bw.after_w, bw.after_b,
                              shared_block_ws.attn_out_bf16, S, hidden_, hidden_, compute_stream, err)) {
            return false;
        }
        launch_ctrl_masked_scale_add_bf16(
            d_h_work, shared_block_ws.attn_out_bf16, branch.d_non_audio_mask,
            strength_, S, hidden_, compute_stream);
    } else {
        const int32_t chunk = std::min(shared_block_ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows);
        for (int32_t r0 = 0; r0 < S; r0 += chunk) {
            const int32_t c_len = std::min(chunk, S - r0);
            if (!blas.linear_bf16(
                    branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_,
                    bw.after_w, bw.after_b, shared_block_ws.attn_out_bf16,
                    c_len, hidden_, hidden_, compute_stream, err)) {
                return false;
            }
            launch_ctrl_masked_scale_add_bf16(
                d_h_work + static_cast<int64_t>(r0) * hidden_,
                shared_block_ws.attn_out_bf16,
                branch.d_non_audio_mask + r0,
                strength_, c_len, hidden_, compute_stream);
        }
    }

    if (pinned_blocks_mode_) {
        if (hipEventRecord(slot_done_ev_[slot], compute_stream) != hipSuccess) {
            set_err(err, "hipEventRecord(slot_done_ev_) failed");
            return false;
        }
    }
    return true;
}

bool H3ControlNetGpu::after_block(
    int32_t ctrl_idx,
    bool is_uncond,
    __hip_bfloat16* d_h_work,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& shared_block_ws,
    const kernels::BlasLtContext& blas,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    hipStream_t compute_stream,
    std::string* err)
{
    return after_block(
        ctrl_idx, branch(is_uncond), d_h_work, d_cos, d_sin, shared_block_ws, blas,
        use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1, compute_stream, err);
}

bool H3ControlNetGpu::join_dma_on_compute_stream(
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_ || !pinned_blocks_mode_ || !dma_forked_in_step_) {
        return true;
    }
    if (hipStreamWaitEvent(compute_stream, slot_ready_ev_[last_prefetched_slot_], 0) != hipSuccess) {
        set_err(err, "hipStreamWaitEvent failed in join_dma_on_compute_stream");
        return false;
    }
    dma_forked_in_step_ = false;
    return true;
}

} // namespace r9700::models::h3

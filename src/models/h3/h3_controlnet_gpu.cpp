#include "models/h3/h3_controlnet_gpu.hpp"
#include "models/h3/h3_modules.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

namespace r9700::models::h3 {

// Internal Wave32 helpers implemented in h3_controlnet_gpu.hip
void launch_ctrl_gather_perm_patches_f32(
    const float* d_ctrl_patches,
    const uint8_t* d_row_kind,
    const int32_t* d_perm_idx,
    float* out_patches_f32,
    int32_t c_len,
    int32_t in_dim,
    int32_t row_offset,
    int32_t video_start,
    int32_t n_vid_tokens,
    hipStream_t stream);

void launch_ctrl_interleave_scale_64_f32(
    const float* src_scale,
    float* dst_scale,
    int32_t N,
    hipStream_t stream);

namespace {

// Process-level B1->B2 pinned INT8 ControlNet weight cache (Red-Team Veto #9: MemAvailable >= 24 GiB).
struct SharedPinnedCnCache {
    std::mutex mu;
    std::string path;
    size_t total_bytes = 0;
    size_t block_total_bytes = 0;
    int32_t num_blocks = 0;
    int32_t hidden = 0;
    int32_t inner = 0;
    int32_t ffn = 0;
    bool fc1_interleaved = false;
    bool weight_tiled = false;
    bool weight_preswizzled = false;
    uint8_t* ptr = nullptr;
    bool in_use = false;
};

SharedPinnedCnCache& shared_pinned_cn_cache() {
    static SharedPinnedCnCache cache;
    return cache;
}

constexpr size_t kB1B2PinnedReuseMinMemAvailBytes = 24ULL << 30; // 24 GiB guardrail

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

// Choose ConvRot group size dynamically (prefers G=256 for linear layers, falls back cleanly).
constexpr int16_t pick_convrot_group(int32_t K, int16_t preferred) noexcept {
    if (preferred == 256 && (K % 256) == 0) return 256;
    if ((preferred == 256 || preferred == 64) && (K % 64) == 0) return 64;
    return 0;
}

struct ScopedQuantScratch {
    DoublePinnedStagingBuffer stage;
    StaticArena dev_arena;
    __hip_bfloat16* d_bf16 = nullptr;
    int8_t* d_q_rm = nullptr;
    size_t max_bf16_bytes = 0;
    size_t max_q_bytes = 0;

    bool init(size_t max_elems) {
        max_bf16_bytes = max_elems * sizeof(__hip_bfloat16);
        max_q_bytes = max_elems * sizeof(int8_t);
        const size_t cap = align256(max_bf16_bytes) + align256(max_q_bytes) + 4096ULL;
        if (!stage.init(DoublePinnedStagingBuffer::kDefaultSlotBytes) || !dev_arena.init(cap)) {
            release();
            return false;
        }
        d_bf16 = static_cast<__hip_bfloat16*>(dev_arena.alloc(max_bf16_bytes, 256));
        d_q_rm = static_cast<int8_t*>(dev_arena.alloc(max_q_bytes, 256));
        if (!d_bf16 || !d_q_rm) {
            release();
            return false;
        }
        return true;
    }

    void release() noexcept {
        stage.release();
        dev_arena.release();
        d_bf16 = nullptr;
        d_q_rm = nullptr;
        max_bf16_bytes = 0;
        max_q_bytes = 0;
    }
};

// Online GPU ConvRot + INT8 + optional preswizzled 128x64 B-tile quantization from host BF16.
bool quantize_bf16_weight_online_gpu(
    DoublePinnedStagingBuffer& stage,
    __hip_bfloat16* d_tmp_bf16,
    int8_t* d_tmp_q_rm,
    const void* host_bf16,
    int32_t N,
    int32_t K,
    int16_t convrot_group,
    bool tiled,
    bool preswizzle,
    bool swap_halves,
    int8_t* d_out_q,
    float* d_out_scale,
    hipStream_t stream,
    std::string* err,
    bool interleave_paired_64 = false)
{
    const size_t bf16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__hip_bfloat16);
    if (!swap_halves) {
        if (!stage.h2d_async(d_tmp_bf16, host_bf16, bf16_bytes, stream) || !stage.flush()) {
            set_err(err, "Pinned H2D failed during online ConvRot INT8 quantization");
            return false;
        }
    } else {
        const size_t half_bytes = bf16_bytes / 2ULL;
        const auto* src = static_cast<const uint8_t*>(host_bf16);
        auto* dst = reinterpret_cast<uint8_t*>(d_tmp_bf16);
        if (!stage.h2d_async(dst, src + half_bytes, half_bytes, stream) ||
            !stage.h2d_async(dst + half_bytes, src, half_bytes, stream) ||
            !stage.flush()) {
            set_err(err, "Pinned H2D failed during swapped-halves online ConvRot INT8 quantization");
            return false;
        }
    }
    const bool do_interleave = tiled && interleave_paired_64 && ((N & 255) == 0);
    int8_t* q_target = tiled ? d_tmp_q_rm : d_out_q;
    // When interleaving scale, write un-interleaved scale to d_out_scale first, then permute via dead d_tmp_bf16?
    // Better: write un-interleaved scale directly to d_out_scale? No, launch_convrot_quant_i8 reads d_tmp_bf16,
    // so write to d_out_scale first, then copy/interleave via scratch? Wait: d_tmp_bf16 is dead AFTER launch_convrot_quant_i8!
    // Copy d_out_scale -> tmp_scale (inside dead d_tmp_bf16) -> interleave into d_out_scale (or write tmp_scale after quant).
    // Even simpler: use d_out_scale in launch_convrot_quant_i8, then interleave d_out_scale -> tmp_scale, then copy? No:
    // d_tmp_bf16 is live ONLY during launch_convrot_quant_i8, so after launch_convrot_quant_i8 finishes on the same stream,
    // launch_ctrl_interleave_scale_64_f32(d_out_scale, tmp_scale, N, stream) + hipMemcpyAsync(d_out_scale, tmp_scale, N*4, D2D, stream)!
    kernels::launch_convrot_quant_i8(
        d_tmp_bf16, q_target, d_out_scale,
        N, K, convrot_group,
        /*apply_silu=*/false, /*tiled_a=*/false, stream,
        /*in_row_stride_elems=*/0, /*preswizzle_a=*/false);
    if (tiled) {
        if (do_interleave) {
            kernels::launch_repack_weight_i8_paired_interleaved(
                d_tmp_q_rm, d_out_q, N, K, stream, preswizzle);
            auto* d_tmp_scale = reinterpret_cast<float*>(d_tmp_bf16);
            launch_ctrl_interleave_scale_64_f32(d_out_scale, d_tmp_scale, N, stream);
            if (hipMemcpyAsync(d_out_scale, d_tmp_scale, static_cast<size_t>(N) * sizeof(float),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                set_err(err, "hipMemcpyAsync failed copying interleaved fc1 scale");
                return false;
            }
        } else {
            kernels::launch_repack_weight_i8_tiled(
                d_tmp_q_rm, d_out_q, N, K, stream, preswizzle);
        }
    }
    return true;
}

// Quantize one full ControlNet block (qkv, out, fc1, fc2, after_proj) into a contiguous GPU packet.
bool quantize_block_to_gpu_packet(
    const SafetensorsMmap& st,
    int32_t k,
    int32_t hidden,
    int32_t inner,
    int32_t ffn,
    bool fc1_swiglu_swapped,
    bool fc1_interleaved,
    const H3ControlNetBlockPacketLayout& layout,
    DoublePinnedStagingBuffer& stage,
    __hip_bfloat16* d_tmp_bf16,
    int8_t* d_tmp_q_rm,
    uint8_t* d_dst_packet,
    hipStream_t stream,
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

    const int16_t g_h   = pick_convrot_group(hidden, layout.convrot_group);
    const int16_t g_in  = pick_convrot_group(inner, layout.convrot_group);
    const int16_t g_ffn = pick_convrot_group(ffn, layout.convrot_group);
    const bool t_h      = layout.weight_tiled && ((hidden & 63) == 0);
    const bool t_in     = layout.weight_tiled && ((inner & 63) == 0);
    const bool t_ffn    = layout.weight_tiled && ((ffn & 63) == 0);
    const bool p_h      = t_h && layout.weight_preswizzled;
    const bool p_in     = t_in && layout.weight_preswizzled;
    const bool p_ffn    = t_ffn && layout.weight_preswizzled;

    if (!quantize_bf16_weight_online_gpu(
            stage, d_tmp_bf16, d_tmp_q_rm, e_qkv->host_ptr, 3 * inner, hidden,
            g_h, t_h, p_h, /*swap_halves=*/false,
            reinterpret_cast<int8_t*>(d_dst_packet + layout.qkv_off),
            reinterpret_cast<float*>(d_dst_packet + layout.qkv_scale_off),
            stream, err) ||
        !quantize_bf16_weight_online_gpu(
            stage, d_tmp_bf16, d_tmp_q_rm, e_out->host_ptr, hidden, inner,
            g_in, t_in, p_in, /*swap_halves=*/false,
            reinterpret_cast<int8_t*>(d_dst_packet + layout.out_off),
            reinterpret_cast<float*>(d_dst_packet + layout.out_scale_off),
            stream, err) ||
        !quantize_bf16_weight_online_gpu(
            stage, d_tmp_bf16, d_tmp_q_rm, e_fc1->host_ptr, 2 * ffn, hidden,
            g_h, t_h, p_h, /*swap_halves=*/!fc1_swiglu_swapped,
            reinterpret_cast<int8_t*>(d_dst_packet + layout.fc1_off),
            reinterpret_cast<float*>(d_dst_packet + layout.fc1_scale_off),
            stream, err, /*interleave_paired_64=*/fc1_interleaved) ||
        !quantize_bf16_weight_online_gpu(
            stage, d_tmp_bf16, d_tmp_q_rm, e_fc2->host_ptr, hidden, ffn,
            g_ffn, t_ffn, p_ffn, /*swap_halves=*/false,
            reinterpret_cast<int8_t*>(d_dst_packet + layout.fc2_off),
            reinterpret_cast<float*>(d_dst_packet + layout.fc2_scale_off),
            stream, err) ||
        !quantize_bf16_weight_online_gpu(
            stage, d_tmp_bf16, d_tmp_q_rm, e_aw->host_ptr, hidden, hidden,
            g_h, t_h, p_h, /*swap_halves=*/false,
            reinterpret_cast<int8_t*>(d_dst_packet + layout.after_w_off),
            reinterpret_cast<float*>(d_dst_packet + layout.after_s_off),
            stream, err)) {
        return false;
    }
    if (!stage.h2d_async(d_dst_packet + layout.after_b_off, e_ab->host_ptr, layout.after_b_bytes, stream) ||
        !stage.flush()) {
        set_err(err, "Pinned H2D failed for ControlNet after_proj.bias");
        return false;
    }
    return true;
}

struct ScopedAdalnTemp {
    DoublePinnedStagingBuffer stage;
    StaticArena dev_arena;
    __hip_bfloat16* d_w_bf16 = nullptr;
    int8_t* d_w_q = nullptr;
    float* d_w_scale = nullptr;
    __hip_bfloat16* d_b = nullptr;
    int32_t* d_indices = nullptr;
    __hip_bfloat16* d_t_gather = nullptr;
    int8_t* d_t_q = nullptr;
    float* d_t_scale = nullptr;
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
      non_audio_tokens(other.non_audio_tokens),
      last_block_q_row_start(other.last_block_q_row_start),
      zero_cond_img_spans(std::move(other.zero_cond_img_spans)),
      active_non_audio_spans(std::move(other.active_non_audio_spans)),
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
    other.non_audio_tokens = 0;
    other.last_block_q_row_start = 0;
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
        non_audio_tokens = other.non_audio_tokens;
        last_block_q_row_start = other.last_block_q_row_start;
        zero_cond_img_spans = std::move(other.zero_cond_img_spans);
        active_non_audio_spans = std::move(other.active_non_audio_spans);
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
        other.non_audio_tokens = 0;
        other.last_block_q_row_start = 0;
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
            if (mod_seg_ring_in_flight[i]) {
                (void)hipEventSynchronize(mod_seg_ring_events[i]);
            }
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
    active_non_audio_spans.clear();
    ready = false;
    seq_len = 0;
    num_mod_segments = 0;
    video_start = 0;
    video_stop = 0;
    non_audio_tokens = 0;
    last_block_q_row_start = 0;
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
    const bool t_h   = ((hidden & 63) == 0);
    const bool t_in  = ((inner & 63) == 0);
    const bool t_ffn = ((ffn & 63) == 0);
    l.convrot_group = 256;
    l.weight_tiled = (t_h && t_in && t_ffn);
    l.weight_preswizzled = l.weight_tiled;

    auto qbytes = [](int32_t N, int32_t K, bool tiled) -> size_t {
        return tiled ? kernels::tiled_weight_i8_bytes(N, K)
                     : (static_cast<size_t>(N) * static_cast<size_t>(K));
    };

    size_t off = 0;

    l.qkv_off = off;
    l.qkv_bytes = qbytes(3 * inner, hidden, t_h && l.weight_tiled);
    off = align256(off + l.qkv_bytes);
    l.qkv_scale_off = off;
    l.qkv_scale_bytes = 3ULL * in * sizeof(float);
    off = align256(off + l.qkv_scale_bytes);

    l.out_off = off;
    l.out_bytes = qbytes(hidden, inner, t_in && l.weight_tiled);
    off = align256(off + l.out_bytes);
    l.out_scale_off = off;
    l.out_scale_bytes = h * sizeof(float);
    off = align256(off + l.out_scale_bytes);

    l.fc1_off = off;
    l.fc1_bytes = qbytes(2 * ffn, hidden, t_h && l.weight_tiled);
    off = align256(off + l.fc1_bytes);
    l.fc1_scale_off = off;
    l.fc1_scale_bytes = 2ULL * f * sizeof(float);
    off = align256(off + l.fc1_scale_bytes);

    l.fc2_off = off;
    l.fc2_bytes = qbytes(hidden, ffn, t_ffn && l.weight_tiled);
    off = align256(off + l.fc2_bytes);
    l.fc2_scale_off = off;
    l.fc2_scale_bytes = h * sizeof(float);
    off = align256(off + l.fc2_scale_bytes);

    l.after_w_off = off;
    l.after_w_bytes = qbytes(hidden, hidden, t_h && l.weight_tiled);
    off = align256(off + l.after_w_bytes);
    l.after_s_off = off;
    l.after_s_bytes = h * sizeof(float);
    off = align256(off + l.after_s_bytes);

    l.after_b_off = off;
    l.after_b_bytes = h * sizeof(__hip_bfloat16);
    off = align256(off + l.after_b_bytes);

    l.total_bytes = off;
    return l;
}

H3ControlNetResidencyPlan H3ControlNetGpu::plan_safe_residency(
    int32_t seq_len,
    int32_t num_blocks,
    size_t block_packet_bytes,
    size_t current_used_vram_bytes,
    size_t expected_branch_vram_bytes,
    size_t hard_ceiling_bytes) noexcept
{
    H3ControlNetResidencyPlan plan{};
    if (num_blocks <= 0 || block_packet_bytes == 0) {
        return plan;
    }

    const size_t aligned_pkt = align256(block_packet_bytes);
    const size_t base_vram = current_used_vram_bytes + expected_branch_vram_bytes;
    const size_t avail_budget = (hard_ceiling_bytes > base_vram)
        ? (hard_ceiling_bytes - base_vram)
        : 0ULL;

    // Red-Team Ban #20: 3-tier strict residency boundaries under 29.00 GiB (29,696 MiB) ceiling.
    //   Tier 1 (S <= 84,000 / 124f):   K_res <= 10 (full residency -> 0 B Pinned)
    //   Tier 2 (84k < S <= 160k / 243f): hard lock K_res <= 1 (1 resident + 2 streaming slots)
    //   Tier 3 (S > 160,000 / 362f):   hard lock K_res == 0 (pure 2-slot + crop_active_stream=true)
    if (seq_len > 160000) {
        plan.k_resident_blocks = 0;
        plan.streaming_slots = 2;
        plan.crop_active_stream = true;
        plan.estimated_vram_bytes = base_vram + 2ULL * aligned_pkt + 4096ULL;
        return plan;
    }

    const int32_t tier_max_k = (seq_len > 84000)
        ? std::min<int32_t>(num_blocks, 1)
        : std::min<int32_t>(num_blocks, 10);

    // Check full residency first when tier allows all blocks to stay resident (0 streaming slots, 0 B Pinned).
    if (tier_max_k >= num_blocks) {
        const size_t full_bytes = static_cast<size_t>(num_blocks) * aligned_pkt + 4096ULL;
        if (full_bytes <= avail_budget) {
            plan.k_resident_blocks = num_blocks;
            plan.streaming_slots = 0;
            plan.crop_active_stream = false;
            plan.estimated_vram_bytes = base_vram + full_bytes;
            return plan;
        }
    }

    // Hybrid residency: K_res resident blocks + 2 streaming slots (or 1 if only 1 block streams).
    const int32_t max_hybrid_k = std::min<int32_t>(tier_max_k, num_blocks - 1);
    for (int32_t k = max_hybrid_k; k >= 1; --k) {
        const int32_t slots = ((num_blocks - k) == 1) ? 1 : 2;
        const size_t need_bytes = static_cast<size_t>(k + slots) * aligned_pkt + 4096ULL;
        if (need_bytes <= avail_budget) {
            plan.k_resident_blocks = k;
            plan.streaming_slots = slots;
            plan.crop_active_stream = false;
            plan.estimated_vram_bytes = base_vram + need_bytes;
            return plan;
        }
    }

    // Pure 2-slot streaming fallback.
    plan.k_resident_blocks = 0;
    plan.streaming_slots = std::min<int32_t>(num_blocks, 2);
    plan.crop_active_stream = false;
    plan.estimated_vram_bytes = base_vram + static_cast<size_t>(plan.streaming_slots) * aligned_pkt + 4096ULL;
    return plan;
}

void H3ControlNetGpu::release() noexcept {
    if (last_compute_stream_ != nullptr) {
        (void)hipStreamSynchronize(last_compute_stream_);
        last_compute_stream_ = nullptr;
    }
    if (ctrl_dma_stream_) {
        (void)hipStreamSynchronize(ctrl_dma_stream_);
    }
    for (int i = 0; i < 2; ++i) {
        if (slot_ready_ev_[i]) {
            if (hipEventQuery(slot_ready_ev_[i]) == hipErrorNotReady) {
                (void)hipEventSynchronize(slot_ready_ev_[i]);
            }
            (void)hipEventDestroy(slot_ready_ev_[i]);
            slot_ready_ev_[i] = nullptr;
        }
        if (slot_done_ev_[i]) {
            if (hipEventQuery(slot_done_ev_[i]) == hipErrorNotReady) {
                (void)hipEventSynchronize(slot_done_ev_[i]);
            }
            (void)hipEventDestroy(slot_done_ev_[i]);
            slot_done_ev_[i] = nullptr;
        }
    }
    if (dma_fork_ev_) {
        if (hipEventQuery(dma_fork_ev_) == hipErrorNotReady) {
            (void)hipEventSynchronize(dma_fork_ev_);
        }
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
    d_ctrl_patches_ = nullptr;
    d_ctrl_embed_ = nullptr;
    d_ctrl_zero_bias_ = nullptr;

    fallback_quant_arena_.release();
    fallback_stage_.release();
    fallback_st_.close();
    if (h_blocks_pinned_) {
        const size_t mem_avail = query_host_mem_available_bytes();
        auto& cache = shared_pinned_cn_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        if (keep_pinned_cache_for_b2_ && mem_avail >= kB1B2PinnedReuseMinMemAvailBytes) {
            if (borrowed_pinned_blocks_ && cache.ptr == h_blocks_pinned_) {
                cache.in_use = false;
            } else {
                if (cache.ptr && !cache.in_use) {
                    (void)hipHostFree(cache.ptr);
                }
                cache.ptr = h_blocks_pinned_;
                cache.path = loaded_safetensors_path_;
                cache.total_bytes = h_blocks_pinned_bytes_;
                cache.block_total_bytes = block_layout_.total_bytes;
                cache.num_blocks = num_blocks_;
                cache.hidden = hidden_;
                cache.inner = inner_;
                cache.ffn = ffn_;
                cache.fc1_interleaved = fc1_interleaved_;
                cache.weight_tiled = block_layout_.weight_tiled;
                cache.weight_preswizzled = block_layout_.weight_preswizzled;
                cache.in_use = false;
            }
        } else {
            if (borrowed_pinned_blocks_ && cache.ptr == h_blocks_pinned_) {
                cache.in_use = false;
                (void)hipHostFree(cache.ptr);
                cache.ptr = nullptr;
                cache.path.clear();
                cache.total_bytes = 0;
                cache.block_total_bytes = 0;
                cache.num_blocks = 0;
            } else {
                (void)hipHostFree(h_blocks_pinned_);
                if (!keep_pinned_cache_for_b2_ && cache.ptr && !cache.in_use) {
                    (void)hipHostFree(cache.ptr);
                    cache.ptr = nullptr;
                    cache.path.clear();
                    cache.total_bytes = 0;
                    cache.block_total_bytes = 0;
                    cache.num_blocks = 0;
                }
            }
        }
        h_blocks_pinned_ = nullptr;
    } else if (enabled_ && !keep_pinned_cache_for_b2_) {
        release_shared_pinned_cache();
    }
    h_blocks_pinned_bytes_ = 0;
    borrowed_pinned_blocks_ = false;
    loaded_safetensors_path_.clear();

    slot_arena_.release();
    d_slot_[0] = nullptr;
    d_slot_[1] = nullptr;
    d_resident_blocks_.clear();

    resident_arena_.release();
    d_control_proj_in_w_ = nullptr;
    d_control_proj_in_b_ = nullptr;
    before_proj_w_ = QuantWeightView{};
    d_strength_gate_bf16_ = nullptr;
    d_unit_seg_ = nullptr;
    cached_strength_gate_val_ = 0.0f;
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
    resident_blocks_mode_ = false;
    k_resident_blocks_ = 0;
    pinned_blocks_mode_ = false;
    fc1_interleaved_ = false;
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
    norm_eps_ = 1e-6f;
    qk_norm_eps_ = 1e-6f;
    M_all_ = 0;
    M_ctrl_ = 0;
    n_vid_tokens_ = 0;
}

void H3ControlNetGpu::release_shared_pinned_cache() noexcept {
    auto& cache = shared_pinned_cn_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.ptr && !cache.in_use) {
        (void)hipHostFree(cache.ptr);
        cache.ptr = nullptr;
        cache.path.clear();
        cache.total_bytes = 0;
        cache.block_total_bytes = 0;
        cache.num_blocks = 0;
        cache.hidden = 0;
        cache.inner = 0;
        cache.ffn = 0;
        cache.fc1_interleaved = false;
        cache.weight_tiled = false;
        cache.weight_preswizzled = false;
    }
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

H3ControlNetGpu::StreamedBlockView H3ControlNetGpu::block_view_from_base(const uint8_t* base) const noexcept {
    if (!base) return StreamedBlockView{};
    const int16_t g_h   = pick_convrot_group(hidden_, block_layout_.convrot_group);
    const int16_t g_in  = pick_convrot_group(inner_, block_layout_.convrot_group);
    const int16_t g_ffn = pick_convrot_group(ffn_, block_layout_.convrot_group);
    const bool t_h   = block_layout_.weight_tiled && ((hidden_ & 63) == 0);
    const bool t_in  = block_layout_.weight_tiled && ((inner_ & 63) == 0);
    const bool t_ffn = block_layout_.weight_tiled && ((ffn_ & 63) == 0);
    const bool p_h   = t_h && block_layout_.weight_preswizzled;
    const bool p_in  = t_in && block_layout_.weight_preswizzled;
    const bool p_ffn = t_ffn && block_layout_.weight_preswizzled;

    StreamedBlockView v{};
    v.qkv = QuantWeightView{
        reinterpret_cast<const int8_t*>(base + block_layout_.qkv_off),
        reinterpret_cast<const float*>(base + block_layout_.qkv_scale_off),
        nullptr, 3 * inner_, hidden_, g_h, t_h, p_h};
    v.out = QuantWeightView{
        reinterpret_cast<const int8_t*>(base + block_layout_.out_off),
        reinterpret_cast<const float*>(base + block_layout_.out_scale_off),
        nullptr, hidden_, inner_, g_in, t_in, p_in};
    v.fc1 = QuantWeightView{
        reinterpret_cast<const int8_t*>(base + block_layout_.fc1_off),
        reinterpret_cast<const float*>(base + block_layout_.fc1_scale_off),
        nullptr, 2 * ffn_, hidden_, g_h, t_h, p_h};
    v.fc2 = QuantWeightView{
        reinterpret_cast<const int8_t*>(base + block_layout_.fc2_off),
        reinterpret_cast<const float*>(base + block_layout_.fc2_scale_off),
        nullptr, hidden_, ffn_, g_ffn, t_ffn, p_ffn};
    v.after = QuantWeightView{
        reinterpret_cast<const int8_t*>(base + block_layout_.after_w_off),
        reinterpret_cast<const float*>(base + block_layout_.after_s_off),
        reinterpret_cast<const __hip_bfloat16*>(base + block_layout_.after_b_off),
        hidden_, hidden_, g_h, t_h, p_h};
    return v;
}

H3ControlNetGpu::StreamedBlockView H3ControlNetGpu::slot_view(int slot) const noexcept {
    return block_view_from_base(d_slot_[slot & 1]);
}

H3ControlNetGpu::StreamedBlockView H3ControlNetGpu::resident_block_view(int32_t ctrl_idx) const noexcept {
    if (ctrl_idx < 0 || static_cast<size_t>(ctrl_idx) >= d_resident_blocks_.size()) {
        return StreamedBlockView{};
    }
    return block_view_from_base(d_resident_blocks_[static_cast<size_t>(ctrl_idx)]);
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
    const size_t max_elems = std::max<size_t>({
        3ULL * static_cast<size_t>(inner_) * static_cast<size_t>(hidden_),
        2ULL * static_cast<size_t>(ffn_) * static_cast<size_t>(hidden_),
        static_cast<size_t>(hidden_) * static_cast<size_t>(ffn_),
        static_cast<size_t>(hidden_) * static_cast<size_t>(hidden_)});
    const size_t bf16_bytes = max_elems * sizeof(__hip_bfloat16);
    const size_t q_bytes = max_elems * sizeof(int8_t);
    if (fallback_quant_arena_.capacity() < align256(bf16_bytes) + align256(q_bytes) + 4096ULL) {
        fallback_quant_arena_.release();
        if (!fallback_quant_arena_.init(align256(bf16_bytes) + align256(q_bytes) + 4096ULL)) {
            set_err(err, "Failed allocating fallback online INT8 quantization scratch arena");
            return false;
        }
    }
    fallback_quant_arena_.reset();
    auto* d_tmp_bf16 = static_cast<__hip_bfloat16*>(fallback_quant_arena_.alloc(bf16_bytes, 256));
    auto* d_tmp_q_rm = static_cast<int8_t*>(fallback_quant_arena_.alloc(q_bytes, 256));
    return quantize_block_to_gpu_packet(
        fallback_st_, ctrl_idx, hidden_, inner_, ffn_, schema_.fc1_swiglu_swapped,
        fc1_interleaved_, block_layout_, fallback_stage_, d_tmp_bf16, d_tmp_q_rm,
        d_slot_[slot & 1], stream, err);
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
    float qk_norm_eps,
    bool force_streaming_slots,
    size_t expected_branch_vram_bytes)
{
    release();
    if (compute_stream != nullptr) {
        last_compute_stream_ = compute_stream;
    }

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
    fc1_interleaved_ = block_layout_.weight_tiled && ((hidden_ & 63) == 0) && ((ffn_ & 127) == 0);
    loaded_safetensors_path_ = safetensors_path;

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
        const int16_t adaln_group = pick_convrot_group(adaln_in_dim_, 64);
        const size_t w_bf16_bytes = static_cast<size_t>(adaln_out_features_) * static_cast<size_t>(adaln_in_dim_) * sizeof(__hip_bfloat16);
        const size_t w_q_bytes = static_cast<size_t>(adaln_out_features_) * static_cast<size_t>(adaln_in_dim_) * sizeof(int8_t);
        const size_t w_scale_bytes = static_cast<size_t>(adaln_out_features_) * sizeof(float);
        const size_t b_bytes = static_cast<size_t>(adaln_out_features_) * sizeof(__hip_bfloat16);
        const size_t idx_bytes = align256(static_cast<size_t>(M_ctrl_) * sizeof(int32_t));
        const size_t t_bf16_bytes = align256(static_cast<size_t>(M_ctrl_) * static_cast<size_t>(adaln_in_dim_) * sizeof(__hip_bfloat16));
        const size_t t_q_bytes = align256(static_cast<size_t>(M_ctrl_) * static_cast<size_t>(adaln_in_dim_) * sizeof(int8_t));
        const size_t t_scale_bytes = align256(static_cast<size_t>(M_ctrl_) * sizeof(float));
        const size_t raw_bytes = align256(static_cast<size_t>(M_ctrl_) * static_cast<size_t>(adaln_out_features_) * sizeof(__hip_bfloat16));
        const size_t tmp_dev_cap =
            align256(w_bf16_bytes) + align256(w_q_bytes) + align256(w_scale_bytes) + align256(b_bytes) +
            idx_bytes + t_bf16_bytes + t_q_bytes + t_scale_bytes + raw_bytes + 4096ULL;

        if (!tmp.stage.init(DoublePinnedStagingBuffer::kDefaultSlotBytes) ||
            !tmp.dev_arena.init(tmp_dev_cap)) {
            set_err(err, "Failed allocating temporary AdaLN INT8 precompute buffers");
            release();
            return false;
        }
        tmp.d_w_bf16    = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(w_bf16_bytes, 256));
        tmp.d_w_q       = static_cast<int8_t*>(tmp.dev_arena.alloc(w_q_bytes, 256));
        tmp.d_w_scale   = static_cast<float*>(tmp.dev_arena.alloc(w_scale_bytes, 256));
        tmp.d_b         = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(b_bytes, 256));
        tmp.d_indices   = static_cast<int32_t*>(tmp.dev_arena.alloc(idx_bytes, 256));
        tmp.d_t_gather  = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(t_bf16_bytes, 256));
        tmp.d_t_q       = static_cast<int8_t*>(tmp.dev_arena.alloc(t_q_bytes, 256));
        tmp.d_t_scale   = static_cast<float*>(tmp.dev_arena.alloc(t_scale_bytes, 256));
        tmp.d_adaln_raw = static_cast<__hip_bfloat16*>(tmp.dev_arena.alloc(raw_bytes, 256));
        if (!tmp.d_w_bf16 || !tmp.d_w_q || !tmp.d_w_scale || !tmp.d_b || !tmp.d_indices ||
            !tmp.d_t_gather || !tmp.d_t_q || !tmp.d_t_scale || !tmp.d_adaln_raw) {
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
        // Gather unique active t_emb rows, fuse SiLU + ConvRot(G=64) + INT8 quantization once.
        launch_ctrl_gather_rows_bf16(d_t_emb_all_bf16, tmp.d_indices, tmp.d_t_gather, M_ctrl_, adaln_in_dim_, compute_stream);
        kernels::launch_convrot_quant_i8(
            tmp.d_t_gather, tmp.d_t_q, tmp.d_t_scale,
            M_ctrl_, adaln_in_dim_, adaln_group,
            /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);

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
            if (!tmp.stage.h2d_async(tmp.d_w_bf16, ew->host_ptr, w_bf16_bytes, compute_stream) ||
                !tmp.stage.h2d_async(tmp.d_b, eb->host_ptr, b_bytes, compute_stream) ||
                !tmp.stage.flush()) {
                set_err(err, "Pinned H2D failed for ControlNet adaln_proj block " + std::to_string(k));
                release();
                return false;
            }
            kernels::launch_convrot_quant_i8(
                tmp.d_w_bf16, tmp.d_w_q, tmp.d_w_scale,
                adaln_out_features_, adaln_in_dim_, adaln_group,
                /*apply_silu=*/false, /*tiled_a=*/false, compute_stream);
            const QuantWeightView adaln_w{
                tmp.d_w_q, tmp.d_w_scale, tmp.d_b,
                adaln_out_features_, adaln_in_dim_, adaln_group,
                /*weight_tiled=*/false, /*weight_preswizzled=*/false};
            kernels::launch_gemm_i8_bf16(
                tmp.d_t_q, adaln_w, tmp.d_t_scale, tmp.d_adaln_raw,
                M_ctrl_, /*a_tiled=*/false, compute_stream);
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
    } // ScopedAdalnTemp frees temporary VRAM + 64 MiB pinned staging here.

    const auto t_adaln1 = std::chrono::steady_clock::now();
    stats_.adaln_precomp_ms = std::chrono::duration<double, std::milli>(t_adaln1 - t_adaln0).count();

    // -------------------------------------------------------------------------
    // 2. Stage permanently resident weights (~31 MiB):
    //    control_proj_in.{w,b} F32, before_proj ConvRot(G=256) INT8 + bias,
    //    10x {norm1,norm2,q_norm,k_norm} BF16, and fused strength gate buffer.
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

    const int16_t bef_group = pick_convrot_group(hidden_, block_layout_.convrot_group);
    const bool bef_tiled    = block_layout_.weight_tiled && ((hidden_ & 63) == 0);
    const bool bef_preswiz  = bef_tiled && block_layout_.weight_preswizzled;
    const size_t bef_q_bytes = bef_tiled
        ? kernels::tiled_weight_i8_bytes(hidden_, hidden_)
        : (static_cast<size_t>(hidden_) * static_cast<size_t>(hidden_));
    const size_t bef_s_bytes = static_cast<size_t>(hidden_) * sizeof(float);
    const size_t gate_bytes  = static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);

    std::vector<const SafetensorEntry*> e_n1(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_n2(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_qn(static_cast<size_t>(num_blocks_), nullptr);
    std::vector<const SafetensorEntry*> e_kn(static_cast<size_t>(num_blocks_), nullptr);
    size_t resident_cap =
        align256(e_proj_w->nbytes()) + align256(e_proj_b->nbytes()) +
        align256(bef_q_bytes) + align256(bef_s_bytes) + align256(e_bef_b->nbytes()) +
        align256(gate_bytes) + align256(sizeof(ModSegment)) + 4096ULL;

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

    // Temporary online GPU ConvRot INT8 scratch (sized to exact max single weight matrix
    // e.g. fc1 [2*14336, 5376] => 441 MiB instead of max(N)*max(K) 1176 MiB; freed before return).
    const size_t max_q_elems = std::max<size_t>({
        3ULL * static_cast<size_t>(inner_) * static_cast<size_t>(hidden_),
        2ULL * static_cast<size_t>(ffn_) * static_cast<size_t>(hidden_),
        static_cast<size_t>(hidden_) * static_cast<size_t>(ffn_),
        static_cast<size_t>(hidden_) * static_cast<size_t>(hidden_)});
    ScopedQuantScratch qscratch;
    if (!qscratch.init(max_q_elems)) {
        set_err(err, "Failed allocating temporary online ConvRot INT8 quantization scratch");
        release();
        return false;
    }

    auto upload_resident = [&](const SafetensorEntry* e, const void** out_ptr) -> bool {
        void* d = resident_arena_.alloc(e->nbytes(), 256);
        if (!d) return false;
        if (!qscratch.stage.h2d_async(d, e->host_ptr, e->nbytes(), compute_stream) ||
            !qscratch.stage.flush()) {
            return false;
        }
        *out_ptr = d;
        return true;
    };

    const void* p_tmp = nullptr;
    if (!upload_resident(e_proj_w, &p_tmp)) { set_err(err, "Upload control_proj_in.weight failed"); release(); return false; }
    d_control_proj_in_w_ = static_cast<const float*>(p_tmp);
    if (!upload_resident(e_proj_b, &p_tmp)) { set_err(err, "Upload control_proj_in.bias failed"); release(); return false; }
    d_control_proj_in_b_ = static_cast<const float*>(p_tmp);

    auto* d_bef_q = static_cast<int8_t*>(resident_arena_.alloc(bef_q_bytes, 256));
    auto* d_bef_s = static_cast<float*>(resident_arena_.alloc(bef_s_bytes, 256));
    if (!d_bef_q || !d_bef_s || !upload_resident(e_bef_b, &p_tmp)) {
        set_err(err, "Allocate/upload before_proj INT8 failed");
        release();
        return false;
    }
    const auto* d_bef_b = static_cast<const __hip_bfloat16*>(p_tmp);
    if (!quantize_bf16_weight_online_gpu(
            qscratch.stage, qscratch.d_bf16, qscratch.d_q_rm, e_bef_w->host_ptr,
            hidden_, hidden_, bef_group, bef_tiled, bef_preswiz, /*swap_halves=*/false,
            d_bef_q, d_bef_s, compute_stream, err)) {
        release();
        return false;
    }
    before_proj_w_ = QuantWeightView{
        d_bef_q, d_bef_s, d_bef_b, hidden_, hidden_, bef_group, bef_tiled, bef_preswiz};

    d_strength_gate_bf16_ = static_cast<__hip_bfloat16*>(resident_arena_.alloc(gate_bytes, 256));
    auto* d_unit_seg_mut = static_cast<ModSegment*>(resident_arena_.alloc(sizeof(ModSegment), 256));
    if (!d_strength_gate_bf16_ || !d_unit_seg_mut) {
        set_err(err, "Allocate strength gate / unit segment failed");
        release();
        return false;
    }
    const ModSegment h_unit_seg{0, 0x7FFFFFFF, 0};
    if (!qscratch.stage.h2d_async(d_unit_seg_mut, &h_unit_seg, sizeof(ModSegment), compute_stream) ||
        !qscratch.stage.flush()) {
        set_err(err, "Upload unit ModSegment failed");
        release();
        return false;
    }
    d_unit_seg_ = d_unit_seg_mut;
    launch_ctrl_fill_bf16(d_strength_gate_bf16_, strength_, hidden_, compute_stream);
    cached_strength_gate_val_ = strength_;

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
    stats_.resident_weight_bytes = resident_arena_.used();

    // -------------------------------------------------------------------------
    // 3. Red-team VRAM guardrail (Ban #20): 3-tier safe residency under 29.00 GiB.
    //    - S <= 84k (124f):      K_res <= 10 (full resident => 0 B Pinned)
    //    - 84k < S <= 160k (243f): K_res <= 1 (1 resident + 2 streaming slots)
    //    - S > 160k (362f):      K_res == 0 (pure 2-slot + crop_active_stream)
    // -------------------------------------------------------------------------
    const size_t aligned_pkt = align256(block_layout_.total_bytes);

    size_t vram_free = 0;
    size_t vram_total = 0;
    const bool got_vram = (hipMemGetInfo(&vram_free, &vram_total) == hipSuccess && vram_total > 0);
    // Safety headroom covers post-load allocations: init_control_embed + init_branch + safety margin.
    // (DiT weight_arena, lora_bypass_arena, and act_arena are already reflected in steady_used.)
    constexpr size_t kSafetyHeadroomBytes = (1ULL << 30) + (256ULL << 20); // 1.25 GiB floor
    constexpr size_t kGlobalPeakCeiling   = 29696ULL * 1024ULL * 1024ULL;  // 29.00 GiB hard ceiling (Ban #20)
    const size_t effective_headroom =
        std::max<size_t>(kSafetyHeadroomBytes, expected_branch_vram_bytes + (512ULL << 20));
    const size_t used_now = (got_vram && vram_total >= vram_free) ? (vram_total - vram_free) : 0ULL;
    const size_t transient_qscratch = qscratch.dev_arena.capacity();
    const size_t steady_used = (used_now > transient_qscratch) ? (used_now - transient_qscratch) : 0ULL;

    // Estimate sequence tier from caller hints (expected_branch_vram_bytes & force_streaming_slots).
    int32_t est_seq_len = 84000;
    if (expected_branch_vram_bytes > 0) {
        const size_t row_bytes = static_cast<size_t>(std::max<int32_t>(hidden_, 1)) * sizeof(__hip_bfloat16);
        const size_t stream_est_b = (expected_branch_vram_bytes > (256ULL << 20))
            ? (expected_branch_vram_bytes - (256ULL << 20))
            : expected_branch_vram_bytes;
        const size_t est_rows = stream_est_b / std::max<size_t>(row_bytes, 1ULL);
        if (est_rows > 160000ULL) {
            est_seq_len = 160001;
        } else if (est_rows > 84000ULL) {
            est_seq_len = 120000;
        }
    }
    if (force_streaming_slots && est_seq_len <= 84000) {
        est_seq_len = 120000;
    }

    H3ControlNetResidencyPlan res_plan = got_vram
        ? plan_safe_residency(
              est_seq_len, num_blocks_, block_layout_.total_bytes,
              steady_used, effective_headroom, kGlobalPeakCeiling)
        : H3ControlNetResidencyPlan{0, 2, false, 0};
    if (force_streaming_slots && res_plan.k_resident_blocks >= num_blocks_) {
        res_plan = plan_safe_residency(
            std::max<int32_t>(est_seq_len, 120000), num_blocks_, block_layout_.total_bytes,
            steady_used, effective_headroom, kGlobalPeakCeiling);
    }
    const bool allow_full_resident =
        !force_streaming_slots &&
        got_vram &&
        (res_plan.k_resident_blocks == num_blocks_) &&
        (res_plan.streaming_slots == 0) &&
        (vram_free >= static_cast<size_t>(num_blocks_) * aligned_pkt + 4096ULL + effective_headroom);

    const size_t full_10_cap = static_cast<size_t>(num_blocks_) * aligned_pkt + 4096ULL;

    resident_blocks_mode_ = false;
    k_resident_blocks_ = 0;
    pinned_blocks_mode_ = false;
    stats_.convrot_i8_mode = true;

    bool pinned_cache_hit = false;
    if (allow_full_resident && slot_arena_.init(full_10_cap)) {
        d_resident_blocks_.assign(static_cast<size_t>(num_blocks_), nullptr);
        bool all_ok = true;
        for (int32_t k = 0; k < num_blocks_; ++k) {
            d_resident_blocks_[static_cast<size_t>(k)] =
                static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
            if (!d_resident_blocks_[static_cast<size_t>(k)] ||
                !quantize_block_to_gpu_packet(
                    st, k, hidden_, inner_, ffn_, schema_.fc1_swiglu_swapped,
                    fc1_interleaved_, block_layout_, qscratch.stage, qscratch.d_bf16, qscratch.d_q_rm,
                    d_resident_blocks_[static_cast<size_t>(k)], compute_stream, err)) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok || hipStreamSynchronize(compute_stream) != hipSuccess) {
            set_err(err, (err && !err->empty()) ? *err : "Online ConvRot INT8 quantization failed for resident ControlNet blocks");
            release();
            return false;
        }
        qscratch.release();
        resident_blocks_mode_ = true;
        k_resident_blocks_ = num_blocks_;
        block0_preloaded_ = true;
        stats_.resident_blocks_mode = true;
        stats_.pinned_blocks_mode = false;
        stats_.slot_vram_bytes = slot_arena_.used();
        stats_.quant_vram_bytes = slot_arena_.used();
        stats_.pinned_host_bytes = 0;
    } else {
        // Hybrid (K_res resident + 2 streaming slots) OR pure 2-slot INT8 streaming fallback.
        slot_arena_.release();
        d_resident_blocks_.clear();

        const int32_t target_k_res = (got_vram && res_plan.k_resident_blocks > 0 && res_plan.k_resident_blocks < num_blocks_)
            ? res_plan.k_resident_blocks
            : 0;
        const size_t hybrid_cap = static_cast<size_t>(target_k_res + 2) * aligned_pkt + 4096ULL;
        const size_t two_slot_cap = 2ULL * aligned_pkt + 4096ULL;

        const size_t total_host_bytes = static_cast<size_t>(num_blocks_) * block_layout_.total_bytes;
        const size_t mem_avail = query_host_mem_available_bytes();
        constexpr size_t kHostPinnedHeadroomBytes = 8ULL << 30; // Keep >= 8 GiB host RAM free (Swap = 0 B)

        // Red-Team Veto #9: controlled B1->B2 pinned INT8 reuse only when MemAvailable >= 24 GiB.
        {
            auto& cache = shared_pinned_cn_cache();
            std::lock_guard<std::mutex> lk(cache.mu);
            if (cache.ptr != nullptr && !cache.in_use &&
                cache.path == safetensors_path &&
                cache.total_bytes == total_host_bytes &&
                cache.block_total_bytes == block_layout_.total_bytes &&
                cache.num_blocks == num_blocks_ &&
                cache.hidden == hidden_ &&
                cache.inner == inner_ &&
                cache.ffn == ffn_ &&
                cache.fc1_interleaved == fc1_interleaved_ &&
                cache.weight_tiled == block_layout_.weight_tiled &&
                cache.weight_preswizzled == block_layout_.weight_preswizzled) {
                if (mem_avail >= kB1B2PinnedReuseMinMemAvailBytes) {
                    cache.in_use = true;
                    h_blocks_pinned_ = cache.ptr;
                    h_blocks_pinned_bytes_ = cache.total_bytes;
                    pinned_blocks_mode_ = true;
                    borrowed_pinned_blocks_ = true;
                    pinned_cache_hit = true;
                } else {
                    (void)hipHostFree(cache.ptr);
                    cache.ptr = nullptr;
                    cache.path.clear();
                    cache.total_bytes = 0;
                    cache.block_total_bytes = 0;
                    cache.num_blocks = 0;
                }
            }
        }

        if (!pinned_cache_hit) {
            const bool try_full_pinned =
                (mem_avail > 0) &&
                (mem_avail >= total_host_bytes + kHostPinnedHeadroomBytes);

            if (try_full_pinned) {
                void* ptr = nullptr;
                if (hipHostMalloc(&ptr, total_host_bytes, hipHostMallocDefault) == hipSuccess && ptr != nullptr) {
                    h_blocks_pinned_ = static_cast<uint8_t*>(ptr);
                    h_blocks_pinned_bytes_ = total_host_bytes;
                    pinned_blocks_mode_ = true;
                    borrowed_pinned_blocks_ = false;
                }
            }
        }

        if (!pinned_blocks_mode_ || pinned_cache_hit) {
            // Free qscratch (441 MiB) BEFORE allocating slot_arena_ when no block quantization needed.
            if (hipStreamSynchronize(compute_stream) != hipSuccess) {
                set_err(err, "hipStreamSynchronize failed before ControlNet slot allocation");
                release();
                return false;
            }
            qscratch.release();
        }

        int32_t actual_k_res = 0;
        if (target_k_res > 0 && slot_arena_.init(hybrid_cap)) {
            actual_k_res = target_k_res;
        } else {
            slot_arena_.release();
            if (!slot_arena_.init(two_slot_cap)) {
                set_err(err, "Failed allocating 2-slot ControlNet INT8 device arena (~790 MiB)");
                release();
                return false;
            }
            actual_k_res = 0;
        }
        k_resident_blocks_ = actual_k_res;
        if (actual_k_res > 0) {
            d_resident_blocks_.assign(static_cast<size_t>(actual_k_res), nullptr);
            for (int32_t k = 0; k < actual_k_res; ++k) {
                d_resident_blocks_[static_cast<size_t>(k)] =
                    static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
                if (!d_resident_blocks_[static_cast<size_t>(k)]) {
                    set_err(err, "ControlNet hybrid resident block arena alloc failed");
                    release();
                    return false;
                }
            }
        }
        d_slot_[0] = static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
        d_slot_[1] = static_cast<uint8_t*>(slot_arena_.alloc(block_layout_.total_bytes, 256));
        if (!d_slot_[0] || !d_slot_[1]) {
            set_err(err, "ControlNet 2-slot INT8 arena alloc failed");
            release();
            return false;
        }
        stats_.slot_vram_bytes = slot_arena_.used();
        stats_.quant_vram_bytes = slot_arena_.used();

        if (pinned_blocks_mode_) {
            if (pinned_cache_hit) {
                for (int32_t k = 0; k < actual_k_res; ++k) {
                    if (hipMemcpyAsync(d_resident_blocks_[static_cast<size_t>(k)], pinned_block_ptr(k),
                                       block_layout_.total_bytes, hipMemcpyHostToDevice, compute_stream) != hipSuccess) {
                        set_err(err, "H2D copy failed populating hybrid resident ControlNet block " + std::to_string(k));
                        release();
                        return false;
                    }
                }
                if (actual_k_res > 0 && hipStreamSynchronize(compute_stream) != hipSuccess) {
                    set_err(err, "hipStreamSynchronize failed after hybrid resident ControlNet H2D");
                    release();
                    return false;
                }
            } else {
                for (int32_t k = 0; k < num_blocks_; ++k) {
                    uint8_t* dst_dev = (k < actual_k_res) ? d_resident_blocks_[static_cast<size_t>(k)] : d_slot_[0];
                    if (!quantize_block_to_gpu_packet(
                            st, k, hidden_, inner_, ffn_, schema_.fc1_swiglu_swapped,
                            fc1_interleaved_, block_layout_, qscratch.stage, qscratch.d_bf16, qscratch.d_q_rm,
                            dst_dev, compute_stream, err)) {
                        release();
                        return false;
                    }
                    uint8_t* dst_pkt = h_blocks_pinned_ + static_cast<size_t>(k) * block_layout_.total_bytes;
                    if (hipMemcpyAsync(dst_pkt, dst_dev, block_layout_.total_bytes,
                                       hipMemcpyDeviceToHost, compute_stream) != hipSuccess ||
                        hipStreamSynchronize(compute_stream) != hipSuccess) {
                        set_err(err, "D2H copy failed staging INT8 ControlNet block " + std::to_string(k));
                        release();
                        return false;
                    }
                }
                qscratch.release();
            }
            stats_.pinned_host_bytes = h_blocks_pinned_bytes_;
            stats_.pinned_blocks_mode = true;
        } else {
            if (!fallback_st_.open(safetensors_path, err) ||
                !fallback_stage_.init(DoublePinnedStagingBuffer::kDefaultSlotBytes)) {
                set_err(err, "Failed initializing ControlNet INT8 fallback staging buffer");
                release();
                return false;
            }
            if (actual_k_res > 0) {
                for (int32_t k = 0; k < actual_k_res; ++k) {
                    if (!stage_block_to_slot_fallback(k, 0, compute_stream, err) ||
                        hipMemcpyAsync(d_resident_blocks_[static_cast<size_t>(k)], d_slot_[0],
                                       block_layout_.total_bytes, hipMemcpyDeviceToDevice, compute_stream) != hipSuccess) {
                        set_err(err, "Fallback hybrid resident quantization failed for block " + std::to_string(k));
                        release();
                        return false;
                    }
                }
                if (hipStreamSynchronize(compute_stream) != hipSuccess) {
                    set_err(err, "hipStreamSynchronize failed after fallback hybrid resident block staging");
                    release();
                    return false;
                }
            }
            stats_.pinned_host_bytes = 2ULL * fallback_stage_.slot_capacity();
            stats_.pinned_blocks_mode = false;
        }

        // ---------------------------------------------------------------------
        // 4. Create non-blocking ctrl_dma_stream_ + cross-stream HIP events
        // ---------------------------------------------------------------------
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
    }

    const auto t_wt1 = std::chrono::steady_clock::now();
    stats_.weight_stage_ms = std::chrono::duration<double, std::milli>(t_wt1 - t_wt0).count();

    size_t post_vram_free = 0;
    size_t post_vram_total = 0;
    const bool got_post_vram =
        (hipMemGetInfo(&post_vram_free, &post_vram_total) == hipSuccess && post_vram_total > 0);
    const char* mode_str = resident_blocks_mode_
        ? "10-block-INT8-resident"
        : (k_resident_blocks_ > 0 ? "hybrid-res+2slot-INT8-stream" : "2-slot-INT8-stream");
    const char* host_str = resident_blocks_mode_
        ? "none"
        : (pinned_blocks_mode_ ? "pinned_host" : "chunked_stream");
    std::fprintf(
        stderr,
        "[CTRL-VRAM] mode=%s host=%s pinned_cache=%s fc1_interleaved=%d force_streaming_slots=%d expected_branch_mib=%.1f "
        "slot_vram_mib=%.1f resident_mib=%.1f pinned_mib=%.1f vram_free_mib=%.1f\n",
        mode_str, host_str, pinned_cache_hit ? "HIT" : "MISS", fc1_interleaved_ ? 1 : 0,
        force_streaming_slots ? 1 : 0,
        static_cast<double>(expected_branch_vram_bytes) / (1024.0 * 1024.0),
        static_cast<double>(stats_.slot_vram_bytes) / (1024.0 * 1024.0),
        static_cast<double>(stats_.resident_weight_bytes + stats_.adaln_table_bytes) / (1024.0 * 1024.0),
        static_cast<double>(stats_.pinned_host_bytes) / (1024.0 * 1024.0),
        got_post_vram ? (static_cast<double>(post_vram_free) / (1024.0 * 1024.0)) : -1.0);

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
    if (compute_stream != nullptr) {
        last_compute_stream_ = compute_stream;
    }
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

    // P0-6: Store compact F32 patches [N_vid, control_in_dim_ (196)] (~28-79 MiB) + d_ctrl_zero_bias_ [5376].
    // Reuse embed_arena_ in-place when capacity suffices so captured ControlNet HIP graphs stay valid.
    const size_t patch_bytes = static_cast<size_t>(n_vid) * static_cast<size_t>(control_in_dim_) * sizeof(float);
    const size_t zbias_bytes = static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);
    const size_t need_bytes = align256(patch_bytes) + align256(zbias_bytes) + 4096ULL;

    const float* prev_patches = d_ctrl_patches_;
    const __hip_bfloat16* prev_zbias = d_ctrl_zero_bias_;
    bool reused_embed_arena = false;
    if (embed_arena_.capacity() >= need_bytes) {
        if (compute_stream != nullptr) {
            (void)hipStreamSynchronize(compute_stream);
        }
        embed_arena_.reset(0);
        reused_embed_arena = true;
    } else {
        if (compute_stream != nullptr) {
            (void)hipStreamSynchronize(compute_stream);
        }
        embed_arena_.release();
        d_ctrl_patches_ = nullptr;
        d_ctrl_embed_ = nullptr;
        d_ctrl_zero_bias_ = nullptr;
        embed_ready_ = false;
        ++arena_generation_;
        if (!embed_arena_.init(need_bytes)) {
            set_err(err, "Failed allocating embed_arena_ for compact d_ctrl_patches_");
            return false;
        }
    }
    d_ctrl_embed_ = nullptr;
    d_ctrl_patches_ = static_cast<float*>(embed_arena_.alloc(patch_bytes, 256));
    d_ctrl_zero_bias_ = static_cast<__hip_bfloat16*>(embed_arena_.alloc(zbias_bytes, 256));
    if (!d_ctrl_patches_ || !d_ctrl_zero_bias_) {
        embed_arena_.release();
        d_ctrl_patches_ = nullptr;
        d_ctrl_zero_bias_ = nullptr;
        embed_ready_ = false;
        ++arena_generation_;
        set_err(err, "embed_arena_ alloc failed");
        return false;
    }
    if (reused_embed_arena && (d_ctrl_patches_ != prev_patches || d_ctrl_zero_bias_ != prev_zbias)) {
        ++arena_generation_;
    }
    embed_ready_ = false;

    {
        ScopedEmbedTemp tmp;
        const size_t lat_bytes = static_cast<size_t>(c_ctrl) * static_cast<size_t>(t_lat) *
                                 static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat) * sizeof(float);
        const size_t stage_bytes = std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes,
                                                    std::max<size_t>(lat_bytes, 64ULL << 10));
        if (!tmp.stage.init(stage_bytes) ||
            !tmp.dev_arena.init(align256(lat_bytes) + 4096ULL)) {
            set_err(err, "Failed allocating temporary control_latent buffer in init_control_embed");
            return false;
        }
        tmp.d_ctrl_lat = static_cast<float*>(tmp.dev_arena.alloc(lat_bytes, 256));
        if (!tmp.d_ctrl_lat) {
            set_err(err, "ScopedEmbedTemp alloc failed");
            return false;
        }

        if (!tmp.stage.h2d(tmp.d_ctrl_lat, control_latent_host_f32, lat_bytes, compute_stream)) {
            set_err(err, "Pinned H2D failed for control_latent");
            return false;
        }
        launch_patchify_control_latent_f32(
            tmp.d_ctrl_lat, d_ctrl_patches_,
            c_ctrl, t_lat, h_lat, w_lat, h_pad, w_pad,
            kPt, kPh, kPw, control_in_dim_, compute_stream);
        launch_f32_to_bf16(d_control_proj_in_b_, d_ctrl_zero_bias_, hidden_, compute_stream);

        if (hipStreamSynchronize(compute_stream) != hipSuccess) {
            set_err(err, "hipStreamSynchronize failed in init_control_embed");
            return false;
        }
    } // Temporary control_latent buffer freed immediately.

    n_vid_tokens_ = n_vid;
    embed_ready_ = true;
    stats_.embed_vram_bytes = embed_arena_.used();
    const auto t1 = std::chrono::steady_clock::now();
    stats_.embed_precomp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool H3ControlNetGpu::preload_block0(hipStream_t compute_stream, std::string* err) {
    if (!enabled_) return true;
    if (resident_blocks_mode_ || k_resident_blocks_ >= num_blocks_) {
        block0_preloaded_ = true;
        dma_forked_in_step_ = false;
        last_prefetched_slot_ = 0;
        return true;
    }
    if (dma_forked_in_step_) {
        if (!join_dma_on_compute_stream(compute_stream, err)) return false;
    }
    const int32_t first_stream_k = std::max<int32_t>(0, k_resident_blocks_);
    if (pinned_blocks_mode_) {
        if (hipMemcpyAsync(d_slot_[0], pinned_block_ptr(first_stream_k), block_layout_.total_bytes,
                           hipMemcpyHostToDevice, ctrl_dma_stream_) != hipSuccess ||
            hipStreamSynchronize(ctrl_dma_stream_) != hipSuccess) {
            set_err(err, "Failed preloading first streaming ControlNet block into slot[0]");
            return false;
        }
    } else {
        if (!stage_block_to_slot_fallback(first_stream_k, 0, ctrl_dma_stream_, err) ||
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
    if (compute_stream != nullptr) {
        last_compute_stream_ = compute_stream;
    }
    if (!enabled_) {
        if (branch.arena.capacity() > 0) {
            if (compute_stream != nullptr) (void)hipStreamSynchronize(compute_stream);
            branch.release();
            ++arena_generation_;
        }
        return true;
    }
    if (seq_len <= 0 || segments.empty() || num_mod_segments <= 0) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::init_branch");
        return false;
    }

    std::vector<uint8_t> h_non_audio_mask(static_cast<size_t>(seq_len), 1u);
    std::vector<uint8_t> h_row_kind(static_cast<size_t>(seq_len), 0u);
    std::vector<H3ControlNetRowSpan> new_zero_cond_img_spans;
    bool has_video = false;
    int32_t new_video_start = 0;
    int32_t new_video_stop = 0;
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
                new_zero_cond_img_spans.push_back(H3ControlNetRowSpan{s.start, s.stop});
            }
        } else if (kind == H3SegmentKind::Video) {
            if (has_video) {
                set_err(err, "Multiple target Video segments in H3ControlNetGpu::init_branch");
                return false;
            }
            has_video = true;
            new_video_start = s.start;
            new_video_stop = s.stop;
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
    if (embed_ready_ && (new_video_stop - new_video_start) != n_vid_tokens_) {
        set_err(err, "ControlNet video segment length mismatch against d_ctrl_embed_ token count");
        return false;
    }

    // Extract maximal contiguous spans where non_audio_mask == 1 for lossless zero-mask skip.
    std::vector<H3ControlNetRowSpan> new_active_non_audio_spans;
    int32_t new_non_audio_tokens = 0;
    int32_t span_begin = -1;
    for (int32_t r = 0; r < seq_len; ++r) {
        if (h_non_audio_mask[static_cast<size_t>(r)] != 0u) {
            if (span_begin < 0) span_begin = r;
        } else if (span_begin >= 0) {
            new_active_non_audio_spans.push_back(H3ControlNetRowSpan{span_begin, r});
            new_non_audio_tokens += (r - span_begin);
            span_begin = -1;
        }
    }
    if (span_begin >= 0) {
        new_active_non_audio_spans.push_back(H3ControlNetRowSpan{span_begin, seq_len});
        new_non_audio_tokens += (seq_len - span_begin);
    }
    const int32_t new_last_block_q_row_start = new_active_non_audio_spans.empty()
        ? seq_len
        : ((new_active_non_audio_spans.front().start / 128) * 128);

    const size_t stream_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16);
    const size_t mask_bytes = static_cast<size_t>(seq_len) * sizeof(uint8_t);
    const size_t seg_bytes = static_cast<size_t>(num_mod_segments) * sizeof(ModSegment);
    const size_t cap = align256(stream_bytes) + 2ULL * align256(mask_bytes) + align256(seg_bytes) + 4096ULL;

    // P0-6: Reuse branch.arena, h_mod_segments_pinned, and ring events in-place when capacity
    // suffices so sliding-window re-init keeps device pointers stable (0 ControlNet graph UAF).
    bool ring_events_ready = true;
    for (size_t i = 0; i < H3ControlNetBranchState::kModSegRingSlots; ++i) {
        if (branch.mod_seg_ring_events[i] == nullptr) {
            ring_events_ready = false;
            break;
        }
    }
    const bool can_reuse =
        (branch.arena.capacity() >= cap) &&
        (branch.h_mod_segments_pinned != nullptr) &&
        (num_mod_segments <= branch.num_mod_segments) &&
        ring_events_ready;

    const void* prev_ctrl_stream = branch.d_ctrl_stream;
    const void* prev_non_audio_mask = branch.d_non_audio_mask;
    const void* prev_row_kind = branch.d_row_kind;
    const void* prev_mod_segments = branch.d_mod_segments;

    if (compute_stream != nullptr) {
        (void)hipStreamSynchronize(compute_stream);
    }
    for (size_t i = 0; i < H3ControlNetBranchState::kModSegRingSlots; ++i) {
        if (branch.mod_seg_ring_events[i] != nullptr && branch.mod_seg_ring_in_flight[i]) {
            (void)hipEventSynchronize(branch.mod_seg_ring_events[i]);
            branch.mod_seg_ring_in_flight[i] = false;
        }
    }

    if (can_reuse) {
        branch.arena.reset(0);
        branch.mod_seg_ring_cursor = 0;
    } else {
        branch.release();
        ++arena_generation_;
        if (!branch.arena.init(cap)) {
            set_err(err, "Failed allocating H3ControlNetBranchState device arena");
            branch.release();
            return false;
        }
    }

    branch.d_ctrl_stream = static_cast<__hip_bfloat16*>(branch.arena.alloc(stream_bytes, 256));
    branch.d_non_audio_mask = static_cast<uint8_t*>(branch.arena.alloc(mask_bytes, 256));
    branch.d_row_kind = static_cast<uint8_t*>(branch.arena.alloc(mask_bytes, 256));
    branch.d_mod_segments = static_cast<ModSegment*>(branch.arena.alloc(seg_bytes, 256));
    if (!branch.d_ctrl_stream || !branch.d_non_audio_mask || !branch.d_row_kind || !branch.d_mod_segments) {
        set_err(err, "Branch arena sub-allocation failed");
        branch.release();
        ++arena_generation_;
        return false;
    }
    if (can_reuse &&
        (branch.d_ctrl_stream != prev_ctrl_stream ||
         branch.d_non_audio_mask != prev_non_audio_mask ||
         branch.d_row_kind != prev_row_kind ||
         branch.d_mod_segments != prev_mod_segments)) {
        ++arena_generation_;
    }

    if (!can_reuse) {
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
    }

    PinnedStagingBuffer stage;
    if (!stage.init(std::max<size_t>(mask_bytes, 64ULL << 10)) ||
        !stage.h2d(branch.d_non_audio_mask, h_non_audio_mask.data(), mask_bytes, compute_stream) ||
        !stage.h2d(branch.d_row_kind, h_row_kind.data(), mask_bytes, compute_stream)) {
        set_err(err, "Pinned H2D failed uploading ControlNet branch masks");
        branch.release();
        ++arena_generation_;
        return false;
    }

    branch.zero_cond_img_spans = std::move(new_zero_cond_img_spans);
    branch.active_non_audio_spans = std::move(new_active_non_audio_spans);
    branch.video_start = new_video_start;
    branch.video_stop = new_video_stop;
    branch.non_audio_tokens = new_non_audio_tokens;
    branch.last_block_q_row_start = new_last_block_q_row_start;
    branch.seq_len = seq_len;
    branch.num_mod_segments = num_mod_segments;
    branch.ready = true;

    if (!block0_preloaded_) {
        if (!preload_block0(compute_stream, err)) {
            branch.release();
            ++arena_generation_;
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
    std::string* err,
    const int32_t* d_perm_idx_opt)
{
    if (compute_stream != nullptr) {
        last_compute_stream_ = compute_stream;
    }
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

    // Lazy video patch projection (VR-03 Non-Overlap Law):
    //   - c_init lives in slab1 (shared_block_ws.attn_out_bf16).
    //   - act_q_i8 lives at shared_block_ws.act_q_i8 inside slab0.
    //   - Project compact F32 patches d_ctrl_patches_ [N_vid, control_in_dim_] per chunk into a
    //     STRICTLY DISJOINT region of slab0 (never overlapping [act_q_i8, act_q_i8 + act_q_bytes)).
    if (!d_ctrl_patches_ || !d_ctrl_zero_bias_) {
        set_err(err, "H3ControlNetGpu::before_block0 missing compact d_ctrl_patches_");
        return false;
    }
    const int32_t ws_max_chunk = shared_block_ws.chunked_attn
        ? ((shared_block_ws.attn_chunk_tokens > 0)
               ? shared_block_ws.attn_chunk_tokens
               : std::min(shared_block_ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows))
        : shared_block_ws.max_s;
    const int32_t hard_cap_chunk = std::min<int32_t>({S, ws_max_chunk, 8192});

    auto* slab0_base = shared_block_ws.ho_slab0_base
        ? shared_block_ws.ho_slab0_base
        : (shared_block_ws.proj_out_bf16
               ? reinterpret_cast<uint8_t*>(shared_block_ws.proj_out_bf16)
               : reinterpret_cast<uint8_t*>(shared_block_ws.qkv_bf16));
    auto* act_q_base = reinterpret_cast<uint8_t*>(shared_block_ws.act_q_i8);
    const size_t slab0_total = shared_block_ws.ho_slab0_bytes;
    const bool has_perm = (d_perm_idx_opt != nullptr);
    const size_t per_row_bytes =
        static_cast<size_t>(hidden_) * sizeof(float) +
        static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16) +
        (has_perm ? (static_cast<size_t>(control_in_dim_) * sizeof(float)) : 0ULL);

    // Prefer slab0 prefix strictly before act_q_i8; if act_q_i8 sits at slab0 head, use slab0 tail after act_q_i8.
    uint8_t* scratch_base = nullptr;
    int32_t chunk = 0;
    const size_t prefix_avail = (slab0_base != nullptr && act_q_base > slab0_base)
        ? static_cast<size_t>(act_q_base - slab0_base)
        : 0ULL;
    if (prefix_avail >= per_row_bytes + 768ULL) {
        scratch_base = slab0_base;
        const int32_t fit = static_cast<int32_t>((prefix_avail - 768ULL) / per_row_bytes);
        chunk = std::min<int32_t>(hard_cap_chunk, fit);
        if (chunk >= 128) chunk &= ~127;
    } else if (slab0_base != nullptr && slab0_total > 0ULL && act_q_base >= slab0_base) {
        const size_t act_off = static_cast<size_t>(act_q_base - slab0_base);
        for (int32_t cand = hard_cap_chunk; cand >= 1; ) {
            const size_t act_q_b = align256(
                static_cast<size_t>(kernels::tiled_a_padded_rows(cand)) *
                static_cast<size_t>(std::max(hidden_, inner_)));
            const size_t tail_off = act_off + act_q_b;
            const size_t need_b =
                align256(static_cast<size_t>(cand) * static_cast<size_t>(hidden_) * sizeof(float)) +
                align256(static_cast<size_t>(cand) * static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16)) +
                (has_perm ? align256(static_cast<size_t>(cand) * static_cast<size_t>(control_in_dim_) * sizeof(float)) : 0ULL);
            if (tail_off + need_b <= slab0_total) {
                scratch_base = slab0_base + tail_off;
                chunk = cand;
                break;
            }
            cand = (cand > 128) ? ((cand / 2) & ~127) : (cand / 2);
        }
    }
    if (!scratch_base || chunk <= 0) {
        set_err(err, "Insufficient disjoint slab0 scratch for lazy ControlNet patch projection (VR-03)");
        return false;
    }

    const size_t proj_f32_bytes = align256(static_cast<size_t>(chunk) * static_cast<size_t>(hidden_) * sizeof(float));
    const size_t embed_bf16_bytes = align256(static_cast<size_t>(chunk) * static_cast<size_t>(hidden_) * sizeof(__hip_bfloat16));
    auto* d_proj_f32 = reinterpret_cast<float*>(scratch_base);
    auto* d_embed_bf16 = reinterpret_cast<__hip_bfloat16*>(scratch_base + proj_f32_bytes);
    auto* d_perm_patch_f32 = has_perm
        ? reinterpret_cast<float*>(scratch_base + proj_f32_bytes + embed_bf16_bytes)
        : nullptr;
    __hip_bfloat16* d_c_init = shared_block_ws.attn_out_bf16;

    for (int32_t r0 = 0; r0 < S; r0 += chunk) {
        const int32_t c_len = std::min(chunk, S - r0);
        if (!has_perm) {
            const int32_t v_start = std::max(r0, branch.video_start);
            const int32_t v_stop = std::min(r0 + c_len, branch.video_stop);
            const int32_t vid_len = (v_stop > v_start) ? (v_stop - v_start) : 0;
            const int32_t vid_base = (vid_len > 0) ? (v_start - branch.video_start) : 0;
            if (vid_len > 0) {
                if (vid_base < 0 || vid_base + vid_len > n_vid_tokens_) {
                    set_err(err, "Video slice out of bounds in H3ControlNetGpu::before_block0");
                    return false;
                }
                if (!blas.linear_f32(
                        d_ctrl_patches_ + static_cast<int64_t>(vid_base) * control_in_dim_,
                        d_control_proj_in_w_, d_control_proj_in_b_, d_proj_f32,
                        vid_len, hidden_, control_in_dim_, compute_stream, err)) {
                    return false;
                }
                launch_f32_to_bf16(
                    d_proj_f32, d_embed_bf16,
                    static_cast<int64_t>(vid_len) * hidden_, compute_stream);
            }
            launch_ctrl_scatter_init_stream_bf16(
                d_h_work, d_embed_bf16, d_ctrl_zero_bias_, branch.d_row_kind,
                d_c_init, c_len, hidden_, r0, branch.video_start,
                compute_stream, /*d_perm_idx=*/nullptr, /*embed_base_vid_row=*/vid_base);
        } else {
            launch_ctrl_gather_perm_patches_f32(
                d_ctrl_patches_, branch.d_row_kind, d_perm_idx_opt, d_perm_patch_f32,
                c_len, control_in_dim_, r0, branch.video_start, n_vid_tokens_, compute_stream);
            if (!blas.linear_f32(
                    d_perm_patch_f32, d_control_proj_in_w_, d_control_proj_in_b_, d_proj_f32,
                    c_len, hidden_, control_in_dim_, compute_stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                d_proj_f32, d_embed_bf16,
                static_cast<int64_t>(c_len) * hidden_, compute_stream);
            launch_ctrl_scatter_init_stream_bf16(
                d_h_work, d_embed_bf16, d_ctrl_zero_bias_, branch.d_row_kind,
                d_c_init, c_len, hidden_, r0, /*video_start=*/r0,
                compute_stream, /*d_perm_idx=*/nullptr, /*embed_base_vid_row=*/0);
        }
        kernels::launch_convrot_quant_i8(
            d_c_init, shared_block_ws.act_q_i8, shared_block_ws.act_scale_f32,
            c_len, hidden_, before_proj_w_.convrot_group,
            /*apply_silu=*/false, /*tiled_a=*/before_proj_w_.weight_tiled, compute_stream,
            /*in_row_stride_elems=*/0, /*preswizzle_a=*/before_proj_w_.weight_preswizzled);
        kernels::launch_gemm_i8_bf16(
            shared_block_ws.act_q_i8, before_proj_w_, shared_block_ws.act_scale_f32,
            branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_,
            c_len, /*a_tiled=*/before_proj_w_.weight_tiled, compute_stream,
            nullptr, /*a_preswizzled=*/before_proj_w_.weight_preswizzled);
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
    std::string* err,
    const int32_t* d_perm_idx_opt)
{
    return before_block0(branch(is_uncond), d_h_work, shared_block_ws, blas, compute_stream, err, d_perm_idx_opt);
}

bool H3ControlNetGpu::forward_block_body_standard(
    int32_t ctrl_idx,
    const StreamedBlockView& bw,
    H3ControlNetBranchState& branch,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const float* d_topk_ratio,
    hipStream_t compute_stream,
    std::string* err,
    bool reuse_base_spark_mask) const
{
    (void)err;
    const int32_t S = branch.seq_len;
    const bool is_last_block = (ctrl_idx == num_blocks_ - 1);
    if (is_last_block && branch.active_non_audio_spans.empty()) {
        return true;
    }
    const int32_t q_row_start = is_last_block ? branch.last_block_q_row_start : 0;
    const auto& norms = resident_norms_[static_cast<size_t>(ctrl_idx)];
    const auto adaln = ctrl_adaln_table_.layer_ptrs(ctrl_idx);

    // 1. Fused Norm1 + Segmented AdaLN Modulation + ConvRot(G=256) + INT8 Quant -> QKV INT8 WMMA GEMM
    kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
        branch.d_ctrl_stream, norms.norm1_w, adaln[0], adaln[1],
        branch.d_mod_segments, branch.num_mod_segments,
        ws.act_q_i8, ws.act_scale_f32,
        S, hidden_, bw.qkv.convrot_group, norm_eps_,
        /*tiled_a=*/bw.qkv.weight_tiled, compute_stream, /*row_offset=*/0,
        /*preswizzle_a=*/bw.qkv.weight_preswizzled);
    kernels::launch_gemm_i8_bf16(
        ws.act_q_i8, bw.qkv, ws.act_scale_f32, ws.qkv_bf16,
        S, /*a_tiled=*/bw.qkv.weight_tiled, compute_stream, nullptr,
        /*a_preswizzled=*/bw.qkv.weight_preswizzled);

    // 2. Per-head QK RMSNorm + 3-axis Split-Half RoPE (+ 1-pass Q/KV quant & stats when D == 128)
    kernels::SparkExecOpts sopts{};
    sopts.d_topk_ratio = d_topk_ratio;
    sopts.exact_stride_cap = ws.exact_stride_cap;
    sopts.reuse_exact_mask = (use_spark && reuse_base_spark_mask && ws.preserve_spark_mask);
    if (head_dim_ == 128) {
        kernels::launch_qk_rmsnorm_rope_quant_stats(
            ws.qkv_bf16, norms.q_norm_w, norms.k_norm_w, d_cos, d_sin,
            ws.attn_workspace, S, num_heads_, head_dim_, rot_dim_, qk_norm_eps_,
            /*write_q_blk_mean=*/use_spark, compute_stream, q_row_start);
        sopts.q_already_quantized = true;
        sopts.kv_stats_ready = true;
    } else {
        kernels::launch_qk_rmsnorm_rope_split_half_inplace(
            ws.qkv_bf16, norms.q_norm_w, norms.k_norm_w, d_cos, d_sin,
            S, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
    }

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
            spark_sink_kv0, spark_sink_kv1, /*include_tail=*/true,
            compute_stream, q_row_start, &sopts);
    } else {
        kernels::launch_attn_dense_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, num_heads_, head_dim_, attn_scale,
            compute_stream, q_row_start, &sopts);
    }

    // 4. Out Projection (ConvRot INT8 + Fused Segmented Gated Residual 1)
    //    On final block (k == num_blocks - 1), losslessly skip pure-audio zero-mask spans.
    auto run_out_span = [&](int32_t span_start, int32_t span_stop) {
        const int32_t len = span_stop - span_start;
        if (len <= 0) return;
        const __hip_bfloat16* attn_ptr = ws.attn_out_bf16 + static_cast<int64_t>(span_start) * inner_;
        __hip_bfloat16* x_ptr = branch.d_ctrl_stream + static_cast<int64_t>(span_start) * hidden_;
        kernels::launch_convrot_quant_i8(
            attn_ptr, ws.act_q_i8, ws.act_scale_f32,
            len, inner_, bw.out.convrot_group,
            /*apply_silu=*/false, /*tiled_a=*/bw.out.weight_tiled, compute_stream,
            /*in_row_stride_elems=*/0, /*preswizzle_a=*/bw.out.weight_preswizzled);
        const kernels::GemmFusedGatedResidualDesc out_res{
            x_ptr, adaln[2], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/span_start
        };
        kernels::launch_gemm_i8_bf16(
            ws.act_q_i8, bw.out, ws.act_scale_f32, nullptr,
            len, /*a_tiled=*/bw.out.weight_tiled, compute_stream, &out_res,
            /*a_preswizzled=*/bw.out.weight_preswizzled);
    };
    if (is_last_block) {
        for (const auto& sp : branch.active_non_audio_spans) {
            run_out_span(sp.start, sp.stop);
        }
    } else {
        run_out_span(0, S);
    }

    // 5. INT8 PairedSwiGLU MLP + Fused Segmented Gated Residual 2 (zero extra VRAM)
    const int32_t chunk_s = (ws.mlp_chunk_tokens > 0 && ws.mlp_chunk_tokens < S) ? ws.mlp_chunk_tokens : S;
    const bool run_paired = ws.use_paired_swiglu && ((ffn_ & 127) == 0) && ((hidden_ & 63) == 0);
    const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn_)
                                   ? static_cast<int64_t>(ws.fc1_row_stride)
                                   : (2LL * static_cast<int64_t>(ffn_));
    const int64_t mid_stride = ((ffn_ % 4096) == 0)
                                   ? static_cast<int64_t>(ffn_ + 128)
                                   : static_cast<int64_t>(ffn_);

    int8_t* mlp_q_i8 = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
    auto run_mlp_span = [&](int32_t span_start, int32_t span_stop) {
        for (int32_t r0 = span_start; r0 < span_stop; r0 += chunk_s) {
            const int32_t c_len = std::min(chunk_s, span_stop - r0);
            __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm2_w, adaln[3], adaln[4],
                branch.d_mod_segments, branch.num_mod_segments,
                mlp_q_i8, ws.act_scale_f32,
                c_len, hidden_, bw.fc1.convrot_group, norm_eps_,
                /*tiled_a=*/bw.fc1.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/bw.fc1.weight_preswizzled);
            if (run_paired) {
                kernels::launch_gemm_i8_paired_swiglu_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/mid_stride,
                    /*interleaved_gate_up=*/fc1_interleaved_,
                    /*d_runtime_m=*/nullptr,
                    /*nt_store_out=*/(c_len >= 16384));
                kernels::launch_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*apply_silu=*/false, /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/mid_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            } else {
                kernels::launch_gemm_i8_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream, nullptr,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/fc1_stride);
                if (fc1_interleaved_) {
                    kernels::launch_deinterleave_bf16_rows_64_inplace(
                        ws.fc1_bf16, c_len, ffn_, fc1_stride, compute_stream);
                }
                kernels::launch_fused_swiglu_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/fc1_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            }
            const kernels::GemmFusedGatedResidualDesc mlp_res{
                x_chunk, adaln[5], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/r0
            };
            kernels::launch_gemm_i8_bf16(
                mlp_q_i8, bw.fc2, ws.act_scale_f32, nullptr,
                c_len, /*a_tiled=*/bw.fc2.weight_tiled, compute_stream, &mlp_res,
                /*a_preswizzled=*/bw.fc2.weight_preswizzled);
        }
    };
    if (is_last_block) {
        for (const auto& sp : branch.active_non_audio_spans) {
            run_mlp_span(sp.start, sp.stop);
        }
    } else {
        run_mlp_span(0, S);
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
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const float* d_topk_ratio,
    hipStream_t compute_stream,
    std::string* err,
    bool reuse_base_spark_mask) const
{
    const int32_t S = branch.seq_len;
    const bool is_last_block = (ctrl_idx == num_blocks_ - 1);
    if (is_last_block && branch.active_non_audio_spans.empty()) {
        return true;
    }
    const int32_t half_rot = rot_dim_ / 2;
    const int32_t attn_chunk = (ws.attn_chunk_tokens > 0)
        ? ws.attn_chunk_tokens
        : std::min(ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows);
    const int32_t n_chunks = (S + attn_chunk - 1) / attn_chunk;
    if (n_chunks <= 0 || n_chunks > 128) {
        set_err(err, "Invalid chunk count in H3ControlNetGpu::forward_block_body_chunked");
        return false;
    }
    const int32_t slots_per_chunk = std::max<int32_t>(1, 128 / n_chunks);
    void* kv_workspace = ws.attn_workspace;

    const auto& norms = resident_norms_[static_cast<size_t>(ctrl_idx)];
    const auto adaln = ctrl_adaln_table_.layer_ptrs(ctrl_idx);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    // Zero-copy 128-row-aligned slices of QKV INT8 weight: eliminates 3.0x full-QKV recomputation!
    const QuantWeightView w_q  = slice_quant_weight_rows(bw.qkv, 0, inner_);
    const QuantWeightView w_k  = slice_quant_weight_rows(bw.qkv, inner_, inner_);
    const QuantWeightView w_v  = slice_quant_weight_rows(bw.qkv, 2 * inner_, inner_);
    const QuantWeightView w_kv = slice_quant_weight_rows(bw.qkv, inner_, 2 * inner_);
    const bool can_slice_qkv =
        (w_q.qdata != nullptr && w_k.qdata != nullptr && w_v.qdata != nullptr && w_kv.qdata != nullptr);
    const bool use_stage_k = can_slice_qkv && (ws.stage_k_bf16 != nullptr);

    if (use_stage_k) {
        // Mode 1 (S <= 170k): 1x Norm1+ConvRot in Pass 1 for (w_v + w_k), 1.0x K-RoPE staged in ws.stage_k_bf16,
        // then w_v in Pass 2 and w_q in Pass 3 -> 1.33x sliced GEMM (down from 3.0x full QKV, 0 extra VRAM).
        __hip_bfloat16* v_chunk_buf = ws.attn_out_bf16;
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;
            __hip_bfloat16* k_dst = ws.stage_k_bf16 + static_cast<int64_t>(r0) * inner_;

            // Single Norm1 + AdaLN + ConvRot INT8 quant shared by both w_v and w_k!
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, w_v.convrot_group, norm_eps_,
                /*tiled_a=*/w_v.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_v.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, w_v, ws.act_scale_f32, v_chunk_buf,
                c_len, /*a_tiled=*/w_v.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/w_v.weight_preswizzled);
            kernels::launch_attn_kv_stats_chunk(
                v_chunk_buf, v_chunk_buf, static_cast<int64_t>(inner_),
                kv_workspace, c_len, num_heads_, head_dim_,
                ci * slots_per_chunk, slots_per_chunk, compute_stream);

            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, w_k, ws.act_scale_f32, k_dst,
                c_len, /*a_tiled=*/w_k.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/w_k.weight_preswizzled);
            if (head_dim_ == 128) {
                kernels::launch_single_k_rmsnorm_rope_stats_chunk(
                    k_dst, static_cast<int64_t>(inner_), norms.k_norm_w, cos_chunk, sin_chunk,
                    kv_workspace, c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_,
                    ci * slots_per_chunk, slots_per_chunk, compute_stream);
            } else {
                kernels::launch_single_rmsnorm_rope_split_half_inplace(
                    k_dst, static_cast<int64_t>(inner_), norms.k_norm_w, cos_chunk, sin_chunk,
                    c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
                kernels::launch_attn_kv_stats_chunk(
                    k_dst, v_chunk_buf, static_cast<int64_t>(inner_),
                    kv_workspace, c_len, num_heads_, head_dim_,
                    ci * slots_per_chunk, slots_per_chunk, compute_stream);
            }
        }
        kernels::launch_attn_kv_reduce_stats(
            kv_workspace, S, num_heads_, head_dim_, n_chunks * slots_per_chunk, compute_stream);

        // KV Pass 2: w_v + quantize staged K_rope & V into kv_workspace
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const __hip_bfloat16* k_src = ws.stage_k_bf16 + static_cast<int64_t>(r0) * inner_;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, w_v.convrot_group, norm_eps_,
                /*tiled_a=*/w_v.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_v.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, w_v, ws.act_scale_f32, v_chunk_buf,
                c_len, /*a_tiled=*/w_v.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/w_v.weight_preswizzled);
            kernels::launch_attn_preprocess_kv_chunk(
                k_src, v_chunk_buf, static_cast<int64_t>(inner_),
                kv_workspace, c_len, S, num_heads_, head_dim_,
                r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    } else if (can_slice_qkv) {
        // Mode 2 (S > 170k, zero stage_k): sliced w_kv (2/3) x2 + w_q (1/3) = 1.67x (down from 3.0x).
        const int64_t kv_stride = 2 * static_cast<int64_t>(inner_);
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, w_kv.convrot_group, norm_eps_,
                /*tiled_a=*/w_kv.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_kv.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, w_kv, ws.act_scale_f32, ws.qkv_bf16,
                c_len, /*a_tiled=*/w_kv.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/w_kv.weight_preswizzled);
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16, kv_stride, norms.k_norm_w, cos_chunk, sin_chunk,
                c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
            kernels::launch_attn_kv_stats_chunk(
                ws.qkv_bf16, ws.qkv_bf16 + inner_, kv_stride,
                kv_workspace, c_len, num_heads_, head_dim_,
                ci * slots_per_chunk, slots_per_chunk, compute_stream);
        }
        kernels::launch_attn_kv_reduce_stats(
            kv_workspace, S, num_heads_, head_dim_, n_chunks * slots_per_chunk, compute_stream);

        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, w_kv.convrot_group, norm_eps_,
                /*tiled_a=*/w_kv.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_kv.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, w_kv, ws.act_scale_f32, ws.qkv_bf16,
                c_len, /*a_tiled=*/w_kv.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/w_kv.weight_preswizzled);
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16, kv_stride, norms.k_norm_w, cos_chunk, sin_chunk,
                c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
            kernels::launch_attn_preprocess_kv_chunk(
                ws.qkv_bf16, ws.qkv_bf16 + inner_, kv_stride,
                kv_workspace, c_len, S, num_heads_, head_dim_,
                r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    } else {
        // Non-128-multiple inner fallback (dynamic model decoupling)
        const int64_t qkv_stride = 3 * static_cast<int64_t>(inner_);
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, bw.qkv.convrot_group, norm_eps_,
                /*tiled_a=*/bw.qkv.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/bw.qkv.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, bw.qkv, ws.act_scale_f32, ws.qkv_bf16,
                c_len, /*a_tiled=*/bw.qkv.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/bw.qkv.weight_preswizzled);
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
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            const int32_t r0 = ci * attn_chunk;
            const int32_t c_len = std::min(attn_chunk, S - r0);
            const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
            const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, bw.qkv.convrot_group, norm_eps_,
                /*tiled_a=*/bw.qkv.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/bw.qkv.weight_preswizzled);
            kernels::launch_gemm_i8_bf16(
                ws.act_q_i8, bw.qkv, ws.act_scale_f32, ws.qkv_bf16,
                c_len, /*a_tiled=*/bw.qkv.weight_tiled, compute_stream, nullptr,
                /*a_preswizzled=*/bw.qkv.weight_preswizzled);
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16 + inner_, qkv_stride, norms.k_norm_w, cos_chunk, sin_chunk,
                c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
            kernels::launch_attn_preprocess_kv_chunk(
                ws.qkv_bf16 + inner_, ws.qkv_bf16 + 2 * inner_, qkv_stride,
                kv_workspace, c_len, S, num_heads_, head_dim_,
                r0, /*write_block_stats=*/use_spark, compute_stream);
        }
    }

    // Q Pass 3: sliced w_q + fused Q-RoPE-Quant + Attention + OutProj + Fused Residual 1
    const size_t q_buf_bytes = can_slice_qkv
        ? align256(static_cast<size_t>(attn_chunk) * static_cast<size_t>(inner_) * sizeof(__hip_bfloat16))
        : align256(static_cast<size_t>(attn_chunk) * 3ULL * static_cast<size_t>(inner_) * sizeof(__hip_bfloat16));
    void* q_workspace = reinterpret_cast<uint8_t*>(ws.qkv_bf16) + q_buf_bytes;
    const int64_t q_stride = can_slice_qkv ? static_cast<int64_t>(inner_) : (3 * static_cast<int64_t>(inner_));
    const QuantWeightView& q_weight = can_slice_qkv ? w_q : bw.qkv;

    auto chunk_overlaps_non_audio = [&](int32_t c_start, int32_t c_stop) -> bool {
        for (const auto& sp : branch.active_non_audio_spans) {
            if (sp.start < c_stop && sp.stop > c_start) return true;
        }
        return false;
    };

    for (int32_t r0 = 0; r0 < S; r0 += attn_chunk) {
        const int32_t c_len = std::min(attn_chunk, S - r0);
        if (is_last_block && !chunk_overlaps_non_audio(r0, r0 + c_len)) {
            continue; // Losslessly skip pure-audio Q/Attn/Out chunks on final block (k == num_blocks - 1)
        }
        __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
        const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_chunk, norms.norm1_w, adaln[0], adaln[1],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.act_q_i8, ws.act_scale_f32,
            c_len, hidden_, q_weight.convrot_group, norm_eps_,
            /*tiled_a=*/q_weight.weight_tiled, compute_stream, /*row_offset=*/r0,
            /*preswizzle_a=*/q_weight.weight_preswizzled);
        kernels::launch_gemm_i8_bf16(
            ws.act_q_i8, q_weight, ws.act_scale_f32, ws.qkv_bf16,
            c_len, /*a_tiled=*/q_weight.weight_tiled, compute_stream, nullptr,
            /*a_preswizzled=*/q_weight.weight_preswizzled);

        kernels::SparkExecOpts chunk_opts{};
        chunk_opts.d_topk_ratio = d_topk_ratio;
        chunk_opts.exact_stride_cap = ws.exact_stride_cap;
        chunk_opts.reuse_exact_mask = (use_spark && reuse_base_spark_mask && ws.preserve_spark_mask);
        if (head_dim_ == 128) {
            kernels::launch_single_q_rmsnorm_rope_quant(
                ws.qkv_bf16, q_stride, norms.q_norm_w, cos_chunk, sin_chunk, q_workspace,
                c_len, S, num_heads_, head_dim_, rot_dim_, qk_norm_eps_,
                /*write_q_blk_mean=*/use_spark, compute_stream);
            chunk_opts.q_already_quantized = true;
        } else {
            kernels::launch_single_rmsnorm_rope_split_half_inplace(
                ws.qkv_bf16, q_stride, norms.q_norm_w, cos_chunk, sin_chunk,
                c_len, num_heads_, head_dim_, rot_dim_, qk_norm_eps_, compute_stream);
        }
        if (use_spark) {
            kernels::launch_attn_spark_wmma_qchunk(
                ws.qkv_bf16, q_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                c_len, S, num_heads_, head_dim_, attn_scale, spark_topk,
                spark_sink_kv0, spark_sink_kv1, /*include_tail=*/true,
                /*qb_diag_offset=*/r0 / 64, compute_stream, &chunk_opts);
        } else {
            kernels::launch_attn_dense_wmma_qchunk(
                ws.qkv_bf16, q_stride, kv_workspace, q_workspace, ws.attn_out_bf16,
                c_len, S, num_heads_, head_dim_, attn_scale, compute_stream, &chunk_opts);
        }
        kernels::launch_convrot_quant_i8(
            ws.attn_out_bf16, ws.act_q_i8, ws.act_scale_f32,
            c_len, inner_, bw.out.convrot_group,
            /*apply_silu=*/false, /*tiled_a=*/bw.out.weight_tiled, compute_stream,
            /*in_row_stride_elems=*/0, /*preswizzle_a=*/bw.out.weight_preswizzled);
        const kernels::GemmFusedGatedResidualDesc out_res{
            x_chunk, adaln[2], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/r0
        };
        kernels::launch_gemm_i8_bf16(
            ws.act_q_i8, bw.out, ws.act_scale_f32, nullptr,
            c_len, /*a_tiled=*/bw.out.weight_tiled, compute_stream, &out_res,
            /*a_preswizzled=*/bw.out.weight_preswizzled);
    }

    // Chunked INT8 PairedSwiGLU MLP + Fused Residual 2 (kv_workspace no longer live)
    const int32_t mlp_chunk = (ws.mlp_chunk_tokens > 0 && ws.mlp_chunk_tokens < S)
                                  ? ws.mlp_chunk_tokens
                                  : attn_chunk;
    const bool run_paired = ws.use_paired_swiglu && ((ffn_ & 127) == 0) && ((hidden_ & 63) == 0);
    const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn_)
                                   ? static_cast<int64_t>(ws.fc1_row_stride)
                                   : (2LL * static_cast<int64_t>(ffn_));
    const int64_t mid_stride = ((ffn_ % 4096) == 0)
                                   ? static_cast<int64_t>(ffn_ + 128)
                                   : static_cast<int64_t>(ffn_);

    int8_t* mlp_q_i8 = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
    auto run_mlp_span = [&](int32_t span_start, int32_t span_stop) {
        for (int32_t r0 = span_start; r0 < span_stop; r0 += mlp_chunk) {
            const int32_t c_len = std::min(mlp_chunk, span_stop - r0);
            __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;

            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm2_w, adaln[3], adaln[4],
                branch.d_mod_segments, branch.num_mod_segments,
                mlp_q_i8, ws.act_scale_f32,
                c_len, hidden_, bw.fc1.convrot_group, norm_eps_,
                /*tiled_a=*/bw.fc1.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/bw.fc1.weight_preswizzled);
            if (run_paired) {
                kernels::launch_gemm_i8_paired_swiglu_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/mid_stride,
                    /*interleaved_gate_up=*/fc1_interleaved_,
                    /*d_runtime_m=*/nullptr,
                    /*nt_store_out=*/(c_len >= 16384));
                kernels::launch_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*apply_silu=*/false, /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/mid_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            } else {
                kernels::launch_gemm_i8_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream, nullptr,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/fc1_stride);
                if (fc1_interleaved_) {
                    kernels::launch_deinterleave_bf16_rows_64_inplace(
                        ws.fc1_bf16, c_len, ffn_, fc1_stride, compute_stream);
                }
                kernels::launch_fused_swiglu_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/fc1_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            }
            const kernels::GemmFusedGatedResidualDesc mlp_res{
                x_chunk, adaln[5], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/r0
            };
            kernels::launch_gemm_i8_bf16(
                mlp_q_i8, bw.fc2, ws.act_scale_f32, nullptr,
                c_len, /*a_tiled=*/bw.fc2.weight_tiled, compute_stream, &mlp_res,
                /*a_preswizzled=*/bw.fc2.weight_preswizzled);
        }
    };
    if (is_last_block) {
        for (const auto& sp : branch.active_non_audio_spans) {
            run_mlp_span(sp.start, sp.stop);
        }
    } else {
        run_mlp_span(0, S);
    }
    return true;
}

bool H3ControlNetGpu::forward_block_body_head_outer(
    int32_t ctrl_idx,
    const StreamedBlockView& bw,
    H3ControlNetBranchState& branch,
    const float* d_cos,
    const float* d_sin,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1,
    const float* d_topk_ratio,
    hipStream_t compute_stream,
    std::string* err,
    bool reuse_base_spark_mask) const
{
    if (!ws.use_head_outer_1x || !ws.ho_slab0_base || !ws.ho_kv_stats_aux || !ws.ho_q_workspace ||
        head_dim_ != 128 || (inner_ & 127) != 0) {
        return forward_block_body_chunked(
            ctrl_idx, bw, branch, d_cos, d_sin, ws,
            use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
            d_topk_ratio, compute_stream, err, reuse_base_spark_mask);
    }
    const QuantWeightView w_q = slice_quant_weight_rows(bw.qkv, 0, inner_);
    const QuantWeightView w_k = slice_quant_weight_rows(bw.qkv, inner_, inner_);
    const QuantWeightView w_v = slice_quant_weight_rows(bw.qkv, 2 * inner_, inner_);
    if (!w_q.qdata || !w_k.qdata || !w_v.qdata) {
        return forward_block_body_chunked(
            ctrl_idx, bw, branch, d_cos, d_sin, ws,
            use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
            d_topk_ratio, compute_stream, err, reuse_base_spark_mask);
    }

    const int32_t S = branch.seq_len;
    const bool is_last_block = (ctrl_idx == num_blocks_ - 1);
    if (is_last_block && branch.active_non_audio_spans.empty()) {
        return true;
    }
    const int32_t H = num_heads_;
    const int32_t D = head_dim_;
    const int32_t half_rot = rot_dim_ / 2;
    const auto& norms = resident_norms_[static_cast<size_t>(ctrl_idx)];
    const auto adaln = ctrl_adaln_table_.layer_ptrs(ctrl_idx);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    const kernels::AttnKvWsOffsets ko = kernels::compute_attn_kv_ws_offsets(S, H, D);
    const int32_t kv_micro = std::max<int32_t>(
        256, (ws.ho_kv_micro_chunk > 0 ? (ws.ho_kv_micro_chunk & ~127) : 16512));
    const int32_t q_super_cap = std::max<int32_t>(
        256, (ws.ho_q_chunk_tokens > 0 ? (ws.ho_q_chunk_tokens & ~255) : std::min(S, 65536)));
    const size_t q_super_bytes = align256(
        static_cast<size_t>(std::min(S, q_super_cap)) * static_cast<size_t>(inner_) * sizeof(__hip_bfloat16));

    uint8_t* slab0 = ws.ho_slab0_base;
    void* kv_workspace = slab0;
    __hip_bfloat16* q_super_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0 + ko.kv_ws_false_end);
    __hip_bfloat16* kv_row_buf = reinterpret_cast<__hip_bfloat16*>(ws.ho_q_workspace);

    const bool cache_norm1_full = (ws.ho_norm1_q_i8 != nullptr && ws.ho_norm1_scale_f32 != nullptr);
    const size_t ho_region0_end = ko.kv_ws_false_end + q_super_bytes;
    const uintptr_t slab0_lo = reinterpret_cast<uintptr_t>(slab0);
    const uintptr_t act_tail_lo = cache_norm1_full
                                      ? reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8)
                                      : reinterpret_cast<uintptr_t>(ws.act_q_i8);
    if (act_tail_lo < slab0_lo + ho_region0_end) {
        return forward_block_body_chunked(
            ctrl_idx, bw, branch, d_cos, d_sin, ws,
            use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
            d_topk_ratio, compute_stream, err, reuse_base_spark_mask);
    }

    // 1. Optional 1.00x Norm1+ConvRot+INT8 cache across [0, S) (eliminates 3x Norm1)
    if (cache_norm1_full) {
        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            branch.d_ctrl_stream, norms.norm1_w, adaln[0], adaln[1],
            branch.d_mod_segments, branch.num_mod_segments,
            ws.ho_norm1_q_i8, ws.ho_norm1_scale_f32,
            S, hidden_, bw.qkv.convrot_group, norm_eps_,
            /*tiled_a=*/bw.qkv.weight_tiled, compute_stream, /*row_offset=*/0,
            /*preswizzle_a=*/bw.qkv.weight_preswizzled);
    }

    auto run_proj_slice = [&](const QuantWeightView& w_slice,
                              int32_t r0, int32_t c_len,
                              __hip_bfloat16* out_buf) {
        const __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
        const int8_t* act_ptr = nullptr;
        const float* scale_ptr = nullptr;
        if (cache_norm1_full) {
            act_ptr = ws.ho_norm1_q_i8 + static_cast<size_t>(r0) * static_cast<size_t>(hidden_);
            scale_ptr = ws.ho_norm1_scale_f32 + r0;
        } else {
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm1_w, adaln[0], adaln[1],
                branch.d_mod_segments, branch.num_mod_segments,
                ws.act_q_i8, ws.act_scale_f32,
                c_len, hidden_, w_slice.convrot_group, norm_eps_,
                /*tiled_a=*/w_slice.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/w_slice.weight_preswizzled);
            act_ptr = ws.act_q_i8;
            scale_ptr = ws.act_scale_f32;
        }
        kernels::launch_gemm_i8_bf16(
            act_ptr, w_slice, scale_ptr, out_buf,
            c_len, /*a_tiled=*/w_slice.weight_tiled, compute_stream, nullptr,
            /*a_preswizzled=*/w_slice.weight_preswizzled);
    };

    // 2. Pass K (1.00x w_k, K3 Zero-HM-Staging direct micro-chunk quant -> preswizzled ws.k_i8)
    const int32_t n_kv_chunks = (S + kv_micro - 1) / kv_micro;
    for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
        const int32_t r0 = ci * kv_micro;
        const int32_t c_len = std::min(kv_micro, S - r0);
        const float* cos_chunk = d_cos + static_cast<int64_t>(r0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(r0) * half_rot;
        run_proj_slice(w_k, r0, c_len, kv_row_buf);
        kernels::launch_k_rmsnorm_rope_direct_quant_chunk(
            kv_row_buf, static_cast<int64_t>(inner_),
            norms.k_norm_w, cos_chunk, sin_chunk,
            r0, c_len, S, kv_workspace, ws.ho_kv_stats_aux,
            H, D, rot_dim_, qk_norm_eps_,
            /*write_k_blk_mean=*/use_spark,
            /*is_first_chunk=*/(ci == 0),
            compute_stream);
    }

    // 3. Pass V (1.00x w_v, K3 Zero-HM-Staging direct micro-chunk quant -> preswizzled ws.v_t_fp8)
    for (int32_t ci = 0; ci < n_kv_chunks; ++ci) {
        const int32_t r0 = ci * kv_micro;
        const int32_t c_len = std::min(kv_micro, S - r0);
        run_proj_slice(w_v, r0, c_len, kv_row_buf);
        kernels::launch_v_direct_quant_chunk(
            kv_row_buf, static_cast<int64_t>(inner_),
            r0, c_len, S, kv_workspace, ws.ho_kv_stats_aux,
            H, D,
            /*write_v_blk_sum=*/use_spark,
            /*is_first_chunk=*/(ci == 0),
            /*smooth_v=*/true,
            compute_stream);
    }

    auto chunk_overlaps_non_audio = [&](int32_t c_start, int32_t c_stop) -> bool {
        for (const auto& sp : branch.active_non_audio_spans) {
            if (sp.start < c_stop && sp.stop > c_start) return true;
        }
        return false;
    };

    // 4. Pass Q super-chunks -> L3-locked H=1 Head-Outer Attn IN-PLACE -> OutProj + Fused Residual 1
    for (int32_t q0 = 0; q0 < S; q0 += q_super_cap) {
        const int32_t q_len = std::min(q_super_cap, S - q0);
        if (is_last_block && !chunk_overlaps_non_audio(q0, q0 + q_len)) {
            continue;
        }
        for (int32_t off = 0; off < q_len; off += kv_micro) {
            const int32_t c_len = std::min(kv_micro, q_len - off);
            run_proj_slice(w_q, q0 + off, c_len, q_super_bf16 + static_cast<int64_t>(off) * inner_);
        }

        const float* cos_chunk = d_cos + static_cast<int64_t>(q0) * half_rot;
        const float* sin_chunk = d_sin + static_cast<int64_t>(q0) * half_rot;
        kernels::SparkExecOpts chunk_opts{};
        chunk_opts.d_topk_ratio = d_topk_ratio;
        chunk_opts.exact_stride_cap = ws.exact_stride_cap;
        chunk_opts.kv_stats_aux_override = ws.ho_kv_stats_aux;
        chunk_opts.ho_head_batch = 1;
        chunk_opts.smooth_v = true;
        if (use_spark) {
            kernels::launch_attn_spark_wmma_qchunk_head_outer(
                q_super_bf16, static_cast<int64_t>(inner_),
                norms.q_norm_w, cos_chunk, sin_chunk, rot_dim_, qk_norm_eps_,
                kv_workspace, ws.ho_q_workspace, q_super_bf16,
                q_len, S, H, D, attn_scale, spark_topk,
                spark_sink_kv0, spark_sink_kv1,
                /*include_tail=*/true, /*qb_diag_offset=*/q0 / 64,
                compute_stream, &chunk_opts);
        } else {
            kernels::launch_attn_dense_wmma_qchunk_head_outer(
                q_super_bf16, static_cast<int64_t>(inner_),
                norms.q_norm_w, cos_chunk, sin_chunk, rot_dim_, qk_norm_eps_,
                kv_workspace, ws.ho_q_workspace, q_super_bf16,
                q_len, S, H, D, attn_scale,
                compute_stream, &chunk_opts);
        }

        // OutProj + Fused Segmented Gated Residual 1 (preserve remaining cached Norm1 rows if more Q chunks follow)
        int8_t* out_act_q = ws.act_q_i8;
        int32_t out_micro = std::max<int32_t>(
            kv_micro, ws.attn_chunk_tokens > 0 ? (ws.attn_chunk_tokens & ~127) : kv_micro);
        if (cache_norm1_full) {
            out_act_q = ws.ho_norm1_q_i8;
            const size_t ho_norm1_avail =
                (ws.ho_slab0_bytes > static_cast<size_t>(reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8) - slab0_lo))
                    ? (ws.ho_slab0_bytes - static_cast<size_t>(reinterpret_cast<uintptr_t>(ws.ho_norm1_q_i8) - slab0_lo))
                    : 0ULL;
            const bool more_q_chunks = (q0 + q_len < S);
            const size_t avail_bytes = more_q_chunks
                ? std::min<size_t>(ho_norm1_avail, static_cast<size_t>(q0 + q_len) * static_cast<size_t>(hidden_))
                : ho_norm1_avail;
            const int32_t max_rows_fit = static_cast<int32_t>(
                (avail_bytes / static_cast<size_t>(inner_)) & ~size_t(127u));
            if (max_rows_fit >= 128) {
                out_micro = std::min<int32_t>(out_micro, max_rows_fit);
            } else {
                out_micro = std::min<int32_t>(
                    out_micro, std::max<int32_t>(128, static_cast<int32_t>(avail_bytes / static_cast<size_t>(inner_))));
            }
        }
        for (int32_t off = 0; off < q_len; off += out_micro) {
            const int32_t c_len = std::min(out_micro, q_len - off);
            const __hip_bfloat16* ao_ptr = q_super_bf16 + static_cast<int64_t>(off) * inner_;
            __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(q0 + off) * hidden_;
            kernels::launch_convrot_quant_i8(
                ao_ptr, out_act_q, ws.act_scale_f32,
                c_len, inner_, bw.out.convrot_group,
                /*apply_silu=*/false, /*tiled_a=*/bw.out.weight_tiled, compute_stream,
                /*in_row_stride_elems=*/0, /*preswizzle_a=*/bw.out.weight_preswizzled);
            const kernels::GemmFusedGatedResidualDesc out_res{
                x_chunk, adaln[2], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/q0 + off
            };
            kernels::launch_gemm_i8_bf16(
                out_act_q, bw.out, ws.act_scale_f32, nullptr,
                c_len, /*a_tiled=*/bw.out.weight_tiled, compute_stream, &out_res,
                /*a_preswizzled=*/bw.out.weight_preswizzled);
        }
    }

    // 5. Chunked INT8 PairedSwiGLU MLP + Fused Residual 2 (kv_workspace no longer live)
    const int32_t attn_chunk = (ws.attn_chunk_tokens > 0)
        ? ws.attn_chunk_tokens
        : std::min(ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows);
    const int32_t mlp_chunk = (ws.mlp_chunk_tokens > 0 && ws.mlp_chunk_tokens < S)
                                  ? ws.mlp_chunk_tokens
                                  : attn_chunk;
    const bool run_paired = ws.use_paired_swiglu && ((ffn_ & 127) == 0) && ((hidden_ & 63) == 0);
    const int64_t fc1_stride = (ws.fc1_row_stride >= 2 * ffn_)
                                   ? static_cast<int64_t>(ws.fc1_row_stride)
                                   : (2LL * static_cast<int64_t>(ffn_));
    const int64_t mid_stride = ((ffn_ % 4096) == 0)
                                   ? static_cast<int64_t>(ffn_ + 128)
                                   : static_cast<int64_t>(ffn_);
    int8_t* mlp_q_i8 = ws.mlp_act_q_i8 ? ws.mlp_act_q_i8 : ws.act_q_i8;
    auto run_mlp_span = [&](int32_t span_start, int32_t span_stop) {
        for (int32_t r0 = span_start; r0 < span_stop; r0 += mlp_chunk) {
            const int32_t c_len = std::min(mlp_chunk, span_stop - r0);
            __hip_bfloat16* x_chunk = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
            kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                x_chunk, norms.norm2_w, adaln[3], adaln[4],
                branch.d_mod_segments, branch.num_mod_segments,
                mlp_q_i8, ws.act_scale_f32,
                c_len, hidden_, bw.fc1.convrot_group, norm_eps_,
                /*tiled_a=*/bw.fc1.weight_tiled, compute_stream, /*row_offset=*/r0,
                /*preswizzle_a=*/bw.fc1.weight_preswizzled);
            if (run_paired) {
                kernels::launch_gemm_i8_paired_swiglu_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/mid_stride,
                    /*interleaved_gate_up=*/fc1_interleaved_,
                    /*d_runtime_m=*/nullptr,
                    /*nt_store_out=*/(c_len >= 16384));
                kernels::launch_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*apply_silu=*/false, /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/mid_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            } else {
                kernels::launch_gemm_i8_bf16(
                    mlp_q_i8, bw.fc1, ws.act_scale_f32, ws.fc1_bf16,
                    c_len, /*a_tiled=*/bw.fc1.weight_tiled, compute_stream, nullptr,
                    /*a_preswizzled=*/bw.fc1.weight_preswizzled,
                    /*out_row_stride_elems=*/fc1_stride);
                if (fc1_interleaved_) {
                    kernels::launch_deinterleave_bf16_rows_64_inplace(
                        ws.fc1_bf16, c_len, ffn_, fc1_stride, compute_stream);
                }
                kernels::launch_fused_swiglu_convrot_quant_i8(
                    ws.fc1_bf16, mlp_q_i8, ws.act_scale_f32,
                    c_len, ffn_, bw.fc2.convrot_group,
                    /*tiled_a=*/bw.fc2.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/fc1_stride,
                    /*preswizzle_a=*/bw.fc2.weight_preswizzled);
            }
            const kernels::GemmFusedGatedResidualDesc mlp_res{
                x_chunk, adaln[5], branch.d_mod_segments, branch.num_mod_segments, /*row_offset=*/r0
            };
            kernels::launch_gemm_i8_bf16(
                mlp_q_i8, bw.fc2, ws.act_scale_f32, nullptr,
                c_len, /*a_tiled=*/bw.fc2.weight_tiled, compute_stream, &mlp_res,
                /*a_preswizzled=*/bw.fc2.weight_preswizzled);
        }
    };
    if (is_last_block) {
        for (const auto& sp : branch.active_non_audio_spans) {
            run_mlp_span(sp.start, sp.stop);
        }
    } else {
        run_mlp_span(0, S);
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
    std::string* err,
    const float* d_topk_ratio,
    bool reuse_base_spark_mask)
{
    (void)blas;
    if (compute_stream != nullptr) {
        last_compute_stream_ = compute_stream;
    }
    if (!enabled_) return true;
    if (!branch.ready || !d_h_work || !d_cos || !d_sin ||
        ctrl_idx < 0 || ctrl_idx >= num_blocks_) {
        set_err(err, "Invalid arguments to H3ControlNetGpu::after_block");
        return false;
    }

    const bool block_is_resident = resident_blocks_mode_ || is_block_resident(ctrl_idx);
    const int32_t first_stream_k = std::max<int32_t>(0, k_resident_blocks_);
    const int32_t stream_count = std::max<int32_t>(0, num_blocks_ - first_stream_k);
    const int32_t s_idx = block_is_resident ? 0 : (ctrl_idx - first_stream_k);
    const int slot = s_idx & 1;
    const int next_slot = slot ^ 1;
    const int32_t next_s_idx = (stream_count > 0) ? ((s_idx + 1) % stream_count) : 0;
    const int32_t next_k = first_stream_k + next_s_idx;
    // P1-5: When stream_count is odd, the final streaming block occupies slot 0; wrapping
    // first_stream_k into next_slot (slot 1) would misalign the next step's slot 0.
    // Defer wrap-around reload of first_stream_k into slot 0 until after slot_done_ev_[0] is recorded.
    const bool odd_last_wrap = !block_is_resident && (stream_count > 1) &&
                               (s_idx == stream_count - 1) && ((stream_count & 1) != 0);

    StreamedBlockView bw{};
    if (block_is_resident) {
        // Resident INT8 block in VRAM: 0 DMA, 0 stream fork/join, 0 PCIe power draw.
        bw = resident_block_view(ctrl_idx);
    } else {
        if (pinned_blocks_mode_) {
            // When dma_forked_in_step_ is false (first streaming block of step OR after segment-boundary
            // join_dma_on_compute_stream), compute_stream is already synchronized with slot[slot].
            const bool need_wait_ready = (s_idx > 0) && dma_forked_in_step_;
            if (need_wait_ready) {
                if (hipStreamWaitEvent(compute_stream, slot_ready_ev_[slot], 0) != hipSuccess) {
                    set_err(err, "hipStreamWaitEvent(slot_ready_ev_) failed");
                    return false;
                }
            }
            if (stream_count > 1 && !odd_last_wrap) {
                if (!dma_forked_in_step_ || s_idx == 0) {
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
                    set_err(err, "Async ControlNet INT8 block H2D prefetch failed for block " + std::to_string(next_k));
                    return false;
                }
                dma_forked_in_step_ = true;
                last_prefetched_slot_ = next_slot;
            }
        } else {
            if (s_idx > 0 || !block0_preloaded_) {
                if (!stage_block_to_slot_fallback(ctrl_idx, slot, compute_stream, err)) {
                    return false;
                }
                if (slot == 0) {
                    block0_preloaded_ = (s_idx == 0);
                }
            }
        }
        bw = slot_view(slot);
    }

    const bool ok = shared_block_ws.use_head_outer_1x
        ? forward_block_body_head_outer(
              ctrl_idx, bw, branch, d_cos, d_sin, shared_block_ws,
              use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
              d_topk_ratio, compute_stream, err, reuse_base_spark_mask)
        : (shared_block_ws.chunked_attn
              ? forward_block_body_chunked(
                    ctrl_idx, bw, branch, d_cos, d_sin, shared_block_ws,
                    use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
                    d_topk_ratio, compute_stream, err, reuse_base_spark_mask)
              : forward_block_body_standard(
                    ctrl_idx, bw, branch, d_cos, d_sin, shared_block_ws,
                    use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1,
                    d_topk_ratio, compute_stream, err, reuse_base_spark_mask));
    if (!ok) return false;

    // Fused after_proj + strength * non_audio_mask residual injection:
    //   Losslessly skip ALL pure-audio zero-mask tokens (k=0..9) by iterating active_non_audio_spans only.
    if (strength_ != 0.0f && !branch.active_non_audio_spans.empty()) {
        const int32_t max_chunk = shared_block_ws.chunked_attn
            ? ((shared_block_ws.attn_chunk_tokens > 0)
                   ? shared_block_ws.attn_chunk_tokens
                   : std::min(shared_block_ws.max_s, H3DiTBlock::kLongSeqAttnChunkRows))
            : shared_block_ws.max_s;
        const bool exact_bf16_strength =
            (d_strength_gate_bf16_ != nullptr && d_unit_seg_ != nullptr) &&
            (std::fabs(__bfloat162float(__float2bfloat16(strength_)) - strength_) <= 1e-6f);
        if (exact_bf16_strength && strength_ != cached_strength_gate_val_) {
            launch_ctrl_fill_bf16(d_strength_gate_bf16_, strength_, hidden_, compute_stream);
            cached_strength_gate_val_ = strength_;
        }
        for (const auto& sp : branch.active_non_audio_spans) {
            for (int32_t r0 = sp.start; r0 < sp.stop; r0 += max_chunk) {
                const int32_t c_len = std::min(max_chunk, sp.stop - r0);
                const __hip_bfloat16* ctrl_ptr = branch.d_ctrl_stream + static_cast<int64_t>(r0) * hidden_;
                __hip_bfloat16* h_ptr = d_h_work + static_cast<int64_t>(r0) * hidden_;
                kernels::launch_convrot_quant_i8(
                    ctrl_ptr, shared_block_ws.act_q_i8, shared_block_ws.act_scale_f32,
                    c_len, hidden_, bw.after.convrot_group,
                    /*apply_silu=*/false, /*tiled_a=*/bw.after.weight_tiled, compute_stream,
                    /*in_row_stride_elems=*/0, /*preswizzle_a=*/bw.after.weight_preswizzled);
                if (exact_bf16_strength) {
                    // Single-kernel fused GEMM epilogue: d_h_work += strength * after_proj(d_ctrl_stream)
                    const kernels::GemmFusedGatedResidualDesc after_res{
                        h_ptr, d_strength_gate_bf16_, d_unit_seg_, 1, /*row_offset=*/0
                    };
                    kernels::launch_gemm_i8_bf16(
                        shared_block_ws.act_q_i8, bw.after, shared_block_ws.act_scale_f32, nullptr,
                        c_len, /*a_tiled=*/bw.after.weight_tiled, compute_stream, &after_res,
                        /*a_preswizzled=*/bw.after.weight_preswizzled);
                } else {
                    kernels::launch_gemm_i8_bf16(
                        shared_block_ws.act_q_i8, bw.after, shared_block_ws.act_scale_f32,
                        shared_block_ws.attn_out_bf16,
                        c_len, /*a_tiled=*/bw.after.weight_tiled, compute_stream, nullptr,
                        /*a_preswizzled=*/bw.after.weight_preswizzled);
                    launch_ctrl_masked_scale_add_bf16(
                        h_ptr, shared_block_ws.attn_out_bf16, /*non_audio_mask=*/nullptr,
                        strength_, c_len, hidden_, compute_stream);
                }
            }
        }
    }

    if (!block_is_resident && pinned_blocks_mode_) {
        if (hipEventRecord(slot_done_ev_[slot], compute_stream) != hipSuccess) {
            set_err(err, "hipEventRecord(slot_done_ev_) failed");
            return false;
        }
        if (odd_last_wrap) {
            if (hipStreamWaitEvent(ctrl_dma_stream_, slot_done_ev_[0], 0) != hipSuccess ||
                hipMemcpyAsync(d_slot_[0], pinned_block_ptr(first_stream_k), block_layout_.total_bytes,
                               hipMemcpyHostToDevice, ctrl_dma_stream_) != hipSuccess ||
                hipEventRecord(slot_ready_ev_[0], ctrl_dma_stream_) != hipSuccess) {
                set_err(err, "Async ControlNet INT8 first-stream block wrap-around reload failed");
                return false;
            }
            dma_forked_in_step_ = true;
            last_prefetched_slot_ = 0;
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
    std::string* err,
    const float* d_topk_ratio,
    bool reuse_base_spark_mask)
{
    return after_block(
        ctrl_idx, branch(is_uncond), d_h_work, d_cos, d_sin, shared_block_ws, blas,
        use_spark, spark_topk, spark_sink_kv0, spark_sink_kv1, compute_stream, err,
        d_topk_ratio, reuse_base_spark_mask);
}

bool H3ControlNetGpu::join_dma_on_compute_stream(
    hipStream_t compute_stream,
    std::string* err)
{
    if (!enabled_ || resident_blocks_mode_ || !pinned_blocks_mode_ || !dma_forked_in_step_) {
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

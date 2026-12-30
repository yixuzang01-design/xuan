#include "models/h3/h3_modules.hpp"
#include "models/h3/h3_adaln_precompute.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace r9700::models::h3 {

// Internal v0.5.0 pre-split BF16 [w_hi, w_lo] launchers defined in h3_modules.hip.
void launch_video_patch_embed_fused_permuted_ozaki_bf16(
    const float* video_ncthw_f32,
    const __hip_bfloat16* w_hi_bf16,
    const __hip_bfloat16* w_lo_bf16,
    const float* weight_f32_fallback,
    const float* bias_f32,
    __hip_bfloat16* out_tokens_bf16,
    const int32_t* d_perm_idx_opt,
    int32_t perm_index_bias,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t hidden,
    hipStream_t stream);

void launch_final_modulate_linear_unpatchify_video_v2_bf16split(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    const __hip_bfloat16* w_hi_bf16,
    const __hip_bfloat16* w_lo_bf16,
    const float* weight_f32_fallback,
    const float* bias_f32,
    float* out_video_ncthw_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output,
    hipStream_t stream);

void launch_final_modulate_linear_unpack_audio_v2_bf16split(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    const __hip_bfloat16* w_hi_bf16,
    const __hip_bfloat16* w_lo_bf16,
    const float* weight_f32_fallback,
    const float* bias_f32,
    float* out_audio_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    const int32_t* d_mod_row_opt,
    int32_t hidden,
    float eps,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream);

namespace {

inline uint16_t f32_to_bf16_rne_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool copy_tensor_as_bf16(
    const SafetensorsMmap& st,
    const std::string& key,
    StaticArena& arena,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer,
    const __hip_bfloat16** out_ptr,
    int32_t& loaded_counter,
    hipStream_t stream,
    std::string* err)
{
    if (!st.has(key)) {
        if (err) *err = "Missing safetensors tensor: " + key;
        return false;
    }
    const auto& e = st.at(key);
    if (e.dtype == DType::BF16) {
        void* dev = arena.alloc(e.nbytes(), 256);
        if (!dev) {
            if (err) *err = "StaticArena OOM loading tensor: " + key;
            return false;
        }
        if (streamer != nullptr) {
            WeightStreamItem item{};
            item.src_host = e.host_ptr;
            item.dst_dev = dev;
            item.nbytes = e.nbytes();
            item.repack_i8_btiled = false;
            if (!streamer->enqueue(item, err)) return false;
        } else {
            if (!h2d_stage || !h2d_stage->h2d(dev, e.host_ptr, e.nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for " + key;
                return false;
            }
        }
        *out_ptr = static_cast<const __hip_bfloat16*>(dev);
        ++loaded_counter;
        return true;
    }
    if (e.dtype != DType::F16 && e.dtype != DType::F32) {
        if (err) *err = "Unexpected dtype for BF16-convertible tensor: " + key;
        return false;
    }
    const size_t elem_sz = (e.dtype == DType::F16) ? sizeof(uint16_t) : sizeof(float);
    if (e.nbytes() == 0 || (e.nbytes() % elem_sz) != 0) {
        if (err) *err = "Invalid byte size for tensor: " + key;
        return false;
    }
    const size_t numel = e.nbytes() / elem_sz;
    const size_t bf16_bytes = numel * sizeof(__hip_bfloat16);
    void* dev = arena.alloc(bf16_bytes, 256);
    if (!dev) {
        if (err) *err = "StaticArena OOM loading converted BF16 tensor: " + key;
        return false;
    }
    std::vector<uint16_t> h_bf16(numel);
    if (e.dtype == DType::F16) {
        const auto* src = static_cast<const uint16_t*>(e.host_ptr);
        for (size_t i = 0; i < numel; ++i) {
            h_bf16[i] = f32_to_bf16_rne_bits(f16_bits_to_f32(src[i]));
        }
    } else {
        const auto* src = static_cast<const float*>(e.host_ptr);
        for (size_t i = 0; i < numel; ++i) {
            h_bf16[i] = f32_to_bf16_rne_bits(src[i]);
        }
    }
    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer* stg = h2d_stage;
    if (!stg) {
        if (!local_stage.init(std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes, std::max<size_t>(bf16_bytes, 64ull << 10)))) {
            if (err) *err = "hipHostMalloc failed for BF16 conversion staging: " + key;
            return false;
        }
        stg = &local_stage;
    }
    if (!stg->h2d(dev, h_bf16.data(), bf16_bytes, stream)) {
        if (err) *err = "Pinned H2D failed for converted BF16 tensor: " + key;
        return false;
    }
    *out_ptr = static_cast<const __hip_bfloat16*>(dev);
    ++loaded_counter;
    return true;
}

// Offline pre-split FP32 tensor into BF16 [w_hi, w_lo] pair (w_hi = bf16(w), w_lo = bf16(w - float(w_hi))).
// Safely skips with nullptr outputs if weight_arena lacks headroom (caller auto-falls back to F32).
bool presplit_f32_tensor_to_bf16_pair(
    const SafetensorsMmap& st,
    const std::string& key,
    StaticArena& arena,
    PinnedStagingBuffer* h2d_stage,
    const __hip_bfloat16** out_hi,
    const __hip_bfloat16** out_lo,
    hipStream_t stream,
    std::string* err)
{
    *out_hi = nullptr;
    *out_lo = nullptr;
    if (!st.has(key)) return true;
    const auto& e = st.at(key);
    if (e.dtype != DType::F32 || e.nbytes() == 0 || (e.nbytes() % sizeof(float)) != 0) {
        return true;
    }
    const size_t numel = e.nbytes() / sizeof(float);
    const size_t bf16_bytes = numel * sizeof(__hip_bfloat16);
    const size_t need_bytes = ((bf16_bytes + 255ull) & ~255ull) * 2ull;
    if (arena.capacity() < arena.used() || (arena.capacity() - arena.used()) < need_bytes) {
        // Keep nullptr so FinalLayer/PatchEmbed seamlessly fall back to F32 path.
        return true;
    }
    void* dev_hi = arena.alloc(bf16_bytes, 256);
    void* dev_lo = arena.alloc(bf16_bytes, 256);
    if (!dev_hi || !dev_lo) {
        return true;
    }

    std::vector<uint16_t> h_hi(numel);
    std::vector<uint16_t> h_lo(numel);
    const auto* src = static_cast<const float*>(e.host_ptr);
    for (size_t i = 0; i < numel; ++i) {
        const float w = src[i];
        const uint16_t hi = f32_to_bf16_rne_bits(w);
        const uint16_t lo = f32_to_bf16_rne_bits(w - bf16_bits_to_f32(hi));
        h_hi[i] = hi;
        h_lo[i] = lo;
    }

    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer* stg = h2d_stage;
    if (!stg) {
        if (!local_stage.init(std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes, std::max<size_t>(bf16_bytes, 64ull << 10)))) {
            if (err) *err = "hipHostMalloc failed for pre-split BF16 staging: " + key;
            return false;
        }
        stg = &local_stage;
    }
    if (!stg->h2d(dev_hi, h_hi.data(), bf16_bytes, stream) ||
        !stg->h2d(dev_lo, h_lo.data(), bf16_bytes, stream)) {
        if (err) *err = "Pinned H2D failed for pre-split BF16 pair: " + key;
        return false;
    }
    *out_hi = static_cast<const __hip_bfloat16*>(dev_hi);
    *out_lo = static_cast<const __hip_bfloat16*>(dev_lo);
    return true;
}

template <typename T>
bool copy_typed_tensor(
    const SafetensorsMmap& st,
    const std::string& key,
    DType expected_dtype,
    StaticArena& arena,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer,
    const T** out_ptr,
    int32_t& loaded_counter,
    hipStream_t stream,
    std::string* err)
{
    if (!st.has(key)) {
        if (err) *err = "Missing safetensors tensor: " + key;
        return false;
    }
    const auto& e = st.at(key);
    if (e.dtype != expected_dtype) {
        if (err) *err = "Unexpected dtype for tensor: " + key;
        return false;
    }
    void* dev = arena.alloc(e.nbytes(), 256);
    if (!dev) {
        if (err) *err = "StaticArena OOM loading tensor: " + key;
        return false;
    }
    if (streamer != nullptr) {
        WeightStreamItem item{};
        item.src_host = e.host_ptr;
        item.dst_dev = dev;
        item.nbytes = e.nbytes();
        item.repack_i8_btiled = false;
        if (!streamer->enqueue(item, err)) {
            return false;
        }
    } else {
        if (!h2d_stage || !h2d_stage->h2d(dev, e.host_ptr, e.nbytes(), stream)) {
            if (err) *err = "Pinned H2D copy failed for " + key;
            return false;
        }
    }
    *out_ptr = static_cast<const T*>(dev);
    ++loaded_counter;
    return true;
}

} // namespace

bool H3NonBlockModules::load_weights(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    StaticArena& weight_arena,
    hipStream_t stream,
    std::string* err,
    PinnedStagingBuffer* h2d_stage,
    PipelinedWeightStreamer* streamer)
{
    loaded_tensors_ = 0;
    te_in_w_ = te_in_b_ = te_out_w_ = te_out_b_ = adaln_t_table_ = nullptr;
    final_video_w_ = final_video_b_ = nullptr;
    final_video_w_hi_ = final_video_w_lo_ = nullptr;
    final_video_w_mut_ = final_video_b_mut_ = nullptr;
    final_video_w_hi_mut_ = final_video_w_lo_mut_ = nullptr;
    pdd_video_w_bank_dev_ = pdd_video_b_bank_dev_ = nullptr;
    pdd_video_w_hi_bank_dev_ = pdd_video_w_lo_bank_dev_ = nullptr;
    pdd_block_weights_dev_ = nullptr;
    final_audio_w_ = final_audio_b_ = nullptr;
    final_audio_w_hi_ = final_audio_w_lo_ = nullptr;
    pdd_video_w_bank_host_.clear();
    pdd_video_b_bank_host_.clear();
    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer* stage = nullptr;
    if (streamer == nullptr) {
        stage = h2d_stage ? h2d_stage : &local_stage;
        if (!stage->init()) {
            if (err) *err = "hipHostMalloc failed for H3NonBlockModules H2D staging";
            return false;
        }
    }
    dims_ = H3NonBlockDims{};
    dims_.hidden_size = cfg.hidden_size;
    dims_.num_heads = cfg.num_heads;
    dims_.head_dim = cfg.head_dim;
    dims_.ffn_size = cfg.ffn_size;
    dims_.norm_eps = cfg.norm_eps;
    dims_.qk_norm_eps = cfg.qk_norm_eps;
    dims_.final_norm_eps = cfg.norm_eps;

    const auto& meta = st.metadata();
    auto it_cfg = meta.find("config");
    if (it_cfg != meta.end()) {
        double v = 0.0;
        if (detail::extract_json_number(it_cfg->second, "final_norm_eps", v)) {
            dims_.final_norm_eps = static_cast<float>(v);
        }
    }

    // 1. TimeEmbedder (4 F32 tensors) OR Curve-form AdaLN table (adaln_t_table F32 [rows, t_dim])
    if (st.has("adaln_t_table")) {
        const auto& et = st.at("adaln_t_table");
        if (et.shape.size() != 2 || et.shape[0] < 2 || et.shape[1] <= 0) {
            if (err) *err = "Invalid adaln_t_table shape";
            return false;
        }
        dims_.use_adaln_curves = true;
        dims_.adaln_curve_rows = static_cast<int32_t>(et.shape[0]);
        dims_.time_embed_dim = static_cast<int32_t>(et.shape[1]);
        dims_.time_freq_dim = 0;
        dims_.time_hidden_dim = 0;
        if (!copy_typed_tensor(st, "adaln_t_table", DType::F32, weight_arena, stage, streamer, &adaln_t_table_, loaded_tensors_, stream, err)) return false;
    } else {
        if (!st.has("time_embedder.proj_in.weight") || !st.has("time_embedder.proj_out.weight")) {
            if (err) *err = "Missing time_embedder weights";
            return false;
        }
        {
            const auto& ein = st.at("time_embedder.proj_in.weight");
            const auto& eout = st.at("time_embedder.proj_out.weight");
            dims_.time_hidden_dim = static_cast<int32_t>(ein.shape[0]);
            dims_.time_freq_dim = static_cast<int32_t>(ein.shape[1]);
            dims_.time_embed_dim = static_cast<int32_t>(eout.shape[0]);
        }
        if (!copy_typed_tensor(st, "time_embedder.proj_in.weight", DType::F32, weight_arena, stage, streamer, &te_in_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "time_embedder.proj_in.bias",   DType::F32, weight_arena, stage, streamer, &te_in_b_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "time_embedder.proj_out.weight", DType::F32, weight_arena, stage, streamer, &te_out_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "time_embedder.proj_out.bias",   DType::F32, weight_arena, stage, streamer, &te_out_b_, loaded_tensors_, stream, err)) return false;
    }

    // 2. ConditionProj & TokenRefiner (2 + 2*8 + 1 = 19 BF16 tensors)
    if (!st.has("condition_proj.weight")) {
        if (err) *err = "Missing condition_proj.weight";
        return false;
    }
    dims_.text_dim = static_cast<int32_t>(st.at("condition_proj.weight").shape[1]);
    if (!copy_typed_tensor(st, "condition_proj.weight", DType::BF16, weight_arena, stage, streamer, &cond_proj_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "condition_proj.bias",   DType::BF16, weight_arena, stage, streamer, &cond_proj_b_, loaded_tensors_, stream, err)) return false;

    int32_t ref_layers = 0;
    while (st.has("token_refiner.blocks." + std::to_string(ref_layers) + ".norm1.weight")) {
        ++ref_layers;
    }
    if (ref_layers <= 0) {
        if (err) *err = "No token_refiner.blocks.* found";
        return false;
    }
    dims_.refiner_layers = ref_layers;
    refiner_layers_.resize(static_cast<size_t>(ref_layers));
    for (int32_t l = 0; l < ref_layers; ++l) {
        const std::string p = "token_refiner.blocks." + std::to_string(l) + ".";
        auto& rw = refiner_layers_[static_cast<size_t>(l)];
        if (!copy_typed_tensor(st, p + "norm1.weight",         DType::BF16, weight_arena, stage, streamer, &rw.norm1_w,  loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "norm2.weight",         DType::BF16, weight_arena, stage, streamer, &rw.norm2_w,  loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.qkv_proj.weight", DType::BF16, weight_arena, stage, streamer, &rw.qkv_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.q_norm.weight",   DType::BF16, weight_arena, stage, streamer, &rw.q_norm_w, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.k_norm.weight",   DType::BF16, weight_arena, stage, streamer, &rw.k_norm_w, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.out_proj.weight", DType::BF16, weight_arena, stage, streamer, &rw.out_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "mlp.fc1.weight",       DType::BF16, weight_arena, stage, streamer, &rw.fc1_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "mlp.fc2.weight",       DType::BF16, weight_arena, stage, streamer, &rw.fc2_w,    loaded_tensors_, stream, err)) return false;
    }
    if (!copy_typed_tensor(st, "token_refiner.final_norm.weight", DType::BF16, weight_arena, stage, streamer, &refiner_final_norm_w_, loaded_tensors_, stream, err)) return false;

    // 3. Patch projections (4 F32 tensors)
    if (!st.has("video_patch_proj.weight")) {
        if (err) *err = "Missing video_patch_proj.weight";
        return false;
    }
    dims_.video_patch_dim = static_cast<int32_t>(st.at("video_patch_proj.weight").shape[1]);
    dims_.patch_t = 1;
    dims_.patch_h = 2;
    dims_.patch_w = 2;
    dims_.video_channels = dims_.video_patch_dim / (dims_.patch_t * dims_.patch_h * dims_.patch_w);
    if (!copy_typed_tensor(st, "video_patch_proj.weight", DType::F32, weight_arena, stage, streamer, &video_patch_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "video_patch_proj.bias",   DType::F32, weight_arena, stage, streamer, &video_patch_b_, loaded_tensors_, stream, err)) return false;
    if (!presplit_f32_tensor_to_bf16_pair(st, "video_patch_proj.weight", weight_arena, stage, &video_patch_w_hi_, &video_patch_w_lo_, stream, err)) return false;

    if (st.has("audio_patch_proj.weight")) {
        dims_.audio_patch_dim = static_cast<int32_t>(st.at("audio_patch_proj.weight").shape[1]);
        dims_.audio_channels = 2;
        if (!copy_typed_tensor(st, "audio_patch_proj.weight", DType::F32, weight_arena, stage, streamer, &audio_patch_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "audio_patch_proj.bias",   DType::F32, weight_arena, stage, streamer, &audio_patch_b_, loaded_tensors_, stream, err)) return false;
    }

    // 4. RoPE inv_freq (1 F32 tensor)
    if (!st.has("rope.inv_freq")) {
        if (err) *err = "Missing rope.inv_freq";
        return false;
    }
    dims_.rope_inv_freq_len = static_cast<int32_t>(st.at("rope.inv_freq").shape[0]);
    if (!copy_typed_tensor(st, "rope.inv_freq", DType::F32, weight_arena, stage, streamer, &rope_inv_freq_, loaded_tensors_, stream, err)) return false;

    // 5. FinalLayer (3 BF16 + 4 F32 = 7 tensors -> total 35 non-block tensors)
    if (!st.has("final_layer.adaln_proj.linear.weight")) {
        if (err) *err = "Missing final_layer.adaln_proj.linear.weight";
        return false;
    }
    {
        const int32_t out_f = static_cast<int32_t>(st.at("final_layer.adaln_proj.linear.weight").shape[0]);
        dims_.final_modalities = out_f / (2 * dims_.hidden_size);
    }
    if (!copy_typed_tensor(st, "final_layer.norm.weight",              DType::BF16, weight_arena, stage, streamer, &final_norm_w_,  loaded_tensors_, stream, err)) return false;
    if (!copy_tensor_as_bf16(st, "final_layer.adaln_proj.linear.weight", weight_arena, stage, streamer, &final_adaln_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_tensor_as_bf16(st, "final_layer.adaln_proj.linear.bias",   weight_arena, stage, streamer, &final_adaln_b_, loaded_tensors_, stream, err)) return false;
    if (dims_.use_adaln_curves && dims_.time_embed_dim <= 64) {
        const auto& ew = st.at("final_layer.adaln_proj.linear.weight");
        final_adaln_w_dtype_ = ew.dtype;
        void* dev_w = weight_arena.alloc(ew.nbytes(), 256);
        if (!dev_w) {
            if (err) *err = "StaticArena OOM loading native final_layer.adaln_proj.linear.weight";
            return false;
        }
        if (streamer != nullptr) {
            WeightStreamItem item{};
            item.src_host = ew.host_ptr;
            item.dst_dev = dev_w;
            item.nbytes = ew.nbytes();
            item.repack_i8_btiled = false;
            if (!streamer->enqueue(item, err)) return false;
        } else {
            if (!stage || !stage->h2d(dev_w, ew.host_ptr, ew.nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for native final_layer.adaln_proj.linear.weight";
                return false;
            }
        }
        final_adaln_w_raw_ = dev_w;

        const auto& eb = st.at("final_layer.adaln_proj.linear.bias");
        final_adaln_b_dtype_ = eb.dtype;
        void* dev_b = weight_arena.alloc(eb.nbytes(), 256);
        if (!dev_b) {
            if (err) *err = "StaticArena OOM loading native final_layer.adaln_proj.linear.bias";
            return false;
        }
        if (streamer != nullptr) {
            WeightStreamItem item{};
            item.src_host = eb.host_ptr;
            item.dst_dev = dev_b;
            item.nbytes = eb.nbytes();
            item.repack_i8_btiled = false;
            if (!streamer->enqueue(item, err)) return false;
        } else {
            if (!stage || !stage->h2d(dev_b, eb.host_ptr, eb.nbytes(), stream)) {
                if (err) *err = "Pinned H2D copy failed for native final_layer.adaln_proj.linear.bias";
                return false;
            }
        }
        final_adaln_b_raw_ = dev_b;
    }
    if (!st.has("final_layer.video_out.weight") || !st.has("final_layer.video_out.bias")) {
        if (err) *err = "Missing final_layer.video_out weights";
        return false;
    }
    {
        const auto& evw = st.at("final_layer.video_out.weight");
        const auto& evb = st.at("final_layer.video_out.bias");
        if (evw.dtype != DType::F32 || evb.dtype != DType::F32 || evw.shape.size() != 2 || evb.shape.size() != 1) {
            if (err) *err = "Invalid dtype/rank for final_layer.video_out";
            return false;
        }
        const int32_t v_out_rows = static_cast<int32_t>(evw.shape[0]);
        if (dims_.video_patch_dim <= 0 || v_out_rows <= 0 || (v_out_rows % dims_.video_patch_dim) != 0 ||
            static_cast<int32_t>(evw.shape[1]) != dims_.hidden_size ||
            static_cast<int32_t>(evb.shape[0]) != v_out_rows) {
            if (err) *err = "Unexpected shape for final_layer.video_out";
            return false;
        }
        dims_.pdd_steps = v_out_rows / dims_.video_patch_dim;
        if (dims_.pdd_steps == 1) {
            if (!copy_typed_tensor(st, "final_layer.video_out.weight", DType::F32, weight_arena, stage, streamer, &final_video_w_, loaded_tensors_, stream, err)) return false;
            if (!copy_typed_tensor(st, "final_layer.video_out.bias",   DType::F32, weight_arena, stage, streamer, &final_video_b_, loaded_tensors_, stream, err)) return false;
            if (!presplit_f32_tensor_to_bf16_pair(st, "final_layer.video_out.weight", weight_arena, stage, &final_video_w_hi_, &final_video_w_lo_, stream, err)) return false;
        } else {
            // PDD multi-head bank (e.g. 6 heads for H3-Image): retain F32 bank on host and allocate 1 active head on GPU.
            const size_t bank_w_elems = evw.nbytes() / sizeof(float);
            const size_t bank_b_elems = evb.nbytes() / sizeof(float);
            pdd_video_w_bank_host_.resize(bank_w_elems);
            pdd_video_b_bank_host_.resize(bank_b_elems);
            std::memcpy(pdd_video_w_bank_host_.data(), evw.host_ptr, evw.nbytes());
            std::memcpy(pdd_video_b_bank_host_.data(), evb.host_ptr, evb.nbytes());

            const size_t head_w_elems = static_cast<size_t>(dims_.video_patch_dim) * static_cast<size_t>(dims_.hidden_size);
            const size_t head_b_elems = static_cast<size_t>(dims_.video_patch_dim);
            final_video_w_mut_ = static_cast<float*>(weight_arena.alloc(head_w_elems * sizeof(float), 256));
            final_video_b_mut_ = static_cast<float*>(weight_arena.alloc(head_b_elems * sizeof(float), 256));
            if (!final_video_w_mut_ || !final_video_b_mut_) {
                if (err) *err = "StaticArena OOM allocating PDD active final_layer.video_out slot";
                return false;
            }
            const size_t bf16_bytes = head_w_elems * sizeof(__hip_bfloat16);
            const size_t need_bf16 = ((bf16_bytes + 255ull) & ~255ull) * 2ull;
            if (weight_arena.capacity() >= weight_arena.used() && (weight_arena.capacity() - weight_arena.used()) >= need_bf16) {
                final_video_w_hi_mut_ = static_cast<__hip_bfloat16*>(weight_arena.alloc(bf16_bytes, 256));
                final_video_w_lo_mut_ = static_cast<__hip_bfloat16*>(weight_arena.alloc(bf16_bytes, 256));
            }
            final_video_w_ = final_video_w_mut_;
            final_video_b_ = final_video_b_mut_;
            final_video_w_hi_ = final_video_w_hi_mut_;
            final_video_w_lo_ = final_video_w_lo_mut_;

            // v0.6.0 Wave 0: upload resident F32 PDD bank + block_weights slot to GPU for zero-CPU per-step blend.
            const size_t bank_w_bytes = evw.nbytes();
            const size_t bank_b_bytes = evb.nbytes();
            const size_t bw_bytes = static_cast<size_t>(dims_.pdd_steps) * sizeof(float);
            const size_t need_bank =
                ((bank_w_bytes + 255ull) & ~255ull) +
                ((bank_b_bytes + 255ull) & ~255ull) +
                ((bw_bytes + 255ull) & ~255ull);
            if (weight_arena.capacity() >= weight_arena.used() &&
                (weight_arena.capacity() - weight_arena.used()) >= need_bank) {
                void* dev_w_bank = weight_arena.alloc(bank_w_bytes, 256);
                void* dev_b_bank = weight_arena.alloc(bank_b_bytes, 256);
                void* dev_bw = weight_arena.alloc(bw_bytes, 256);
                if (dev_w_bank && dev_b_bank && dev_bw) {
                    PinnedStagingBuffer pdd_local_stage;
                    PinnedStagingBuffer* pdd_stg = stage;
                    if (!pdd_stg) {
                        const size_t stg_sz = std::min<size_t>(
                            PinnedStagingBuffer::kDefaultChunkBytes,
                            std::max<size_t>(bank_w_bytes, 64ull << 10));
                        if (!pdd_local_stage.init(stg_sz)) {
                            if (err) *err = "hipHostMalloc failed for PDD video_out bank staging";
                            return false;
                        }
                        pdd_stg = &pdd_local_stage;
                    }
                    if (!pdd_stg->h2d(dev_w_bank, evw.host_ptr, bank_w_bytes, stream) ||
                        !pdd_stg->h2d(dev_b_bank, evb.host_ptr, bank_b_bytes, stream)) {
                        if (err) *err = "Pinned H2D failed uploading PDD video_out device bank";
                        return false;
                    }
                    pdd_video_w_bank_dev_ = static_cast<const float*>(dev_w_bank);
                    pdd_video_b_bank_dev_ = static_cast<const float*>(dev_b_bank);
                    pdd_block_weights_dev_ = static_cast<float*>(dev_bw);
                }
            }
            loaded_tensors_ += 2;

            std::vector<float> init_bw(static_cast<size_t>(dims_.pdd_steps), 0.0f);
            init_bw[0] = 1.0f;
            if (!update_pdd_video_head(init_bw.data(), dims_.pdd_steps, stream, stage, err)) {
                return false;
            }
            if (pdd_video_w_bank_dev_ != nullptr) {
                hipError_t herr = hipStreamSynchronize(stream);
                if (herr != hipSuccess) {
                    if (err) *err = std::string("hipStreamSynchronize failed after PDD GPU init: ") + hipGetErrorString(herr);
                    return false;
                }
            }
        }
    }
    if (st.has("final_layer.audio_out.weight")) {
        if (!copy_typed_tensor(st, "final_layer.audio_out.weight", DType::F32, weight_arena, stage, streamer, &final_audio_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "final_layer.audio_out.bias",   DType::F32, weight_arena, stage, streamer, &final_audio_b_, loaded_tensors_, stream, err)) return false;
        if (!presplit_f32_tensor_to_bf16_pair(st, "final_layer.audio_out.weight", weight_arena, stage, &final_audio_w_hi_, &final_audio_w_lo_, stream, err)) return false;
    }

    if (streamer == nullptr) {
        hipError_t herr = hipStreamSynchronize(stream);
        if (herr != hipSuccess) {
            if (err) *err = std::string("hipStreamSynchronize failed in H3NonBlockModules::load_weights: ") + hipGetErrorString(herr);
            return false;
        }
    }
    return true;
}

bool H3NonBlockModules::allocate_workspace(
    StaticArena& act_arena,
    int32_t max_m,
    int32_t max_l_txt,
    int32_t max_video_tokens,
    int32_t max_audio_tokens,
    H3ModulesWorkspace& out_ws,
    std::string* err,
    bool alloc_legacy_proj_scratch) const
{
    out_ws = H3ModulesWorkspace{};
    out_ws.max_m = max_m;
    out_ws.max_l_txt = max_l_txt;
    out_ws.max_video_tokens = max_video_tokens;
    out_ws.max_audio_tokens = max_audio_tokens;

    const int32_t inner = dims_.num_heads * dims_.head_dim;
    const int32_t max_patch_tok = std::max(max_video_tokens, max_audio_tokens);
    const int32_t proj_chunk = std::max<int32_t>(1, std::min<int32_t>(max_patch_tok, kMaxProjChunkTokens));
    out_ws.max_proj_chunk = alloc_legacy_proj_scratch ? proj_chunk : 0;

    if (!dims_.use_adaln_curves) {
        out_ws.te_sinusoid_f32 = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_freq_dim * sizeof(float), 256));
        out_ws.te_hidden_f32   = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_hidden_dim * sizeof(float), 256));
    }
    out_ws.te_out_f32      = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_embed_dim * sizeof(float), 256));

    out_ws.ref_norm_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.hidden_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_qkv_bf16    = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * 3 * inner * sizeof(__hip_bfloat16), 256));
    out_ws.ref_attn_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * inner * sizeof(__hip_bfloat16), 256));
    out_ws.ref_fc1_bf16    = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * 2 * dims_.ffn_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_mlp_in_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.ffn_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_proj_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.hidden_size * sizeof(__hip_bfloat16), 256));

    if (alloc_legacy_proj_scratch) {
        const size_t patch_elems = std::max(
            static_cast<size_t>(max_video_tokens) * dims_.video_patch_dim,
            static_cast<size_t>(max_audio_tokens) * std::max(1, dims_.audio_patch_dim));
        out_ws.patch_buf_f32 = static_cast<float*>(act_arena.alloc(patch_elems * sizeof(float), 256));
        out_ws.proj_f32      = static_cast<float*>(act_arena.alloc(static_cast<size_t>(proj_chunk) * dims_.hidden_size * sizeof(float), 256));
    }
    out_ws.final_tsilu_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_embed_dim * sizeof(__hip_bfloat16), 256));
    out_ws.final_adaln_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.final_modalities * 2 * dims_.hidden_size * sizeof(__hip_bfloat16), 256));

    const bool legacy_ok = !alloc_legacy_proj_scratch || (out_ws.patch_buf_f32 && out_ws.proj_f32);
    const bool te_ok = dims_.use_adaln_curves
        ? (out_ws.te_out_f32 != nullptr)
        : (out_ws.te_sinusoid_f32 != nullptr && out_ws.te_hidden_f32 != nullptr && out_ws.te_out_f32 != nullptr);
    if (!te_ok ||
        !out_ws.ref_norm_bf16 || !out_ws.ref_qkv_bf16 || !out_ws.ref_attn_bf16 ||
        !out_ws.ref_fc1_bf16 || !out_ws.ref_mlp_in_bf16 || !out_ws.ref_proj_bf16 ||
        !legacy_ok ||
        !out_ws.final_tsilu_bf16 || !out_ws.final_adaln_bf16)
    {
        if (err) *err = "StaticArena OOM in H3NonBlockModules::allocate_workspace";
        return false;
    }
    return true;
}

bool H3NonBlockModules::forward_time_embedder(
    const kernels::BlasLtContext& blas,
    const float* t_dev_f32,
    int32_t M,
    __hip_bfloat16* out_t_emb_bf16,
    float* out_t_emb_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (M <= 0 || M > ws.max_m) {
        if (err) *err = "Invalid M in forward_time_embedder";
        return false;
    }
    if (dims_.use_adaln_curves) {
        if (!adaln_t_table_ || dims_.adaln_curve_rows < 2 || dims_.time_embed_dim <= 0) {
            if (err) *err = "Curve-form adaln_t_table not loaded";
            return false;
        }
        launch_adaln_curve_interp_f32(
            t_dev_f32, adaln_t_table_, out_t_emb_bf16, out_t_emb_f32_opt,
            M, dims_.adaln_curve_rows, dims_.time_embed_dim, stream);
        return true;
    }
    launch_time_sinusoid_f32(t_dev_f32, ws.te_sinusoid_f32, M, dims_.time_freq_dim, stream);
    if (!blas.linear_f32(
            ws.te_sinusoid_f32, te_in_w_, te_in_b_, ws.te_hidden_f32,
            M, dims_.time_hidden_dim, dims_.time_freq_dim, stream, err)) {
        return false;
    }
    launch_silu_inplace_f32(ws.te_hidden_f32, static_cast<int64_t>(M) * dims_.time_hidden_dim, stream);
    float* f32_dst = out_t_emb_f32_opt ? out_t_emb_f32_opt : ws.te_out_f32;
    if (!blas.linear_f32(
            ws.te_hidden_f32, te_out_w_, te_out_b_, f32_dst,
            M, dims_.time_embed_dim, dims_.time_hidden_dim, stream, err)) {
        return false;
    }
    launch_f32_to_bf16(f32_dst, out_t_emb_bf16, static_cast<int64_t>(M) * dims_.time_embed_dim, stream);
    return true;
}

bool H3NonBlockModules::forward_token_refiner(
    const kernels::BlasLtContext& blas,
    const __hip_bfloat16* text_in_bf16,
    int32_t L_txt,
    __hip_bfloat16* out_text_bf16,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (L_txt <= 0 || L_txt > ws.max_l_txt) {
        if (err) *err = "Invalid L_txt in forward_token_refiner";
        return false;
    }
    const int32_t H = dims_.num_heads;
    const int32_t D = dims_.head_dim;
    const int32_t inner = H * D;
    const int32_t hidden = dims_.hidden_size;
    const int32_t ffn = dims_.ffn_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // 1. condition_proj: [L_txt, 5120] -> out_text_bf16 [L_txt, 5376]
    if (!blas.linear_bf16(
            text_in_bf16, cond_proj_w_, cond_proj_b_, out_text_bf16,
            L_txt, hidden, dims_.text_dim, stream, err)) {
        return false;
    }

    // 2. RefinerBlocks
    for (int32_t l = 0; l < dims_.refiner_layers; ++l) {
        const auto& rw = refiner_layers_[static_cast<size_t>(l)];
        // Norm1
        launch_rmsnorm_bf16(out_text_bf16, rw.norm1_w, ws.ref_norm_bf16, L_txt, hidden, dims_.norm_eps, stream);
        // QKV proj (no bias)
        if (!blas.linear_bf16(
                ws.ref_norm_bf16, rw.qkv_w, nullptr, ws.ref_qkv_bf16,
                L_txt, 3 * inner, hidden, stream, err)) {
            return false;
        }
        // Per-head QK RMSNorm (no RoPE)
        launch_qk_rmsnorm_no_rope_inplace_bf16(
            ws.ref_qkv_bf16, rw.q_norm_w, rw.k_norm_w, L_txt, H, D, dims_.qk_norm_eps, stream);
        // Exact FP32-softmax Dense Attention
        launch_refiner_dense_attn_bf16(
            ws.ref_qkv_bf16, ws.ref_attn_bf16, L_txt, H, D, attn_scale, stream);
        // Out proj + residual
        if (!blas.linear_bf16(
                ws.ref_attn_bf16, rw.out_w, nullptr, ws.ref_proj_bf16,
                L_txt, hidden, inner, stream, err)) {
            return false;
        }
        launch_add_inplace_bf16(out_text_bf16, ws.ref_proj_bf16, static_cast<int64_t>(L_txt) * hidden, stream);

        // Norm2
        launch_rmsnorm_bf16(out_text_bf16, rw.norm2_w, ws.ref_norm_bf16, L_txt, hidden, dims_.norm_eps, stream);
        // MLP fc1 -> SwiGLU -> fc2 + residual
        if (!blas.linear_bf16(
                ws.ref_norm_bf16, rw.fc1_w, nullptr, ws.ref_fc1_bf16,
                L_txt, 2 * ffn, hidden, stream, err)) {
            return false;
        }
        launch_swiglu_bf16(ws.ref_fc1_bf16, ws.ref_mlp_in_bf16, L_txt, ffn, stream);
        if (!blas.linear_bf16(
                ws.ref_mlp_in_bf16, rw.fc2_w, nullptr, ws.ref_proj_bf16,
                L_txt, hidden, ffn, stream, err)) {
            return false;
        }
        launch_add_inplace_bf16(out_text_bf16, ws.ref_proj_bf16, static_cast<int64_t>(L_txt) * hidden, stream);
    }

    // 3. final_norm in-place via ref_norm_bf16 -> out_text_bf16
    launch_rmsnorm_bf16(out_text_bf16, refiner_final_norm_w_, out_text_bf16, L_txt, hidden, dims_.final_norm_eps, stream);
    return true;
}

bool H3NonBlockModules::forward_video_patch_embed(
    const kernels::BlasLtContext& blas,
    const float* video_ncthw_f32,
    int32_t T,
    int32_t H,
    int32_t W,
    __hip_bfloat16* out_tokens_bf16,
    float* out_patches_f32_opt,
    float* out_proj_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    const int32_t pt = dims_.patch_t;
    const int32_t ph = dims_.patch_h;
    const int32_t pw = dims_.patch_w;
    const int32_t T_pad = ((T + pt - 1) / pt) * pt;
    const int32_t H_pad = ((H + ph - 1) / ph) * ph;
    const int32_t W_pad = ((W + pw - 1) / pw) * pw;
    const int32_t n_tok = (T_pad / pt) * (H_pad / ph) * (W_pad / pw);
    if (n_tok <= 0 || n_tok > ws.max_video_tokens) {
        if (err) *err = "Invalid video token count in forward_video_patch_embed";
        return false;
    }

    float* patches_buf = out_patches_f32_opt ? out_patches_f32_opt : ws.patch_buf_f32;

    launch_patchify_video_f32(
        video_ncthw_f32, patches_buf,
        dims_.video_channels, T, H, W, H_pad, W_pad, pt, ph, pw, stream);

    if (out_proj_f32_opt) {
        if (!blas.linear_f32(
                patches_buf, video_patch_w_, video_patch_b_, out_proj_f32_opt,
                n_tok, dims_.hidden_size, dims_.video_patch_dim, stream, err)) {
            return false;
        }
        launch_f32_to_bf16(out_proj_f32_opt, out_tokens_bf16, static_cast<int64_t>(n_tok) * dims_.hidden_size, stream);
    } else {
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : n_tok;
        for (int32_t r0 = 0; r0 < n_tok; r0 += chunk) {
            const int32_t c_len = std::min(chunk, n_tok - r0);
            if (!blas.linear_f32(
                    patches_buf + static_cast<int64_t>(r0) * dims_.video_patch_dim,
                    video_patch_w_, video_patch_b_, ws.proj_f32,
                    c_len, dims_.hidden_size, dims_.video_patch_dim, stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                ws.proj_f32,
                out_tokens_bf16 + static_cast<int64_t>(r0) * dims_.hidden_size,
                static_cast<int64_t>(c_len) * dims_.hidden_size, stream);
        }
    }
    return true;
}

bool H3NonBlockModules::forward_audio_patch_embed(
    const kernels::BlasLtContext& blas,
    const float* audio_f32,
    int32_t Ta,
    __hip_bfloat16* out_tokens_bf16,
    float* out_packed_f32_opt,
    float* out_proj_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (!audio_patch_w_) {
        if (err) *err = "Model has no audio_patch_proj weights";
        return false;
    }
    const int32_t n_tok = dims_.audio_channels * Ta;
    if (n_tok <= 0 || n_tok > ws.max_audio_tokens) {
        if (err) *err = "Invalid audio token count in forward_audio_patch_embed";
        return false;
    }

    float* packed_buf = out_packed_f32_opt ? out_packed_f32_opt : ws.patch_buf_f32;

    launch_pack_audio_f32(audio_f32, packed_buf, dims_.audio_patch_dim, dims_.audio_channels, Ta, stream);
    if (out_proj_f32_opt) {
        if (!blas.linear_f32(
                packed_buf, audio_patch_w_, audio_patch_b_, out_proj_f32_opt,
                n_tok, dims_.hidden_size, dims_.audio_patch_dim, stream, err)) {
            return false;
        }
        launch_f32_to_bf16(out_proj_f32_opt, out_tokens_bf16, static_cast<int64_t>(n_tok) * dims_.hidden_size, stream);
    } else {
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : n_tok;
        for (int32_t r0 = 0; r0 < n_tok; r0 += chunk) {
            const int32_t c_len = std::min(chunk, n_tok - r0);
            if (!blas.linear_f32(
                    packed_buf + static_cast<int64_t>(r0) * dims_.audio_patch_dim,
                    audio_patch_w_, audio_patch_b_, ws.proj_f32,
                    c_len, dims_.hidden_size, dims_.audio_patch_dim, stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                ws.proj_f32,
                out_tokens_bf16 + static_cast<int64_t>(r0) * dims_.hidden_size,
                static_cast<int64_t>(c_len) * dims_.hidden_size, stream);
        }
    }
    return true;
}

bool H3NonBlockModules::forward_rope_from_f64(
    const double* pos_f64_dev,
    int32_t S,
    float* out_cos_f32,
    float* out_sin_f32,
    hipStream_t stream) const
{
    if (S <= 0 || !rope_inv_freq_) return false;
    launch_rope_3axis_cos_sin_from_f64(
        pos_f64_dev, rope_inv_freq_, out_cos_f32, out_sin_f32, S, dims_.rope_inv_freq_len, stream);
    return true;
}

bool H3NonBlockModules::forward_rope_from_f32(
    const float* pos_f32_dev,
    int32_t S,
    float* out_cos_f32,
    float* out_sin_f32,
    hipStream_t stream) const
{
    if (S <= 0 || !rope_inv_freq_) return false;
    launch_rope_3axis_cos_sin_from_f32(
        pos_f32_dev, rope_inv_freq_, out_cos_f32, out_sin_f32, S, dims_.rope_inv_freq_len, stream);
    return true;
}

bool H3NonBlockModules::forward_final_layer(
    const kernels::BlasLtContext& blas,
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    ModSegment video_seg,
    float* out_video_rows_f32,
    const ModSegment* audio_seg_opt,
    float* out_audio_rows_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err,
    const float* t_emb_f32_opt) const
{
    if (M <= 0 || M > ws.max_m) {
        if (err) *err = "Invalid M in forward_final_layer";
        return false;
    }
    const int32_t hidden = dims_.hidden_size;
    const int32_t adaln_out = dims_.final_modalities * 2 * hidden;

    // 1. (apply_silu ? SiLU(t_emb) : t_emb) -> adaln_proj.linear (BF16)
    if (dims_.use_adaln_curves && final_adaln_w_raw_ != nullptr && t_emb_f32_opt != nullptr && dims_.time_embed_dim <= 64) {
        if (launch_pruned_adaln_linear_bf16(
                t_emb_bf16, final_adaln_w_raw_, final_adaln_w_dtype_,
                final_adaln_b_raw_, final_adaln_b_dtype_, ws.final_adaln_bf16,
                M, dims_.time_embed_dim, adaln_out, stream, /*apply_silu=*/false, t_emb_f32_opt) != hipSuccess) {
            if (err) *err = "launch_pruned_adaln_linear_bf16 failed in forward_final_layer";
            return false;
        }
    } else {
        const __hip_bfloat16* adaln_in = t_emb_bf16;
        if (!dims_.use_adaln_curves) {
            launch_silu_bf16(t_emb_bf16, ws.final_tsilu_bf16, static_cast<int64_t>(M) * dims_.time_embed_dim, stream);
            adaln_in = ws.final_tsilu_bf16;
        }
        if (!blas.linear_bf16(
                adaln_in, final_adaln_w_, final_adaln_b_, ws.final_adaln_bf16,
                M, adaln_out, dims_.time_embed_dim, stream, err)) {
            return false;
        }
    }

    // 2. Video segment modulate -> FP32 -> video_out (FP32, chunked to cap proj_f32 VRAM)
    const int32_t v_len = video_seg.stop - video_seg.start;
    if (v_len > 0 && out_video_rows_f32) {
        if (v_len > std::max(ws.max_video_tokens, ws.max_audio_tokens)) {
            if (err) *err = "video_seg length exceeds workspace max_video_tokens";
            return false;
        }
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : v_len;
        for (int32_t r0 = 0; r0 < v_len; r0 += chunk) {
            const int32_t c_len = std::min(chunk, v_len - r0);
            launch_final_modulate_to_f32(
                x_bf16, final_norm_w_, ws.final_adaln_bf16, ws.proj_f32,
                video_seg.start + r0, c_len, video_seg.mod_row, hidden, dims_.final_norm_eps, stream);
            if (!blas.linear_f32(
                    ws.proj_f32, final_video_w_, final_video_b_,
                    out_video_rows_f32 + static_cast<int64_t>(r0) * dims_.video_patch_dim,
                    c_len, dims_.video_patch_dim, hidden, stream, err)) {
                return false;
            }
        }
    }

    // 3. Optional Audio segment modulate -> FP32 -> audio_out (FP32, chunked to cap proj_f32 VRAM)
    if (audio_seg_opt && out_audio_rows_f32_opt && final_audio_w_) {
        const int32_t a_len = audio_seg_opt->stop - audio_seg_opt->start;
        if (a_len > std::max(ws.max_video_tokens, ws.max_audio_tokens)) {
            if (err) *err = "audio_seg length exceeds workspace max_audio_tokens";
            return false;
        }
        if (a_len > 0) {
            const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : a_len;
            for (int32_t r0 = 0; r0 < a_len; r0 += chunk) {
                const int32_t c_len = std::min(chunk, a_len - r0);
                launch_final_modulate_to_f32(
                    x_bf16, final_norm_w_, ws.final_adaln_bf16, ws.proj_f32,
                    audio_seg_opt->start + r0, c_len, audio_seg_opt->mod_row, hidden, dims_.final_norm_eps, stream);
                if (!blas.linear_f32(
                        ws.proj_f32, final_audio_w_, final_audio_b_,
                        out_audio_rows_f32_opt + static_cast<int64_t>(r0) * dims_.audio_patch_dim,
                        c_len, dims_.audio_patch_dim, hidden, stream, err)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool H3NonBlockModules::precompute_final_adaln_table(
    const kernels::BlasLtContext& blas,
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    __hip_bfloat16* out_final_adaln_bf16,
    __hip_bfloat16* scratch_tsilu_bf16,
    hipStream_t stream,
    std::string* err,
    const float* t_emb_f32_opt) const
{
    if (M <= 0 || !t_emb_bf16 || !out_final_adaln_bf16 || !scratch_tsilu_bf16) {
        if (err) *err = "Invalid arguments in precompute_final_adaln_table";
        return false;
    }
    if (!final_adaln_w_) {
        if (err) *err = "FinalLayer AdaLN weights not loaded";
        return false;
    }
    const int32_t adaln_out = dims_.final_modalities * 2 * dims_.hidden_size;
    if (dims_.use_adaln_curves && final_adaln_w_raw_ != nullptr && t_emb_f32_opt != nullptr && dims_.time_embed_dim <= 64) {
        if (launch_pruned_adaln_linear_bf16(
                t_emb_bf16, final_adaln_w_raw_, final_adaln_w_dtype_,
                final_adaln_b_raw_, final_adaln_b_dtype_, out_final_adaln_bf16,
                M, dims_.time_embed_dim, adaln_out, stream, /*apply_silu=*/false, t_emb_f32_opt) != hipSuccess) {
            if (err) *err = "launch_pruned_adaln_linear_bf16 failed in precompute_final_adaln_table";
            return false;
        }
        return true;
    }
    const __hip_bfloat16* adaln_in = t_emb_bf16;
    if (!dims_.use_adaln_curves) {
        launch_silu_bf16(t_emb_bf16, scratch_tsilu_bf16, static_cast<int64_t>(M) * dims_.time_embed_dim, stream);
        adaln_in = scratch_tsilu_bf16;
    }
    return blas.linear_bf16(
        adaln_in, final_adaln_w_, final_adaln_b_, out_final_adaln_bf16,
        M, adaln_out, dims_.time_embed_dim, stream, err);
}

bool H3NonBlockModules::forward_video_patch_embed_fused_bf16(
    const float* video_ncthw_f32,
    int32_t T,
    int32_t H,
    int32_t W,
    __hip_bfloat16* out_tokens_bf16,
    hipStream_t stream,
    std::string* err) const
{
    return forward_video_patch_embed_fused_permuted_bf16(
        video_ncthw_f32, T, H, W, out_tokens_bf16,
        /*d_perm_idx_opt=*/nullptr, /*perm_index_bias=*/0, stream, err);
}

bool H3NonBlockModules::forward_video_patch_embed_fused_permuted_bf16(
    const float* video_ncthw_f32,
    int32_t T,
    int32_t H,
    int32_t W,
    __hip_bfloat16* out_tokens_bf16,
    const int32_t* d_perm_idx_opt,
    int32_t perm_index_bias,
    hipStream_t stream,
    std::string* err) const
{
    if (!video_ncthw_f32 || !out_tokens_bf16 || (!video_patch_w_ && !(video_patch_w_hi_ && video_patch_w_lo_)) ||
        T <= 0 || H <= 0 || W <= 0) {
        if (err) *err = "Invalid arguments in forward_video_patch_embed_fused_permuted_bf16";
        return false;
    }
    const int32_t pt = dims_.patch_t;
    const int32_t ph = dims_.patch_h;
    const int32_t pw = dims_.patch_w;
    const int32_t t_tok = (T + pt - 1) / pt;
    const int32_t h_tok = (H + ph - 1) / ph;
    const int32_t w_tok = (W + pw - 1) / pw;
    if (t_tok <= 0 || h_tok <= 0 || w_tok <= 0) {
        if (err) *err = "Invalid token grid in forward_video_patch_embed_fused_permuted_bf16";
        return false;
    }
    launch_video_patch_embed_fused_permuted_ozaki_bf16(
        video_ncthw_f32, video_patch_w_hi_, video_patch_w_lo_, video_patch_w_, video_patch_b_,
        out_tokens_bf16, d_perm_idx_opt, perm_index_bias,
        dims_.video_channels, T, H, W, t_tok, h_tok, w_tok, pt, ph, pw,
        dims_.hidden_size, stream);
    return true;
}

bool H3NonBlockModules::forward_audio_patch_embed_fused_bf16(
    const float* audio_f32,
    int32_t Ta,
    __hip_bfloat16* out_tokens_bf16,
    hipStream_t stream,
    std::string* err) const
{
    if (!audio_f32 || !out_tokens_bf16 || !audio_patch_w_ || Ta <= 0) {
        if (err) *err = "Invalid arguments in forward_audio_patch_embed_fused_bf16";
        return false;
    }
    launch_audio_patch_embed_fused_bf16(
        audio_f32, audio_patch_w_, audio_patch_b_, out_tokens_bf16,
        dims_.audio_patch_dim, dims_.audio_channels, Ta, dims_.hidden_size, stream);
    return true;
}

bool H3NonBlockModules::forward_final_layer_fused_unpatchify(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* precomp_final_adaln_bf16,
    ModSegment video_seg,
    int32_t vid_t,
    int32_t vid_h,
    int32_t vid_w,
    int32_t vid_h_pad,
    int32_t vid_w_pad,
    float* out_video_vpred_f32,
    const ModSegment* audio_seg_opt,
    int32_t aud_t,
    float* out_audio_vpred_f32_opt,
    hipStream_t stream,
    std::string* err,
    const int32_t* d_vid_mod_row_opt,
    const int32_t* d_aud_mod_row_opt,
    hipStream_t audio_stream_opt) const
{
    if (!x_bf16 || !precomp_final_adaln_bf16 || !final_norm_w_) {
        if (err) *err = "Invalid arguments in forward_final_layer_fused_unpatchify";
        return false;
    }
    const int32_t hidden = dims_.hidden_size;
    const int32_t v_len = video_seg.stop - video_seg.start;
    const bool do_video = (v_len > 0 && out_video_vpred_f32 != nullptr);
    int32_t a_len = 0;
    bool do_audio = false;
    if (audio_seg_opt && out_audio_vpred_f32_opt && aud_t > 0 && final_audio_w_) {
        a_len = audio_seg_opt->stop - audio_seg_opt->start;
        do_audio = (a_len > 0);
    }

    int32_t pt = 0;
    int32_t ph = 0;
    int32_t pw = 0;
    int32_t h_tok = 0;
    int32_t w_tok = 0;
    if (do_video) {
        if (!final_video_w_) {
            if (err) *err = "FinalLayer video_out weights not loaded";
            return false;
        }
        pt = dims_.patch_t;
        ph = dims_.patch_h;
        pw = dims_.patch_w;
        h_tok = vid_h_pad / ph;
        w_tok = vid_w_pad / pw;
        if (h_tok <= 0 || w_tok <= 0 || vid_t <= 0 || vid_h <= 0 || vid_w <= 0) {
            if (err) *err = "Invalid video shape in forward_final_layer_fused_unpatchify";
            return false;
        }
    }

    const bool use_dual_stream =
        (do_video && do_audio && audio_stream_opt != nullptr && audio_stream_opt != stream);
    if (use_dual_stream) {
        hipEvent_t ev_fork = nullptr;
        hipEvent_t ev_join = nullptr;
        hipError_t herr = hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming);
        if (herr != hipSuccess) {
            if (err) *err = std::string("hipEventCreateWithFlags(ev_fork) failed: ") + hipGetErrorString(herr);
            return false;
        }
        herr = hipEventCreateWithFlags(&ev_join, hipEventDisableTiming);
        if (herr != hipSuccess) {
            (void)hipEventDestroy(ev_fork);
            if (err) *err = std::string("hipEventCreateWithFlags(ev_join) failed: ") + hipGetErrorString(herr);
            return false;
        }
        herr = hipEventRecord(ev_fork, stream);
        if (herr == hipSuccess) {
            herr = hipStreamWaitEvent(audio_stream_opt, ev_fork, 0);
        }
        if (herr != hipSuccess) {
            (void)hipEventDestroy(ev_fork);
            (void)hipEventDestroy(ev_join);
            if (err) *err = std::string("FinalLayer dual-stream fork sync failed: ") + hipGetErrorString(herr);
            return false;
        }

        launch_final_modulate_linear_unpack_audio_v2_bf16split(
            x_bf16, final_norm_w_, precomp_final_adaln_bf16,
            final_audio_w_hi_, final_audio_w_lo_, final_audio_w_, final_audio_b_, out_audio_vpred_f32_opt,
            audio_seg_opt->start, a_len, audio_seg_opt->mod_row, d_aud_mod_row_opt,
            hidden, dims_.final_norm_eps,
            dims_.audio_patch_dim, dims_.audio_channels, aud_t,
            /*negate_output=*/true, audio_stream_opt);

        launch_final_modulate_linear_unpatchify_video_v2_bf16split(
            x_bf16, final_norm_w_, precomp_final_adaln_bf16,
            final_video_w_hi_, final_video_w_lo_, final_video_w_, final_video_b_, out_video_vpred_f32,
            video_seg.start, v_len, video_seg.mod_row, d_vid_mod_row_opt,
            hidden, dims_.final_norm_eps,
            dims_.video_channels, h_tok, w_tok, pt, ph, pw,
            vid_t, vid_h, vid_w, /*negate_output=*/true, stream);

        herr = hipEventRecord(ev_join, audio_stream_opt);
        if (herr == hipSuccess) {
            herr = hipStreamWaitEvent(stream, ev_join, 0);
        }
        (void)hipEventDestroy(ev_fork);
        (void)hipEventDestroy(ev_join);
        if (herr != hipSuccess) {
            if (err) *err = std::string("FinalLayer dual-stream join sync failed: ") + hipGetErrorString(herr);
            return false;
        }
        return true;
    }

    if (do_video) {
        launch_final_modulate_linear_unpatchify_video_v2_bf16split(
            x_bf16, final_norm_w_, precomp_final_adaln_bf16,
            final_video_w_hi_, final_video_w_lo_, final_video_w_, final_video_b_, out_video_vpred_f32,
            video_seg.start, v_len, video_seg.mod_row, d_vid_mod_row_opt,
            hidden, dims_.final_norm_eps,
            dims_.video_channels, h_tok, w_tok, pt, ph, pw,
            vid_t, vid_h, vid_w, /*negate_output=*/true, stream);
    }

    if (do_audio) {
        launch_final_modulate_linear_unpack_audio_v2_bf16split(
            x_bf16, final_norm_w_, precomp_final_adaln_bf16,
            final_audio_w_hi_, final_audio_w_lo_, final_audio_w_, final_audio_b_, out_audio_vpred_f32_opt,
            audio_seg_opt->start, a_len, audio_seg_opt->mod_row, d_aud_mod_row_opt,
            hidden, dims_.final_norm_eps,
            dims_.audio_patch_dim, dims_.audio_channels, aud_t,
            /*negate_output=*/true, stream);
    }
    return true;
}

bool H3NonBlockModules::update_pdd_video_head_gpu(
    const float* block_weights_host,
    int32_t num_weights,
    hipStream_t stream,
    std::string* err)
{
    if (dims_.pdd_steps <= 1) {
        return true;
    }
    if (!block_weights_host || num_weights != dims_.pdd_steps) {
        if (err) *err = "Invalid block_weights length in update_pdd_video_head_gpu";
        return false;
    }
    if (!pdd_video_w_bank_dev_ || !pdd_video_b_bank_dev_ || !pdd_block_weights_dev_ ||
        !final_video_w_mut_ || !final_video_b_mut_) {
        if (err) *err = "PDD GPU video_out bank or active slot not allocated";
        return false;
    }
    const hipError_t herr = hipMemcpyAsync(
        pdd_block_weights_dev_,
        block_weights_host,
        static_cast<size_t>(num_weights) * sizeof(float),
        hipMemcpyHostToDevice,
        stream);
    if (herr != hipSuccess) {
        if (err) {
            *err = std::string("hipMemcpyAsync failed for PDD block_weights: ") + hipGetErrorString(herr);
        }
        return false;
    }
    launch_blend_pdd_video_head_f32_and_bf16split(
        pdd_video_w_bank_dev_,
        pdd_video_b_bank_dev_,
        pdd_block_weights_dev_,
        final_video_w_mut_,
        final_video_b_mut_,
        final_video_w_hi_mut_,
        final_video_w_lo_mut_,
        dims_.pdd_steps,
        dims_.video_patch_dim,
        dims_.hidden_size,
        stream);
    return true;
}

bool H3NonBlockModules::update_pdd_video_head(
    const float* block_weights,
    int32_t num_weights,
    hipStream_t stream,
    PinnedStagingBuffer* h2d_stage,
    std::string* err)
{
    if (dims_.pdd_steps <= 1) {
        return true;
    }
    if (!block_weights || num_weights != dims_.pdd_steps) {
        if (err) *err = "Invalid block_weights length in update_pdd_video_head";
        return false;
    }
    if (!final_video_w_mut_ || !final_video_b_mut_) {
        if (err) *err = "PDD active video_out device slot not allocated";
        return false;
    }
    if (pdd_video_w_bank_dev_ != nullptr &&
        pdd_video_b_bank_dev_ != nullptr &&
        pdd_block_weights_dev_ != nullptr) {
        return update_pdd_video_head_gpu(block_weights, num_weights, stream, err);
    }
    const size_t out_dim = static_cast<size_t>(dims_.video_patch_dim);
    const size_t in_dim = static_cast<size_t>(dims_.hidden_size);
    const size_t head_w_elems = out_dim * in_dim;
    const size_t head_b_elems = out_dim;
    if (pdd_video_w_bank_host_.size() < static_cast<size_t>(dims_.pdd_steps) * head_w_elems ||
        pdd_video_b_bank_host_.size() < static_cast<size_t>(dims_.pdd_steps) * head_b_elems) {
        if (err) *err = "PDD host weight bank not populated";
        return false;
    }

    std::vector<float> w_eff(head_w_elems);
    std::vector<float> b_eff(head_b_elems);
    const float bw0 = block_weights[0];
    for (size_t i = 0; i < head_w_elems; ++i) {
        w_eff[i] = bw0 * pdd_video_w_bank_host_[i];
    }
    for (size_t r = 0; r < head_b_elems; ++r) {
        b_eff[r] = bw0 * pdd_video_b_bank_host_[r];
    }
    for (int32_t k = 1; k < dims_.pdd_steps; ++k) {
        const float wk = block_weights[k];
        if (wk == 0.0f) continue;
        const float* src_w = pdd_video_w_bank_host_.data() + static_cast<size_t>(k) * head_w_elems;
        const float* src_b = pdd_video_b_bank_host_.data() + static_cast<size_t>(k) * head_b_elems;
        for (size_t i = 0; i < head_w_elems; ++i) {
            w_eff[i] += wk * src_w[i];
        }
        for (size_t r = 0; r < head_b_elems; ++r) {
            b_eff[r] += wk * src_b[r];
        }
    }

    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer* stg = h2d_stage;
    if (!stg) {
        const size_t need = std::max<size_t>(head_w_elems * sizeof(float), 64ull << 10);
        if (!local_stage.init(std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes, need))) {
            if (err) *err = "hipHostMalloc failed for PDD video_out staging";
            return false;
        }
        stg = &local_stage;
    }

    if (!stg->h2d(final_video_w_mut_, w_eff.data(), head_w_elems * sizeof(float), stream) ||
        !stg->h2d(final_video_b_mut_, b_eff.data(), head_b_elems * sizeof(float), stream)) {
        if (err) *err = "Pinned H2D failed updating PDD active video_out F32 weights";
        return false;
    }
    if (final_video_w_hi_mut_ && final_video_w_lo_mut_) {
        std::vector<uint16_t> h_hi(head_w_elems);
        std::vector<uint16_t> h_lo(head_w_elems);
        for (size_t i = 0; i < head_w_elems; ++i) {
            const float w = w_eff[i];
            const uint16_t hi = f32_to_bf16_rne_bits(w);
            const uint16_t lo = f32_to_bf16_rne_bits(w - bf16_bits_to_f32(hi));
            h_hi[i] = hi;
            h_lo[i] = lo;
        }
        const size_t bf16_bytes = head_w_elems * sizeof(__hip_bfloat16);
        if (!stg->h2d(final_video_w_hi_mut_, h_hi.data(), bf16_bytes, stream) ||
            !stg->h2d(final_video_w_lo_mut_, h_lo.data(), bf16_bytes, stream)) {
            if (err) *err = "Pinned H2D failed updating PDD active video_out BF16 pair";
            return false;
        }
    }
    return true;
}

bool H3NonBlockModules::snapshot_refiner_clean_backup(hipStream_t stream, std::string* err) {
    if (refiner_layers_.empty() || dims_.hidden_size <= 0 || dims_.num_heads <= 0 ||
        dims_.head_dim <= 0 || dims_.ffn_size <= 0) {
        if (err) *err = "TokenRefiner weights not loaded before snapshot_refiner_clean_backup";
        return false;
    }
    const size_t hidden = static_cast<size_t>(dims_.hidden_size);
    const size_t head_dim = static_cast<size_t>(dims_.head_dim);
    const size_t inner = static_cast<size_t>(dims_.num_heads) * head_dim;
    const size_t ffn = static_cast<size_t>(dims_.ffn_size);

    const size_t per_layer_elems =
        hidden + hidden + (3ull * inner * hidden) + head_dim + head_dim +
        (hidden * inner) + (2ull * ffn * hidden) + (hidden * ffn);
    const size_t total_elems = refiner_layers_.size() * per_layer_elems;

    refiner_clean_backup_host_.resize(total_elems);
    PinnedStagingBuffer stage;
    if (!stage.init()) {
        refiner_clean_backup_host_.clear();
        if (err) *err = "PinnedStagingBuffer::init failed in snapshot_refiner_clean_backup";
        return false;
    }

    size_t off = 0;
    auto copy_out = [&](const __hip_bfloat16* dev_ptr, size_t elems) -> bool {
        if (!dev_ptr) {
            if (err) *err = "Null refiner weight pointer in snapshot_refiner_clean_backup";
            return false;
        }
        if (!stage.d2h(refiner_clean_backup_host_.data() + off, dev_ptr, elems * sizeof(uint16_t), stream)) {
            if (err) *err = "Pinned D2H failed in snapshot_refiner_clean_backup";
            return false;
        }
        off += elems;
        return true;
    };

    for (const auto& rw : refiner_layers_) {
        if (!copy_out(rw.norm1_w, hidden) ||
            !copy_out(rw.norm2_w, hidden) ||
            !copy_out(rw.qkv_w, 3ull * inner * hidden) ||
            !copy_out(rw.q_norm_w, head_dim) ||
            !copy_out(rw.k_norm_w, head_dim) ||
            !copy_out(rw.out_w, hidden * inner) ||
            !copy_out(rw.fc1_w, 2ull * ffn * hidden) ||
            !copy_out(rw.fc2_w, hidden * ffn)) {
            refiner_clean_backup_host_.clear();
            return false;
        }
    }
    return true;
}

bool H3NonBlockModules::restore_refiner_clean_backup(hipStream_t stream, std::string* err) {
    if (refiner_layers_.empty() || refiner_clean_backup_host_.empty()) {
        if (err) *err = "TokenRefiner clean backup not available in restore_refiner_clean_backup";
        return false;
    }
    const size_t hidden = static_cast<size_t>(dims_.hidden_size);
    const size_t head_dim = static_cast<size_t>(dims_.head_dim);
    const size_t inner = static_cast<size_t>(dims_.num_heads) * head_dim;
    const size_t ffn = static_cast<size_t>(dims_.ffn_size);
    const size_t per_layer_elems =
        hidden + hidden + (3ull * inner * hidden) + head_dim + head_dim +
        (hidden * inner) + (2ull * ffn * hidden) + (hidden * ffn);
    const size_t expected_elems = refiner_layers_.size() * per_layer_elems;
    if (refiner_clean_backup_host_.size() != expected_elems) {
        if (err) *err = "TokenRefiner clean backup size mismatch in restore_refiner_clean_backup";
        return false;
    }

    DoublePinnedStagingBuffer stage;
    if (!stage.init()) {
        if (err) *err = "DoubleBufferedPinnedStage::init failed in restore_refiner_clean_backup";
        return false;
    }

    size_t off = 0;
    auto copy_in = [&](const __hip_bfloat16* dev_ptr, size_t elems) -> bool {
        if (!dev_ptr) {
            if (err) *err = "Null refiner weight pointer in restore_refiner_clean_backup";
            return false;
        }
        if (!stage.h2d_async(const_cast<__hip_bfloat16*>(dev_ptr),
                             refiner_clean_backup_host_.data() + off,
                             elems * sizeof(uint16_t), stream)) {
            if (err) *err = "Pinned H2D failed in restore_refiner_clean_backup";
            return false;
        }
        off += elems;
        return true;
    };

    for (const auto& rw : refiner_layers_) {
        if (!copy_in(rw.norm1_w, hidden) ||
            !copy_in(rw.norm2_w, hidden) ||
            !copy_in(rw.qkv_w, 3ull * inner * hidden) ||
            !copy_in(rw.q_norm_w, head_dim) ||
            !copy_in(rw.k_norm_w, head_dim) ||
            !copy_in(rw.out_w, hidden * inner) ||
            !copy_in(rw.fc1_w, 2ull * ffn * hidden) ||
            !copy_in(rw.fc2_w, hidden * ffn)) {
            return false;
        }
    }
    if (!stage.flush()) {
        if (err) *err = "DoubleBufferedPinnedStage::flush failed in restore_refiner_clean_backup";
        return false;
    }
    return true;
}

} // namespace r9700::models::h3

#include "app/h3_full_parity_runner.hpp"

#include "app/h3_cli.hpp"
#include "app/h3_pipeline_runner.hpp"
#include "app/h3_release_manifest.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"
#include "codecs/image_vae/h3_image_vae.hpp"
#include "codecs/qwen3vl/h3_ref_image_packer.hpp"
#include "codecs/qwen3vl/qwen3vl_encoder.hpp"
#include "codecs/qwen3vl/qwen3vl_prompt_cache.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "codecs/video_vae/av_mux_io.hpp"
#include "codecs/video_vae/ref_media_io.hpp"
#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_gpu.hpp"
#include "kernels/tensor_blend.hpp"
#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_controlnet_gpu.hpp"
#include "models/h3/h3_controlnet_prep.hpp"
#include "models/h3/h3_image_pipeline.hpp"
#include "models/h3/h3_latent_relay.hpp"
#include "models/h3/h3_model.hpp"
#include "r9700/paths.hpp"
#include "h3/h3_paths.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <hip/hip_runtime.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

namespace r9700::app {
namespace {
namespace fs = std::filesystem;
using namespace r9700::models::h3;

struct ResolvedParityPaths {
    std::string models_dir;
    std::string tokenizer_dir;
    std::string qwen_path;
    std::string dit_path;
    std::string upscaler_path;
    std::string video_vae_enc_path;
    std::string video_vae_dec_path;
    std::string audio_vae_path;
    std::string image_vae_path;
};

std::string resolve_tokenizer_dir(const ParityCliRequest& req, const std::string& models_dir) {
    if (!req.tokenizer_dir.empty()) return req.tokenizer_dir;
    std::error_code ec;
    const fs::path base(models_dir);
    const std::array<fs::path, 3> candidates = {
        base / "tokenizer",
        base / "qwen25_tokenizer",
        base / "text_encoders" / "qwen25_tokenizer",
    };
    for (const auto& cand : candidates) {
        if (fs::exists(cand / "vocab.json", ec)) return cand.string();
    }
    for (const auto& cand : candidates) {
        if (fs::is_directory(cand, ec)) return cand.string();
    }
    return r9700::models::h3::default_tokenizer_dir();
}

ResolvedParityPaths resolve_live_paths(const ParityCliRequest& req) {
    ResolvedParityPaths p;
    p.models_dir = req.models_dir.empty() ? r9700::models::h3::default_models_dir() : req.models_dir;
    p.tokenizer_dir = resolve_tokenizer_dir(req, p.models_dir);
    const fs::path base(p.models_dir);
    p.qwen_path = !req.qwen_model_path.empty()
        ? req.qwen_model_path : (base / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors").string();
    if (!req.dit_model_path.empty()) {
        p.dit_path = req.dit_model_path;
    } else if (req.mode == H3GenerationMode::FL2VA) {
        const fs::path unpruned = base / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors";
        p.dit_path = fs::exists(unpruned)
            ? unpruned.string() : (base / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors").string();
    } else if (req.mode == H3GenerationMode::H3Image) {
        const fs::path img_i8 = base / "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
        const fs::path img_bf16 = base / "diffusion_models/minimax_h3_image_pruned_bf16.safetensors";
        if (fs::exists(img_i8)) p.dit_path = img_i8.string();
        else if (fs::exists(img_bf16)) p.dit_path = img_bf16.string();
        else p.dit_path = (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string();
    } else {
        p.dit_path = (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string();
    }
    p.upscaler_path = !req.upscaler_3d_path.empty()
        ? req.upscaler_3d_path : (base / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors").string();
    p.video_vae_enc_path = !req.video_vae_path.empty()
        ? req.video_vae_path : (base / "vae/minimax_h3_video_vae_fp16.safetensors").string();
    p.video_vae_dec_path = !req.video_vae_path.empty()
        ? req.video_vae_path
        : (base / (req.video_vae_mode == "int8" ? "vae/minimax_h3_video_vae_int8_convrot.safetensors"
                                                : "vae/minimax_h3_video_vae_fp16.safetensors")).string();
    p.audio_vae_path = !req.audio_vae_path.empty()
        ? req.audio_vae_path : (base / "vae/minimax_h3_audio_vae_fp32.safetensors").string();
    p.image_vae_path = !req.image_vae_path.empty()
        ? req.image_vae_path : (base / "vae/minimax_h3_image_vae_fp16.safetensors").string();
    return p;
}

std::string resolve_lora_file(const std::string& models_dir, const std::string& raw_path) {
    if (raw_path.empty() || fs::exists(raw_path)) return raw_path;
    const fs::path cand = fs::path(models_dir) / "loras" / raw_path;
    return fs::exists(cand) ? cand.string() : raw_path;
}

std::string resolve_controlnet_file(const std::string& models_dir, const std::string& raw_path) {
    if (raw_path.empty() || fs::exists(raw_path)) return raw_path;
    const fs::path cand_mp = fs::path(models_dir) / "model_patches" / raw_path;
    if (fs::exists(cand_mp)) return cand_mp.string();
    const fs::path cand_cn = fs::path(models_dir) / "controlnet" / raw_path;
    if (fs::exists(cand_cn)) return cand_cn.string();
    return raw_path;
}

std::string resolve_prompt_cache_dir_path(const ParityCliRequest& req, const ParityWarmContext* warm_ctx) {
    if (!req.prompt_cache_dir.empty()) return req.prompt_cache_dir;
    if (warm_ctx && !warm_ctx->prompt_cache_dir().empty()) return warm_ctx->prompt_cache_dir();
    if (const char* env = std::getenv("H3_PROMPT_CACHE_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    return r9700::models::h3::default_cache_dir("prompt_cache").string();
}

std::string resolve_default_turbo_lora(const std::string& models_dir, H3GenerationMode mode) {
    const fs::path ldir = fs::path(models_dir) / "loras";
    if (mode == H3GenerationMode::FL2VA) {
        const fs::path fl = ldir / "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors";
        if (fs::exists(fl)) return fl.string();
    } else if (mode == H3GenerationMode::Ref2VA) {
        const fs::path rf = ldir / "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors";
        if (fs::exists(rf)) return rf.string();
    }
    const fs::path t4 = ldir / "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors";
    return fs::exists(t4) ? t4.string() : std::string{};
}

bool sync_persistent_streams() {
    bool ok = true;
    for (hipStream_t st : {gpu_backend_compute_stream(), gpu_backend_dma_stream_0(), gpu_backend_dma_stream_1()}) {
        if (st != nullptr && hipStreamSynchronize(st) != hipSuccess) ok = false;
    }
    return ok;
}

struct LiveParityTelemetry {
    std::array<uint64_t, 4> peak_vram_mib{0, 0, 0, 0};  // 0=A, 1=B, 2=C, 3=D
    std::array<uint64_t, 4> pf_delta{0, 0, 0, 0};
    uint64_t total_card_peak_mib = 0;
    FrameQaReport frame_qa{};
    AudioQaReport audio_qa{};
    bool has_qa = false;
    bool video_vae_dec_is_int8 = false;
    bool long_take_windowed_executed = false;

    void record_peak(size_t stage_idx, bool subtract_retained = false) {
        const uint64_t used_mib = gpu_backend_read_vram_bytes() >> 20;
        const uint64_t mapped_mib = gpu_backend_vmm_pool().stage_mapped_bytes() >> 20;
        total_card_peak_mib = std::max(total_card_peak_mib, used_mib);
        if (stage_idx < peak_vram_mib.size()) {
            uint64_t val_mib = std::max<uint64_t>({1ULL, used_mib, mapped_mib});
            if (subtract_retained) {
                const uint64_t ret_mib = gpu_backend_retained_vram_bytes() >> 20;
                const uint64_t incr_mib = (used_mib > ret_mib) ? (used_mib - ret_mib) : 0ULL;
                val_mib = std::max<uint64_t>({1ULL, incr_mib, mapped_mib});
            }
            peak_vram_mib[stage_idx] = std::max(peak_vram_mib[stage_idx], val_mib);
        }
    }

    void add_pf_delta(size_t stage_idx, int64_t pf0, int64_t pf1) {
        if (stage_idx < pf_delta.size() && pf1 > pf0) {
            pf_delta[stage_idx] += static_cast<uint64_t>(pf1 - pf0);
        }
    }
};

using VideoEncodeFn = std::function<bool(
    const float* ncthw, int32_t nf, int32_t h, int32_t w,
    std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
    std::string* err)>;

using VideoControlEncodeU8Fn = std::function<bool(
    const uint8_t* src_thwc_u8, int32_t src_t, int32_t src_h, int32_t src_w,
    int32_t target_frames, int32_t dst_h, int32_t dst_w,
    int32_t crop_ref_w, int32_t crop_ref_h,
    std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
    std::string* err)>;

std::string build_encoded_prompt_extra_tag(
    const codecs::qwen3vl::H3EncodedPrompt& ep,
    const char* branch_label) {
    std::string buf;
    buf.reserve(288);
    buf += "v06_qwen3vl_quant=";
    buf += codecs::qwen3vl::kQwen3VLPromptCacheQuantTagV2;
    buf += ";branch=";
    buf += branch_label;
    buf += ";ids=";
    buf += codecs::qwen3vl::Qwen3VLPromptCache::sha256_hex(
        ep.expanded_token_ids.data(), ep.expanded_token_ids.size() * sizeof(int32_t));
    buf += ";tags=";
    buf += codecs::qwen3vl::Qwen3VLPromptCache::sha256_hex(
        ep.token_tags.data(), ep.token_tags.size() * sizeof(int32_t));
    buf += ";mrope=";
    buf += codecs::qwen3vl::Qwen3VLPromptCache::sha256_hex(
        ep.mrope_position_ids.data(), ep.mrope_position_ids.size() * sizeof(int64_t));
    buf += ";vspans=";
    buf += std::to_string(ep.vision_spans.size());
    for (const auto& sp : ep.vision_spans) {
        buf += ":";
        buf += std::to_string(sp.embed_start) + "," + std::to_string(sp.embed_size) + "," +
               std::to_string(sp.patch_data.grid_t) + "x" + std::to_string(sp.patch_data.grid_h) + "x" +
               std::to_string(sp.patch_data.grid_w) + ":";
        buf += codecs::qwen3vl::Qwen3VLPromptCache::sha256_hex(
            sp.patch_data.flatten_patches.data(), sp.patch_data.flatten_patches.size() * sizeof(float));
    }
    return std::string(codecs::qwen3vl::kQwen3VLPromptCacheQuantTagV2) + ":" +
           codecs::qwen3vl::Qwen3VLPromptCache::sha256_hex(buf);
}

std::string resolve_standby_backbone_path(const std::string& models_dir, bool active_is_image) {
    const fs::path base(models_dir.empty() ? r9700::models::h3::default_models_dir() : models_dir);
    std::error_code ec;
    if (active_is_image) {
        const fs::path vid = base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
        return fs::exists(vid, ec) ? vid.string() : std::string{};
    }
    const fs::path img_i8 = base / "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
    if (fs::exists(img_i8, ec)) return img_i8.string();
    const fs::path img_bf16 = base / "diffusion_models/minimax_h3_image_pruned_bf16.safetensors";
    if (fs::exists(img_bf16, ec)) return img_bf16.string();
    return {};
}

uint64_t query_file_size_bytes(const std::string& path) noexcept {
    if (path.empty()) return 0ULL;
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

struct HandoffRelaySlots {
    float* d_slot0 = nullptr; // Stage B1 output / Stage C input
    size_t slot0_bytes = 0;
    float* d_slot1 = nullptr; // Stage C output / Stage B2 output / Stage D input
    size_t slot1_bytes = 0;
    size_t total_bytes = 0;

    static size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

    bool ensure_slots(VmmPool& pool, size_t s0_bytes, size_t s1_bytes, std::string* err = nullptr) {
        const size_t a0 = align256(std::max<size_t>(s0_bytes, 256ULL));
        const size_t a1 = (s1_bytes > 0) ? align256(s1_bytes) : 0ULL;
        const size_t need = a0 + a1;
        void* base = pool.aperture_base(VmmAperture::Handoff);
        if (!base || pool.aperture_mapped_bytes(VmmAperture::Handoff) < need) {
            base = pool.allocate_aperture(VmmAperture::Handoff, need, err);
            if (!base) {
                reset_ptrs();
                return false;
            }
        }
        auto* b = static_cast<uint8_t*>(base);
        d_slot0 = reinterpret_cast<float*>(b);
        slot0_bytes = s0_bytes;
        d_slot1 = (a1 > 0) ? reinterpret_cast<float*>(b + a0) : nullptr;
        slot1_bytes = s1_bytes;
        total_bytes = need;
        return true;
    }

    void release(VmmPool& pool) noexcept {
        pool.release_aperture(VmmAperture::Handoff, VmmReleasePolicy::ReleaseToOs);
        reset_ptrs();
    }

    void reset_ptrs() noexcept {
        d_slot0 = nullptr;
        slot0_bytes = 0;
        d_slot1 = nullptr;
        slot1_bytes = 0;
        total_bytes = 0;
    }
};

}  // namespace

struct ParityWarmContext::Impl {
    Options opts{};
    std::string resolved_tokenizer_dir;
    codecs::qwen3vl::QwenBPETokenizer tokenizer;
    std::string resolved_cache_dir;
    std::unique_ptr<codecs::qwen3vl::Qwen3VLPromptCache> prompt_cache;
    std::unique_ptr<H3Model> resident_dit;
    uint64_t resident_dit_bytes = 0;
    // v0.6.0 Wave 2 Decision #5: Co-resident H3ImageVAE in VmmAperture::Transient (<3.0s H3-Image)
    std::shared_ptr<image_vae::H3ImageVAE> resident_image_vae;
    std::string resident_image_vae_path;
    int32_t resident_image_vae_max_h = 0;
    int32_t resident_image_vae_max_w = 0;
    uint64_t resident_image_vae_bytes = 0;
    H3StageManager stage_manager{};

    codecs::qwen3vl::Qwen3VLPromptCache* ensure_prompt_cache(const std::string& dir) {
        if (opts.no_prompt_cache || dir.empty()) return nullptr;
        if (!prompt_cache || resolved_cache_dir != dir) {
            prompt_cache = std::make_unique<codecs::qwen3vl::Qwen3VLPromptCache>(dir);
            resolved_cache_dir = dir;
        }
        return prompt_cache.get();
    }

    void release_image_vae(VmmPool* pool = nullptr) noexcept {
        if (resident_image_vae) {
            resident_image_vae->release_gpu(nullptr);
            resident_image_vae.reset();
        }
        if (pool) {
            pool->release_aperture(VmmAperture::Transient, VmmReleasePolicy::ReleaseToOs);
        }
        resident_image_vae_path.clear();
        resident_image_vae_max_h = 0;
        resident_image_vae_max_w = 0;
        resident_image_vae_bytes = 0;
    }

    void release_dit() noexcept {
        if (resident_dit) {
            resident_dit->release();
            resident_dit.reset();
        }
        resident_dit_bytes = 0;
        gpu_backend_set_retained_vram_bytes(0);
    }
};

ParityWarmContext::ParityWarmContext(Options opts) : impl_(std::make_unique<Impl>()) {
    impl_->opts = std::move(opts);
    if (impl_->opts.models_dir.empty()) impl_->opts.models_dir = r9700::models::h3::default_models_dir();
    if (!impl_->opts.no_prompt_cache) {
        if (!impl_->opts.prompt_cache_dir.empty()) {
            impl_->resolved_cache_dir = impl_->opts.prompt_cache_dir;
        } else if (const char* env = std::getenv("H3_PROMPT_CACHE_DIR"); env && env[0] != '\0') {
            impl_->resolved_cache_dir = env;
        } else {
            impl_->resolved_cache_dir = r9700::models::h3::default_cache_dir("prompt_cache").string();
        }
    }
    StageResidencyPolicy sp{};
    sp.allow_dit_image_residency = impl_->opts.resident_dit;
    sp.allow_dit_video_residency = impl_->opts.resident_dit;
    sp.max_post_free_leak_mib = kParityVmmPostFreeGateMiB;
    StageTeardownHooks sh{};
    sh.sync_device = [](std::string* err) {
        (void)sync_persistent_streams();
        if (hipDeviceSynchronize() != hipSuccess) {
            if (err) *err = "hipDeviceSynchronize failed in H3StageManager teardown";
            return false;
        }
        return true;
    };
    sh.release_vmm_blocks = [impl = impl_.get()]() {
        VmmPool& pool = gpu_backend_vmm_pool();
        impl->release_image_vae(&pool);
        impl->release_dit();
        pool.release_to_idle();
        (void)hipDeviceGraphMemTrim(0);
        hipMemPool_t dp = nullptr;
        if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp != nullptr) {
            (void)hipMemPoolTrimTo(dp, 0);
        }
        (void)hipDeviceSynchronize();
        // Wait briefly for amdgpu kernel TTM delayed_delete to reflect reclaimed 20 GiB BOs in sysfs.
        const uint64_t base = gpu_backend_vram_base_bytes();
        uint64_t used = gpu_backend_read_vram_bytes();
        for (int r = 0; r < 40 && used > base && ((used - base) >> 20) > 16; ++r) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            used = gpu_backend_read_vram_bytes();
        }
    };
    sh.query_vram_used_bytes = []() { return gpu_backend_read_vram_bytes(); };
    sh.query_vram_baseline_bytes = []() { return gpu_backend_vram_base_bytes(); };
    sh.query_pf_count = []() { return gpu_backend_read_pf_count(); };
    impl_->stage_manager.set_policy(sp);
    impl_->stage_manager.set_hooks(std::move(sh));
}

ParityWarmContext::~ParityWarmContext() {
    release_gpu_residency();
}

bool ParityWarmContext::prewarm_tokenizer(std::string* err) {
    if (!impl_) return false;
    ParityCliRequest dummy_req{};
    dummy_req.models_dir = impl_->opts.models_dir;
    dummy_req.tokenizer_dir = impl_->opts.tokenizer_dir;
    const std::string tdir = resolve_tokenizer_dir(dummy_req, impl_->opts.models_dir);
    if (impl_->tokenizer.is_loaded() && impl_->resolved_tokenizer_dir == tdir) return true;
    if (!impl_->tokenizer.load(tdir, true, err)) return false;
    impl_->resolved_tokenizer_dir = tdir;
    return true;
}

void ParityWarmContext::release_gpu_residency() noexcept {
    if (!impl_) return;
    if (impl_->stage_manager.current_stage() != ActiveStage::IDLE) {
        (void)impl_->stage_manager.release_to_idle(nullptr, nullptr);
    } else {
        VmmPool& pool = gpu_backend_vmm_pool();
        impl_->release_image_vae(&pool);
        impl_->release_dit();
        pool.release_to_idle();
    }
}

bool ParityWarmContext::resident_dit_enabled() const noexcept {
    return impl_ && impl_->opts.resident_dit;
}

bool ParityWarmContext::dit_currently_resident() const noexcept {
    return impl_ && impl_->resident_dit && impl_->resident_dit->weights_loaded();
}

uint64_t ParityWarmContext::resident_dit_vram_bytes() const noexcept {
    return impl_ ? impl_->resident_dit_bytes : 0ULL;
}

bool ParityWarmContext::prompt_cache_enabled() const noexcept {
    return impl_ && !impl_->opts.no_prompt_cache;
}

const std::string& ParityWarmContext::prompt_cache_dir() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->resolved_cache_dir : kEmpty;
}

std::string ParityWarmContext::stage_status_json() const {
    if (!impl_) return "{}";
    return impl_->stage_manager.status_json();
}

std::string ParityWarmContext::active_dit_model_path() const {
    if (!impl_ || !impl_->resident_dit || !impl_->resident_dit->weights_loaded()) return {};
    return impl_->resident_dit->loaded_model_path();
}

namespace {

struct SharedDitResidency {
    std::unique_ptr<H3Model> local_model;
    ParityWarmContext* warm_ctx = nullptr;
    uint64_t retained_bytes = 0;

    bool persist_across_jobs() const noexcept {
        return warm_ctx != nullptr && warm_ctx->resident_dit_enabled();
    }

    H3Model& ensure_model() {
        if (persist_across_jobs()) {
            if (!warm_ctx->impl()->resident_dit) {
                warm_ctx->impl()->resident_dit = std::make_unique<H3Model>();
            }
            return *warm_ctx->impl()->resident_dit;
        }
        if (!local_model) local_model = std::make_unique<H3Model>();
        return *local_model;
    }

    H3Model* model_ptr() noexcept {
        if (persist_across_jobs()) return warm_ctx->impl()->resident_dit.get();
        return local_model.get();
    }

    void sync_retained_to_backend(uint64_t bytes) noexcept {
        retained_bytes = bytes;
        if (persist_across_jobs()) warm_ctx->impl()->resident_dit_bytes = bytes;
        gpu_backend_set_retained_vram_bytes(bytes);
    }

    void release_all() noexcept {
        if (persist_across_jobs()) {
            warm_ctx->release_gpu_residency();
            retained_bytes = 0;
        } else {
            if (local_model) { local_model->release(); local_model.reset(); }
            retained_bytes = 0;
            gpu_backend_set_retained_vram_bytes(0);
        }
    }
};

bool encode_qwen_prompts_gpu(
    const ParityCliRequest& req,
    const std::string& qwen_path,
    const codecs::qwen3vl::H3EncodedPrompt& pos_ep,
    const codecs::qwen3vl::H3EncodedPrompt* neg_ep,
    StageACondArtifacts& io_cond,
    LiveParityTelemetry* telem,
    ParityWarmContext* warm_ctx,
    std::string* err) {
    if (!gpu_backend_ensure_baseline(err)) return false;

    const bool cache_enabled = !req.no_prompt_cache && (!warm_ctx || warm_ctx->prompt_cache_enabled());
    std::unique_ptr<codecs::qwen3vl::Qwen3VLPromptCache> local_cache;
    codecs::qwen3vl::Qwen3VLPromptCache* cache = nullptr;
    if (cache_enabled) {
        const std::string cdir = resolve_prompt_cache_dir_path(req, warm_ctx);
        if (warm_ctx && warm_ctx->prompt_cache_enabled() && warm_ctx->prompt_cache_dir() == cdir) {
            cache = warm_ctx->impl()->ensure_prompt_cache(cdir);
        } else if (!cdir.empty()) {
            local_cache = std::make_unique<codecs::qwen3vl::Qwen3VLPromptCache>(cdir);
            cache = local_cache.get();
        }
    }

    std::string pos_key, neg_key;
    codecs::qwen3vl::CachedPromptEmbedding pos_cached{}, neg_cached{};
    bool pos_hit = false, neg_hit = false;
    {
        codecs::qwen3vl::PromptCacheKeyInput kin{};
        kin.model_path = qwen_path;
        kin.prompt = req.prompt;
        for (const auto& p : req.ref_images) { kin.ref_paths.push_back(p); kin.ref_kinds.push_back(0); }
        for (const auto& rv : req.ref_videos) { kin.ref_paths.push_back(rv.path); kin.ref_kinds.push_back(2); }
        for (const auto& ra : req.ref_audios) { kin.ref_paths.push_back(ra.path); kin.ref_kinds.push_back(1); }
        kin.extra_tag = build_encoded_prompt_extra_tag(pos_ep, "pos");
        if (codecs::qwen3vl::Qwen3VLPromptCache::compute_cache_key(kin, pos_key, nullptr)) {
            io_cond.prompt_cache_key = pos_key;
            if (cache) {
                pos_hit = cache->get(pos_key, pos_cached, nullptr) &&
                          pos_cached.seq_len == static_cast<int32_t>(pos_ep.expanded_token_ids.size()) &&
                          !pos_cached.text_embeds_bf16.empty();
            }
        }
        if (neg_ep) {
            codecs::qwen3vl::PromptCacheKeyInput nkin{};
            nkin.model_path = qwen_path;
            nkin.prompt = req.negative_prompt;
            nkin.extra_tag = build_encoded_prompt_extra_tag(*neg_ep, "neg");
            if (codecs::qwen3vl::Qwen3VLPromptCache::compute_cache_key(nkin, neg_key, nullptr)) {
                io_cond.neg_prompt_cache_key = neg_key;
                if (cache) {
                    neg_hit = cache->get(neg_key, neg_cached, nullptr) &&
                              neg_cached.seq_len == static_cast<int32_t>(neg_ep->expanded_token_ids.size()) &&
                              !neg_cached.text_embeds_bf16.empty();
                }
            }
        }
    }

    if (pos_hit && (!neg_ep || neg_hit)) {
        std::fprintf(stderr, "[STAGE-A-CACHE] Qwen3-VL prompt cache HIT (pos=%d neg=%d, 0 B Qwen VRAM)\n",
                     pos_cached.seq_len, neg_ep ? neg_cached.seq_len : 0);
        io_cond.text_tokens = pos_cached.seq_len;
        io_cond.text_dim = pos_cached.hidden_size;
        io_cond.text_token_tags = pos_ep.token_tags;
        io_cond.text_embed_bf16 = std::move(pos_cached.text_embeds_bf16);
        if (neg_ep) {
            io_cond.neg_text_tokens = neg_cached.seq_len;
            io_cond.neg_text_dim = neg_cached.hidden_size;
            io_cond.neg_text_token_tags = neg_ep->token_tags;
            io_cond.neg_text_embed_bf16 = std::move(neg_cached.text_embeds_bf16);
        }
        if (warm_ctx && !pos_key.empty()) {
            warm_ctx->impl()->stage_manager.record_cond_cache_access(pos_key);
        }
        if (telem) telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
        return true;
    }

    // On cache miss, evict any warm resident DiT / staged H3ImageVAE weights so Qwen3-VL 32B has full 32 GiB VRAM.
    if (warm_ctx && (warm_ctx->dit_currently_resident() ||
                     (warm_ctx->impl() && warm_ctx->impl()->resident_image_vae != nullptr &&
                      warm_ctx->impl()->resident_image_vae->is_gpu_staged()))) {
        std::fprintf(stderr, "[STAGE-A-CACHE] Prompt cache MISS with resident DiT/ImageVAE; evicting before Qwen3-VL\n");
        warm_ctx->release_gpu_residency();
    }

    codecs::qwen3vl::Qwen3VLEncoder qwen;
    qwen.set_drop_pagecache_on_release(!req.keep_qwen_pagecache);
    qwen.set_asset_vision_cache_enabled(cache_enabled);
    qwen.set_prefix_kv_cache_enabled(neg_ep != nullptr && !neg_hit);
    codecs::qwen3vl::Qwen3VLEncoderLimits lim{};
    int32_t max_s = 0;
    int32_t tp = 0;
    if (!pos_hit) {
        max_s = std::max<int32_t>(max_s, static_cast<int32_t>(pos_ep.expanded_token_ids.size()));
        for (const auto& sp : pos_ep.vision_spans) tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
    }
    if (neg_ep && !neg_hit) {
        max_s = std::max<int32_t>(max_s, static_cast<int32_t>(neg_ep->expanded_token_ids.size()));
        for (const auto& sp : neg_ep->vision_spans) tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
    }
    lim.max_seq_len = std::max<int32_t>(128, ((max_s + 127) / 128) * 128);
    lim.max_vision_patches = (tp > 0) ? (((tp + 3) / 4) * 4) : 0;

    hipStream_t s = gpu_backend_compute_stream();
    if (s == nullptr) {
        if (err) *err = "Persistent compute stream is null in encode_qwen_prompts_gpu";
        return false;
    }
    if (!qwen.open_and_probe(qwen_path, lim, err)) return false;
    VmmPool& pool = gpu_backend_vmm_pool();
    codecs::qwen3vl::Qwen3VLEncoderOutput qo_pos{}, qo_neg{};
    bool ok = qwen.load_stage_a(pool, s, err);
    if (ok && !pos_hit) ok = qwen.encode(pos_ep, qo_pos, s, err, /*populate_hidden_f32=*/false);
    if (ok && neg_ep && !neg_hit) ok = qwen.encode(*neg_ep, qo_neg, s, err, /*populate_hidden_f32=*/false);
    ok = ok && sync_persistent_streams();
    if (ok) {
        const auto avs = qwen.asset_vision_cache_stats();
        const auto pks = qwen.prefix_kv_cache_stats();
        if (avs.mem_hits + avs.disk_hits + avs.misses > 0 || pks.hits > 0) {
            std::fprintf(stderr,
                         "[STAGE-A-QWEN] AssetVisionCache mem_hits=%llu disk_hits=%llu misses=%llu | PrefixKvCache hits=%llu saved_tokens=%llu\n",
                         static_cast<unsigned long long>(avs.mem_hits),
                         static_cast<unsigned long long>(avs.disk_hits),
                         static_cast<unsigned long long>(avs.misses),
                         static_cast<unsigned long long>(pks.hits),
                         static_cast<unsigned long long>(pks.cached_tokens_reused));
        }
    }
    if (telem) telem->record_peak(0, false);
    qwen.release_stage_a(pool);
    if (!ok) return false;

    if (pos_hit) {
        io_cond.text_tokens = pos_cached.seq_len;
        io_cond.text_dim = pos_cached.hidden_size;
        io_cond.text_token_tags = pos_ep.token_tags;
        io_cond.text_embed_bf16 = std::move(pos_cached.text_embeds_bf16);
    } else {
        io_cond.text_tokens = qo_pos.seq_len;
        io_cond.text_dim = qo_pos.hidden_size;
        io_cond.text_token_tags = pos_ep.token_tags;
        io_cond.text_embed_bf16.resize(qo_pos.hidden_bf16.size());
        std::memcpy(io_cond.text_embed_bf16.data(), qo_pos.hidden_bf16.data(), qo_pos.hidden_bf16.size() * 2);
        if (cache && !pos_key.empty()) {
            codecs::qwen3vl::CachedPromptEmbedding ent{};
            ent.cache_key_hex = pos_key;
            ent.seq_len = io_cond.text_tokens;
            ent.hidden_size = io_cond.text_dim;
            ent.text_embeds_bf16 = io_cond.text_embed_bf16;
            ent.token_tags = io_cond.text_token_tags;
            (void)cache->put(ent, nullptr);
        }
    }
    if (neg_ep) {
        if (neg_hit) {
            io_cond.neg_text_tokens = neg_cached.seq_len;
            io_cond.neg_text_dim = neg_cached.hidden_size;
            io_cond.neg_text_token_tags = neg_ep->token_tags;
            io_cond.neg_text_embed_bf16 = std::move(neg_cached.text_embeds_bf16);
        } else {
            io_cond.neg_text_tokens = qo_neg.seq_len;
            io_cond.neg_text_dim = qo_neg.hidden_size;
            io_cond.neg_text_token_tags = neg_ep->token_tags;
            io_cond.neg_text_embed_bf16.resize(qo_neg.hidden_bf16.size());
            std::memcpy(io_cond.neg_text_embed_bf16.data(), qo_neg.hidden_bf16.data(), qo_neg.hidden_bf16.size() * 2);
            if (cache && !neg_key.empty()) {
                codecs::qwen3vl::CachedPromptEmbedding ent{};
                ent.cache_key_hex = neg_key;
                ent.seq_len = io_cond.neg_text_tokens;
                ent.hidden_size = io_cond.neg_text_dim;
                ent.text_embeds_bf16 = io_cond.neg_text_embed_bf16;
                ent.token_tags = io_cond.neg_text_token_tags;
                (void)cache->put(ent, nullptr);
            }
        }
    }
    return true;
}

bool should_extract_ref_video_audio(const ParityCliRequest& req) {
    if (req.ref_video_audio == 1) return true;
    if (req.ref_video_audio == 0) return false;
    // Auto mode (default): align with ComfyUI MiniMaxH3ReferenceToVideo, where video-only
    // ref_video_1 does not inject ref_video_audio_1 unless explicitly requested or cited in prompt.
    return req.prompt.find("<Audio") != std::string::npos ||
           req.prompt.find("<audio") != std::string::npos ||
           req.prompt.find("@audio_") != std::string::npos;
}

void pack_stage_a_cond_bundle(
    const FullModeExecutionPlan& plan,
    const StageACondArtifacts& cond,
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
    // Explicitly exclude 1088p stage2_control_latent and b1 latents from Stage A .cond artifacts
    out_bundle.has_stage2_control_latent = false;
    out_bundle.stage2_control_latent_shape = {1, 0, 0, 0, 0};
    out_bundle.stage2_control_latent.clear();
}

void unpack_stage_a_cond_bundle(
    const H3TwoPassLatentBundle& bundle,
    StageACondArtifacts& out_cond) {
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

    out_cond.mm_bundle = MultimodalPackedCondBundle{};
    out_cond.mm_bundle.canonical_tag_prefix = m.mm_canonical_tag_prefix;
    out_cond.mm_bundle.cond_videos_flat = bundle.mm_cond_videos_flat;
    out_cond.mm_bundle.cond_audios_flat = bundle.mm_cond_audios_flat;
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
}

void build_in_memory_cond_package(
    int32_t text_len,
    int32_t text_dim,
    const uint16_t* text_bf16,
    const int32_t* text_tags,
    const std::array<int64_t, 5>& v_shape,
    size_t v_numel,
    const std::array<int64_t, 4>& a_shape,
    size_t a_numel,
    const MultimodalPackedCondBundle* mm,
    std::span<const H3ResolvedKeyframe> kfs,
    const H3MultimodalPackedLayout& layout,
    float spark_topk,
    int64_t seed,
    H3CondPackage& pkg) {
    pkg.reset();
    pkg.meta.seed = seed;
    pkg.meta.spark_topk = spark_topk;
    pkg.text_embeds = reinterpret_cast<const __hip_bfloat16*>(text_bf16);
    pkg.text_len = text_len;
    pkg.text_dim = text_dim;
    pkg.text_token_tags = text_tags;
    pkg.video_shape = v_shape;
    pkg.video_numel = v_numel;
    pkg.audio_shape = a_shape;
    pkg.audio_numel = a_numel;
    if (mm) {
        pkg.cond_videos = mm->make_video_views();
        for (const auto& am : mm->audio_metas) {
            pkg.cond_audios.push_back({am.key, am.shape, mm->cond_audios_flat.data() + am.offset, am.numel});
        }
    }
    for (size_t i = 0; i < kfs.size(); ++i) {
        const auto& kf = kfs[i];
        if (kf.has_video && kf.video_latent_t > 0 && !kf.video_latent.empty()) {
            pkg.cond_videos.push_back({"kf_v_" + std::to_string(i),
                {1, 24, kf.video_latent_t, kf.video_latent_h, kf.video_latent_w},
                kf.video_latent.data(), kf.video_latent.size()});
        }
        if (kf.has_audio && kf.cropped_audio_latent_t > 0 && !kf.audio_latent.empty()) {
            pkg.cond_audios.push_back({"kf_a_" + std::to_string(i),
                {1, 32, 2, kf.cropped_audio_latent_t},
                kf.audio_latent.data(), kf.audio_latent.size()});
        }
    }
    pkg.meta.num_cond_videos = static_cast<int32_t>(pkg.cond_videos.size());
    pkg.meta.num_cond_audios = static_cast<int32_t>(pkg.cond_audios.size());
    pkg.position_ids = layout.packed.position_ids.data();
    pkg.seq_len = layout.packed.seq_len;
    pkg.segments = layout.packed.segments;
}

bool encode_controlnet_latent_for_canvas(
    const ParityCliRequest& req,
    const std::string& video_vae_enc_path,
    int32_t dst_w,
    int32_t dst_h,
    int32_t t_lat,
    const std::string& ctrl_media,
    bool is_inpaint,
    const VideoEncodeFn& video_encode_fn,
    std::array<int64_t, 5>& out_shape,
    std::vector<float>& out_latent,
    std::string* err,
    int32_t crop_ref_w = 0,
    int32_t crop_ref_h = 0,
    const VideoControlEncodeU8Fn& video_encode_u8_fn = nullptr) {
    if (ctrl_media.empty() || !fs::exists(ctrl_media)) {
        if (err) {
            *err = "ControlNet Stage-A prep requires existing control media: " + ctrl_media;
        }
        return false;
    }
    const int32_t target_frames = compute_controlnet_frame_count(std::max<int32_t>(1, t_lat));
    std::vector<float> hint_lat;
    int32_t oc = 0, ot = 0, oh = 0, ow = 0;
    LatentMediaCache ctrl_cache({}, r9700::kDefaultCacheMaxBytes, !req.no_prompt_cache);
    LatentMediaCacheKeyInput ckin{};
    ckin.media_kind = "control_video";
    ckin.media_path = ctrl_media;
    ckin.vae_path = video_vae_enc_path;
    ckin.target_width = dst_w;
    ckin.target_height = dst_h;
    ckin.target_frames = target_frames;
    ckin.extra_tag = is_inpaint ? "inpaint_hint" : "hint_24ch";
    if (crop_ref_w > 0 && crop_ref_h > 0 && (crop_ref_w != dst_w || crop_ref_h != dst_h)) {
        ckin.extra_tag += ";cref=" + std::to_string(crop_ref_w) + "x" + std::to_string(crop_ref_h);
    }
    std::string ctrl_key;
    EncodedRefVideoPayload cached_hint{};
    const bool ctrl_hit = ctrl_cache.enabled() &&
                          LatentMediaCache::compute_key(ckin, ctrl_key, nullptr) &&
                          ctrl_cache.get_video(ctrl_key, cached_hint, nullptr);
    if (ctrl_hit) {
        oc = static_cast<int32_t>(cached_hint.video_shape[1]);
        ot = static_cast<int32_t>(cached_hint.video_shape[2]);
        oh = static_cast<int32_t>(cached_hint.video_shape[3]);
        ow = static_cast<int32_t>(cached_hint.video_shape[4]);
        hint_lat = std::move(cached_hint.video_latent);
        std::fprintf(stderr, "[STAGE-A-CACHE] LatentMediaCache HIT control_video [1,%d,%d,%d,%d]\n", oc, ot, oh, ow);
    } else {
        if (video_encode_u8_fn) {
            std::vector<uint8_t> raw_u8;
            int32_t ft = 0, fh = 0, fw = 0;
            if (!load_control_media_frames_rgb_u8(ctrl_media, target_frames, raw_u8, ft, fh, fw, err) ||
                !video_encode_u8_fn(raw_u8.data(), ft, fh, fw, target_frames, dst_h, dst_w,
                                    crop_ref_w, crop_ref_h, hint_lat, oc, ot, oh, ow, err)) {
                return false;
            }
        } else {
            if (!video_encode_fn) {
                if (err) {
                    *err = "ControlNet Stage-A prep requires VideoVAE encoder for control media: " + ctrl_media;
                }
                return false;
            }
            std::vector<float> raw_thwc, fitted_thwc, vae_in;
            int32_t ft = 0, fh = 0, fw = 0;
            if (!load_control_media_frames_rgb_f32(ctrl_media, target_frames, raw_thwc, ft, fh, fw, err) ||
                !fit_and_upscale_control_frames(
                    raw_thwc.data(), ft, fh, fw, 3, target_frames, dst_w, dst_h, fitted_thwc, err,
                    crop_ref_w, crop_ref_h)) {
                return false;
            }
            pack_control_thwc01_to_vae_ncthw_neg1_1(fitted_thwc.data(), target_frames, dst_h, dst_w, vae_in);
            if (!video_encode_fn(vae_in.data(), target_frames, dst_h, dst_w, hint_lat, oc, ot, oh, ow, err)) {
                return false;
            }
        }
        if (ctrl_cache.enabled() && !ctrl_key.empty()) {
            EncodedRefVideoPayload to_put{};
            to_put.video_shape = {1, oc, ot, oh, ow};
            to_put.video_latent = hint_lat;
            (void)ctrl_cache.put_video(ctrl_key, to_put, nullptr);
        }
    }
    if (!is_inpaint) {
        out_shape = {1, oc, ot, oh, ow};
        out_latent = std::move(hint_lat);
    } else {
        if (!video_encode_fn) {
            if (err) {
                *err = "ControlNet inpaint Stage-A prep requires VideoVAE encoder";
            }
            return false;
        }
        std::vector<float> mask_thwc, src_thwc, masked_vae_in, vis_1thw, masked_lat, vis_lat;
        int32_t mt = 0, mh = 0, mw = 0, st = 0, sh = 0, sw = 0;
        if (!load_control_media_frames_rgb_f32(
                req.control_inpaint_mask_path, target_frames, mask_thwc, mt, mh, mw, err)) {
            return false;
        }
        const float* src_ptr = nullptr;
        if (!req.control_source_video_path.empty()) {
            if (!load_control_media_frames_rgb_f32(
                    req.control_source_video_path, target_frames, src_thwc, st, sh, sw, err)) {
                return false;
            }
            src_ptr = src_thwc.data();
        }
        int32_t mc = 0, mot = 0, moh = 0, mow = 0;
        if (!prepare_inpaint_masked_rgb_and_visibility(
                src_ptr, mask_thwc.data(), st, sh, sw, mt, mh, mw, 3,
                target_frames, dst_w, dst_h, masked_vae_in, vis_1thw, err) ||
            !video_encode_fn(
                masked_vae_in.data(), target_frames, dst_h, dst_w, masked_lat, mc, mot, moh, mow, err) ||
            !interpolate_visibility_trilinear_f32(
                vis_1thw.data(), target_frames, dst_h, dst_w, ot, oh, ow, vis_lat, err) ||
            !concat_inpaint_control_latent_49ch(
                hint_lat.data(), vis_lat.data(), masked_lat.data(), ot, oh, ow, out_latent, err)) {
            return false;
        }
        out_shape = {1, 49, ot, oh, ow};
    }
    return true;
}

struct RouteBExtendPrefix {
    bool active = false;
    ExtendSliceSpec spec{};
    H3LatentSegmentInfo info{};
    std::vector<float> vid_prefix;
    std::array<int32_t, 4> vid_shape{0, 0, 0, 0}; // [C, K_lat, H_lat, W_lat]
    std::vector<float> aud_prefix;
    std::array<int32_t, 3> aud_shape{0, 0, 0};    // [C_a, stereo, K_aud]
    AntiBurnConfig anti_burn{};
};

std::vector<float> downsample_video_prefix_2x_f32(
    const float* src,
    int32_t c,
    int32_t t,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w)
{
    std::vector<float> dst(static_cast<size_t>(c) * t * dst_h * dst_w, 0.0f);
    for (int32_t ch = 0; ch < c; ++ch) {
        for (int32_t ti = 0; ti < t; ++ti) {
            const float* s_plane = src + (static_cast<size_t>(ch) * t + ti) * static_cast<size_t>(src_h) * src_w;
            float* d_plane = dst.data() + (static_cast<size_t>(ch) * t + ti) * static_cast<size_t>(dst_h) * dst_w;
            for (int32_t y = 0; y < dst_h; ++y) {
                const int32_t y0 = std::min(src_h - 1, (y * src_h) / dst_h);
                const int32_t y1 = std::min(src_h, std::max(y0 + 1, ((y + 1) * src_h) / dst_h));
                for (int32_t x = 0; x < dst_w; ++x) {
                    const int32_t x0 = std::min(src_w - 1, (x * src_w) / dst_w);
                    const int32_t x1 = std::min(src_w, std::max(x0 + 1, ((x + 1) * src_w) / dst_w));
                    double sum = 0.0;
                    int cnt = 0;
                    for (int32_t sy = y0; sy < y1; ++sy) {
                        for (int32_t sx = x0; sx < x1; ++sx) {
                            sum += static_cast<double>(s_plane[static_cast<size_t>(sy) * src_w + sx]);
                            ++cnt;
                        }
                    }
                    d_plane[static_cast<size_t>(y) * dst_w + x] = cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
                }
            }
        }
    }
    return dst;
}

TwoPassBackendHooks make_gpu_parity_backend_hooks_impl(
    Tier1BridgeResult* trace_sink,
    std::shared_ptr<LiveParityTelemetry> telem,
    std::shared_ptr<SharedDitResidency> dit_residency = nullptr,
    ParityWarmContext* warm_ctx = nullptr,
    VideoEncodeFn control_video_encode_fn = nullptr,
    VideoControlEncodeU8Fn control_video_encode_u8_fn = nullptr,
    std::shared_ptr<RouteBExtendPrefix> extend_ctx = nullptr) {
    TwoPassBackendHooks hooks{};
    hooks.max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
    if (!dit_residency) {
        dit_residency = std::make_shared<SharedDitResidency>();
        dit_residency->warm_ctx = warm_ctx;
    }
    auto relay_slots = std::make_shared<HandoffRelaySlots>();
    auto release_intermediate_keep_warm = [dit_residency](const std::string& stage_code) -> uint64_t {
        VmmPool& pool = gpu_backend_vmm_pool();
        (void)hipDeviceSynchronize();
        // Release VMM stage + warm slabs back to OS before Stage B1/B2 DiT StaticArena allocations,
        // while keeping Handoff relay slots and co-resident Transient apertures intact.
        const bool release_to_os = (stage_code == "A" || stage_code == "C");
        pool.release_stage(release_to_os ? VmmReleasePolicy::ReleaseToOs : VmmReleasePolicy::KeepSlabsWarm);
        if (release_to_os) {
            pool.release_warm_slabs();
        }
        hipMemPool_t dp = nullptr;
        if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp != nullptr) {
            (void)hipMemPoolTrimTo(dp, 0);
        }
        (void)hipDeviceSynchronize();
        const uint64_t expected_base =
            gpu_backend_vram_base_bytes() +
            gpu_backend_retained_vram_bytes() +
            pool.mapped_total_bytes() +
            pool.warm_slab_bytes();
        uint64_t used = gpu_backend_read_vram_bytes();
        for (int r = 0; r < 25 && used > expected_base && ((used - expected_base) >> 20) > 16; ++r) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            used = gpu_backend_read_vram_bytes();
        }
        const uint64_t delta_mib = (used > expected_base) ? ((used - expected_base) >> 20) : 0ULL;
        std::fprintf(stderr,
                     "[VRAM-GATE-WARM] stage=%s retained=%llu MiB handoff_transient=%llu MiB warm_slabs=%llu MiB post_used=%llu MiB delta=%llu MiB\n",
                     stage_code.c_str(),
                     static_cast<unsigned long long>(gpu_backend_retained_vram_bytes() >> 20),
                     static_cast<unsigned long long>(pool.mapped_total_bytes() >> 20),
                     static_cast<unsigned long long>(pool.warm_slab_bytes() >> 20),
                     static_cast<unsigned long long>(used >> 20),
                     static_cast<unsigned long long>(delta_mib));
        return delta_mib;
    };

    hooks.run_stage_a = [trace_sink, telem, warm_ctx, control_video_encode_fn, control_video_encode_u8_fn](
        const FullModeExecutionPlan& plan, StageACondArtifacts& io_cond, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        const auto& req = plan.request;
        const auto& val = plan.validated;

        const bool cn_is_inpaint = (req.control_mode == H3ControlNetMode::Inpaint) ||
                                   !req.control_inpaint_mask_path.empty();
        const std::string pass1_ctrl_media = !req.control_video_path.empty()
            ? req.control_video_path
            : req.control_image_path;

        if (!req.from_cond_path.empty()) {
            H3TwoPassLatentBundle cond_bundle{};
            if (!H3CondIO::load_cond_artifact(req.from_cond_path, cond_bundle, err)) {
                return false;
            }
            // P1-5: Verify .cond metadata compatibility against current execution plan.
            const auto& cm = cond_bundle.meta;
            const std::string plan_mode_str = to_string(val.mode);
            if (!cm.mode.empty() && cm.mode != plan_mode_str) {
                if (err) {
                    *err = "--from-cond mode mismatch: artifact has '" + cm.mode +
                           "', plan expects '" + plan_mode_str + "'";
                }
                return false;
            }
            if (cm.text_tokens <= 0 || cm.text_dim <= 0) {
                if (err) {
                    *err = "--from-cond invalid text embedding metadata (text_tokens=" +
                           std::to_string(cm.text_tokens) + ", text_dim=" + std::to_string(cm.text_dim) + ")";
                }
                return false;
            }
            const size_t exp_pos_elems =
                static_cast<size_t>(cm.text_tokens) * static_cast<size_t>(cm.text_dim);
            const bool has_pos_bf16 = !cond_bundle.text_embed_bf16.empty();
            const bool has_pos_f32 = !cond_bundle.text_embed.empty();
            if ((!has_pos_bf16 && !has_pos_f32) ||
                (has_pos_bf16 && cond_bundle.text_embed_bf16.size() != exp_pos_elems) ||
                (has_pos_f32 && cond_bundle.text_embed.size() != exp_pos_elems)) {
                if (err) {
                    *err = "--from-cond text embedding tensor size mismatch with metadata (" +
                           std::to_string(cm.text_tokens) + "x" + std::to_string(cm.text_dim) + ")";
                }
                return false;
            }
            if (val.cfg_plan.cfg_scale > 1.0f) {
                if (cm.neg_text_tokens <= 0 || cm.neg_text_dim <= 0 ||
                    (cond_bundle.neg_text_embed_bf16.empty() && cond_bundle.neg_text_embed.empty())) {
                    if (err) {
                        *err = "--from-cond missing negative text embeddings required for cfg=" +
                               std::to_string(val.cfg_plan.cfg_scale);
                    }
                    return false;
                }
                if (cm.neg_text_dim != cm.text_dim) {
                    if (err) {
                        *err = "--from-cond neg_text_dim (" + std::to_string(cm.neg_text_dim) +
                               ") != text_dim (" + std::to_string(cm.text_dim) + ")";
                    }
                    return false;
                }
            }
            if (cm.frames > 0 && cm.frames != val.temporal.frame_count) {
                if (err) {
                    *err = "--from-cond frames mismatch: artifact has " + std::to_string(cm.frames) +
                           ", plan expects " + std::to_string(val.temporal.frame_count);
                }
                return false;
            }
            if ((cm.width > 0 && cm.width != val.aligned_width) ||
                (cm.height > 0 && cm.height != val.aligned_height)) {
                if (err) {
                    *err = "--from-cond canvas mismatch: artifact has " +
                           std::to_string(cm.width) + "x" + std::to_string(cm.height) +
                           ", plan expects " + std::to_string(val.aligned_width) + "x" +
                           std::to_string(val.aligned_height);
                }
                return false;
            }
            if (cm.b1_video_shape[2] > 0 && cm.b1_video_shape != val.video_latent_shape) {
                if (err) {
                    *err = "--from-cond b1_video_shape mismatch against execution plan";
                }
                return false;
            }
            if (cm.b1_audio_shape[3] > 0 && cm.b1_audio_shape != val.audio_latent_shape) {
                if (err) {
                    *err = "--from-cond b1_audio_shape mismatch against execution plan";
                }
                return false;
            }
            if (cond_bundle.has_control_latent) {
                if (cond_bundle.control_latent_shape[2] != val.video_latent_shape[2] ||
                    cond_bundle.control_latent_shape[3] != val.video_latent_shape[3] ||
                    cond_bundle.control_latent_shape[4] != val.video_latent_shape[4]) {
                    if (err) {
                        *err = "--from-cond control_latent_shape mismatch against plan video latent grid";
                    }
                    return false;
                }
            }
            unpack_stage_a_cond_bundle(cond_bundle, io_cond);
            if (trace_sink && io_cond.has_control_latent) trace_sink->controlnet_prepared = true;
            std::fprintf(stderr,
                         "[STAGE-A-COND] Loaded Stage A condition artifact %s (text=%d neg=%d mm_vid=%zu mm_aud=%zu ctrl=%d)\n",
                         req.from_cond_path.c_str(),
                         io_cond.text_tokens,
                         io_cond.neg_text_tokens,
                         io_cond.mm_bundle.video_metas.size(),
                         io_cond.mm_bundle.audio_metas.size(),
                         io_cond.has_control_latent ? 1 : 0);
        } else {
            codecs::qwen3vl::QwenBPETokenizer local_tok;
            const codecs::qwen3vl::QwenBPETokenizer* tok_ptr = nullptr;
            if (warm_ctx && warm_ctx->impl()) {
                auto* wimpl = warm_ctx->impl();
                if (!wimpl->tokenizer.is_loaded() || wimpl->resolved_tokenizer_dir != paths.tokenizer_dir) {
                    if (!wimpl->tokenizer.load(paths.tokenizer_dir, true, err)) return false;
                    wimpl->resolved_tokenizer_dir = paths.tokenizer_dir;
                }
                tok_ptr = &wimpl->tokenizer;
            } else {
                if (!local_tok.load(paths.tokenizer_dir, true, err)) return false;
                tok_ptr = &local_tok;
            }
            const auto& tok = *tok_ptr;

            // Determine which reference videos actually carry an audio track so silent
            // reference videos do not inject fake <Audio k> tags into Qwen3-VL.
        std::vector<bool> ref_vid_has_audio;
        ref_vid_has_audio.reserve(req.ref_videos.size());
        for (size_t idx = 0; idx < io_cond.mm_bundle.ordered_items.size(); ++idx) {
            if (io_cond.mm_bundle.ordered_items[idx].comfy_kind == H3ComfySegmentKind::Cond) {
                const bool preceded_by_cond_audio =
                    (idx > 0 && io_cond.mm_bundle.ordered_items[idx - 1].comfy_kind == H3ComfySegmentKind::CondAudio);
                ref_vid_has_audio.push_back(preceded_by_cond_audio);
            }
        }
        if (ref_vid_has_audio.size() != req.ref_videos.size()) {
            const bool extract_rv_audio = should_extract_ref_video_audio(req);
            ref_vid_has_audio.assign(req.ref_videos.size(), false);
            if (extract_rv_audio) {
                for (size_t i = 0; i < req.ref_videos.size(); ++i) {
                    std::vector<float> probe_pcm;
                    int32_t probe_ns = 0;
                    ref_vid_has_audio[i] =
                        audio_vae::load_audio_stereo_f32_ffmpeg(req.ref_videos[i].path, 32000, probe_pcm, probe_ns, nullptr) &&
                        probe_ns > 0;
                }
            }
        }

        std::vector<video_vae::LoadedRgbImage> loaded_pics(req.ref_images.size());
        std::vector<std::vector<float>> loaded_vids(req.ref_videos.size());
        std::vector<std::vector<double>> loaded_vid_ts(req.ref_videos.size());
        std::vector<codecs::qwen3vl::H3RefConditionInput> ref_items;
        for (size_t i = 0; i < req.ref_images.size(); ++i) {
            video_vae::LoadedRgbImage raw_pic{};
            if (!video_vae::load_image_rgb_f32_ffmpeg(req.ref_images[i], raw_pic, err)) return false;
            int32_t src_w = raw_pic.width;
            int32_t src_h = raw_pic.height;
            if (req.ref_image_size_px > 0) {
                const double scale = static_cast<double>(req.ref_image_size_px) /
                                     static_cast<double>(std::max<int32_t>(1, std::max(raw_pic.width, raw_pic.height)));
                src_w = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.width * scale)));
                src_h = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.height * scale)));
            }
            const auto [rw, rh] = compute_h3_ref_image_size(
                src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);
            if (!video_vae::resize_rgb_hwc_lanczos_f32(raw_pic, rw, rh, loaded_pics[i], err)) return false;
            codecs::qwen3vl::H3RefConditionInput ci{};
            ci.kind = codecs::qwen3vl::H3RefKind::Image;
            ci.rgb_hwc = loaded_pics[i].rgb_hwc.data();
            ci.num_frames = 1; ci.height = loaded_pics[i].height; ci.width = loaded_pics[i].width; ci.channels = 3;
            ref_items.push_back(std::move(ci));
        }
        for (size_t i = 0; i < req.ref_videos.size(); ++i) {
            std::vector<float> raw_24fps;
            int32_t ft = 0, fh = 0, fw = 0;
            const int32_t max_f = std::max<int32_t>(1, val.temporal.frame_count);
            if (!video_vae::load_video_frames_rgb_f32_ffmpeg(req.ref_videos[i].path, 24.0, max_f, raw_24fps, ft, fh, fw, err)) return false;
            const auto [sw, sh] = compute_h3_ref_video_size(fw, fh);
            const int32_t cf = ft < 5 ? 1 : (17 * ((ft - 5) / 17) + 5);
            const size_t src_fstride = static_cast<size_t>(fh) * static_cast<size_t>(fw) * 3ULL;
            const size_t dst_fstride = static_cast<size_t>(sh) * static_cast<size_t>(sw) * 3ULL;
            int32_t n_sampled = 0;
            for (int32_t f = 0; f < cf; f += 12) ++n_sampled;
            loaded_vids[i].resize(static_cast<size_t>(n_sampled) * dst_fstride);
            loaded_vid_ts[i].resize(static_cast<size_t>(n_sampled));
            int32_t s_idx = 0;
            for (int32_t f = 0; f < cf; f += 12, ++s_idx) {
                std::vector<float> f_rsz;
                if (!video_vae::resize_rgb_hwc_bilinear_f32(
                        raw_24fps.data() + static_cast<size_t>(f) * src_fstride, fw, fh, sw, sh, f_rsz, err)) {
                    return false;
                }
                std::memcpy(loaded_vids[i].data() + static_cast<size_t>(s_idx) * dst_fstride,
                            f_rsz.data(), dst_fstride * sizeof(float));
                loaded_vid_ts[i][static_cast<size_t>(s_idx)] = static_cast<double>(s_idx) * 0.5;
            }
            if (ref_vid_has_audio[i]) {
                codecs::qwen3vl::H3RefConditionInput ca{};
                ca.kind = codecs::qwen3vl::H3RefKind::Audio;
                ref_items.push_back(std::move(ca));
            }
            codecs::qwen3vl::H3RefConditionInput cv{};
            cv.kind = codecs::qwen3vl::H3RefKind::Video;
            cv.rgb_hwc = loaded_vids[i].data(); cv.num_frames = n_sampled; cv.height = sh; cv.width = sw; cv.channels = 3;
            cv.timestamps = loaded_vid_ts[i];
            ref_items.push_back(std::move(cv));
        }
        for (size_t i = 0; i < req.ref_audios.size(); ++i) {
            codecs::qwen3vl::H3RefConditionInput ca{}; ca.kind = codecs::qwen3vl::H3RefKind::Audio;
            ref_items.push_back(std::move(ca));
        }

        const auto pos_ep = tok.encode_h3(req.prompt, ref_items);
        const bool need_uncond = val.cfg_plan.enabled || (val.twopass_plan.has_value() && val.twopass_plan->stage2_cfg_plan.enabled);
        codecs::qwen3vl::H3EncodedPrompt neg_ep{};
        if (need_uncond) neg_ep = tok.encode_h3(req.negative_prompt, {});
        if (!encode_qwen_prompts_gpu(req, paths.qwen_path, pos_ep, need_uncond ? &neg_ep : nullptr, io_cond, telem.get(), warm_ctx, err)) return false;

        if (!io_cond.resolved_video_guides.empty()) {
            std::vector<H3GuideSpec> gspecs;
            size_t gi = 0;
            if (!req.first_frame_path.empty() && gi < io_cond.resolved_video_guides.size()) {
                const auto& gv = io_cond.resolved_video_guides[gi++];
                gspecs.push_back(H3GuideSpec::first_frame(gv.clean_latent.data(), gv.clean_latent.size()));
            }
            if (!req.last_frame_path.empty() && gi < io_cond.resolved_video_guides.size()) {
                const auto& gv = io_cond.resolved_video_guides[gi++];
                gspecs.push_back(H3GuideSpec::last_frame(gv.clean_latent.data(), gv.clean_latent.size()));
            }
            for (const auto& g : req.guides) {
                if (gi < io_cond.resolved_video_guides.size()) {
                    const auto& gv = io_cond.resolved_video_guides[gi++];
                    gspecs.push_back(H3GuideSpec::add_guide(
                        g.frame_idx, std::max<int32_t>(1, g.pixel_frames), 0, gv.clean_latent.data(), gv.clean_latent.size()));
                }
            }
            H3LayoutConfig lcfg = plan.full_spec.layout_cfg.value_or(H3LayoutConfig{});
            lcfg.sink_decouple = plan.request.sink_decouple;
            if (!resolve_h3_keyframes_and_guides(
                    val.temporal.video_latent_t, static_cast<int32_t>(val.video_latent_shape[3]),
                    static_cast<int32_t>(val.video_latent_shape[4]), val.temporal.audio_latent_t,
                    gspecs, io_cond.encoded_keyframes, lcfg, err)) return false;
        }

        if (val.controlnet_active && !io_cond.has_control_latent) {
            const bool pass1_has_active_step = std::any_of(
                val.controlnet_active_steps.begin(),
                val.controlnet_active_steps.end(),
                [](uint8_t x) { return x != 0u; });
            const bool only_pass2_media =
                pass1_ctrl_media.empty() && !pass1_has_active_step &&
                req.pass2_controlnet && !req.pass2_control_video_path.empty();
            if (!only_pass2_media) {
                const int32_t t_lat = std::max<int32_t>(1, static_cast<int32_t>(val.video_latent_shape[2]));
                const int32_t crop_ref_w = (plan.is_twopass && val.twopass_plan.has_value())
                    ? val.twopass_plan->stage2_width
                    : val.aligned_width;
                const int32_t crop_ref_h = (plan.is_twopass && val.twopass_plan.has_value())
                    ? val.twopass_plan->stage2_height
                    : val.aligned_height;
                if (!encode_controlnet_latent_for_canvas(
                        req, paths.video_vae_enc_path, val.aligned_width, val.aligned_height, t_lat,
                        pass1_ctrl_media, cn_is_inpaint, control_video_encode_fn,
                        io_cond.control_latent_shape, io_cond.control_latent, err,
                        crop_ref_w, crop_ref_h, control_video_encode_u8_fn)) {
                    return false;
                }
                io_cond.has_control_latent = true;
                if (trace_sink) trace_sink->controlnet_prepared = true;
                std::fprintf(stderr, "[STAGE-A-CTRL] Prepared ControlNet latent [1,%lld,%lld,%lld,%lld] (%s)\n",
                             static_cast<long long>(io_cond.control_latent_shape[1]),
                             static_cast<long long>(io_cond.control_latent_shape[2]),
                             static_cast<long long>(io_cond.control_latent_shape[3]),
                             static_cast<long long>(io_cond.control_latent_shape[4]),
                             cn_is_inpaint ? "inpaint_49ch" : "hint_24ch");
            }
        }
        } // end if (!from_cond)

        if (!req.save_cond_path.empty()) {
            H3TwoPassLatentBundle cond_bundle{};
            pack_stage_a_cond_bundle(plan, io_cond, cond_bundle);
            if (!H3CondIO::save_cond_artifact(req.save_cond_path, cond_bundle, err)) {
                return false;
            }
            std::fprintf(stderr,
                         "[STAGE-A-COND] Saved Stage A condition artifact -> %s (text=%d neg=%d mm_vid=%zu mm_aud=%zu ctrl=%d)\n",
                         req.save_cond_path.c_str(),
                         io_cond.text_tokens,
                         io_cond.neg_text_tokens,
                         io_cond.mm_bundle.video_metas.size(),
                         io_cond.mm_bundle.audio_metas.size(),
                         io_cond.has_control_latent ? 1 : 0);
        }
        if (val.controlnet_active && req.pass2_controlnet && plan.is_twopass &&
            val.twopass_plan.has_value() && !io_cond.has_stage2_control_latent) {
            const auto& tp = *val.twopass_plan;
            const bool s2_has_active_step = std::any_of(
                tp.stage2_controlnet_active_steps.begin(),
                tp.stage2_controlnet_active_steps.end(),
                [](uint8_t x) { return x != 0u; });
            const float eff_p2_strength = req.effective_pass2_control_strength();
            if (s2_has_active_step || eff_p2_strength > 0.0f) {
                const int32_t t_lat_s2 = std::max<int32_t>(1, static_cast<int32_t>(tp.stage2_video_latent_shape[2]));
                const int32_t dst_w_s2 = tp.stage2_width;
                const int32_t dst_h_s2 = tp.stage2_height;
                const std::string eff_media = !req.pass2_control_video_path.empty()
                    ? req.pass2_control_video_path
                    : pass1_ctrl_media;
                if (dst_w_s2 == val.aligned_width && dst_h_s2 == val.aligned_height &&
                    eff_media == pass1_ctrl_media && io_cond.has_control_latent &&
                    io_cond.control_latent_shape[2] == t_lat_s2) {
                    io_cond.stage2_control_latent_shape = io_cond.control_latent_shape;
                    io_cond.stage2_control_latent = io_cond.control_latent;
                } else {
                    if (!encode_controlnet_latent_for_canvas(
                            req, paths.video_vae_enc_path, dst_w_s2, dst_h_s2, t_lat_s2,
                            eff_media, cn_is_inpaint, control_video_encode_fn,
                            io_cond.stage2_control_latent_shape, io_cond.stage2_control_latent, err,
                            dst_w_s2, dst_h_s2, control_video_encode_u8_fn)) {
                        return false;
                    }
                }
                io_cond.has_stage2_control_latent = true;
                if (trace_sink) trace_sink->controlnet_prepared = true;
                std::fprintf(stderr, "[STAGE-A-CTRL2] Prepared Stage-2 ControlNet latent [1,%lld,%lld,%lld,%lld] (%s)\n",
                             static_cast<long long>(io_cond.stage2_control_latent_shape[1]),
                             static_cast<long long>(io_cond.stage2_control_latent_shape[2]),
                             static_cast<long long>(io_cond.stage2_control_latent_shape[3]),
                             static_cast<long long>(io_cond.stage2_control_latent_shape[4]),
                             cn_is_inpaint ? "inpaint_49ch" : "hint_24ch");
            }
        }
        if (telem) telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
        return true;
    };

    hooks.prepare_stage2_control_latent = [trace_sink, telem, warm_ctx](
        const FullModeExecutionPlan& plan, StageACondArtifacts& io_cond, std::string* err) -> bool {
        if (io_cond.has_stage2_control_latent && !io_cond.stage2_control_latent.empty()) {
            return true;
        }
        const auto& req = plan.request;
        const auto& val = plan.validated;
        if (!val.twopass_plan.has_value()) {
            if (err) *err = "prepare_stage2_control_latent requires a validated two-pass plan";
            return false;
        }
        const auto& tp = *val.twopass_plan;
        const auto paths = resolve_live_paths(req);
        const int32_t t_lat = std::max<int32_t>(1, static_cast<int32_t>(tp.stage2_video_latent_shape[2]));
        const int32_t dst_w = tp.stage2_width;
        const int32_t dst_h = tp.stage2_height;
        const bool is_inpaint = (req.control_mode == H3ControlNetMode::Inpaint) ||
                                !req.control_inpaint_mask_path.empty();
        const std::string pass1_media = !req.control_video_path.empty()
            ? req.control_video_path
            : req.control_image_path;
        const std::string eff_media = !req.pass2_control_video_path.empty()
            ? req.pass2_control_video_path
            : pass1_media;
        if (dst_w == val.aligned_width && dst_h == val.aligned_height &&
            req.pass2_control_video_path.empty() && io_cond.has_control_latent && !io_cond.control_latent.empty() &&
            io_cond.control_latent_shape[2] == tp.stage2_video_latent_shape[2] &&
            io_cond.control_latent_shape[3] == tp.stage2_video_latent_shape[3] &&
            io_cond.control_latent_shape[4] == tp.stage2_video_latent_shape[4]) {
            io_cond.stage2_control_latent_shape = io_cond.control_latent_shape;
            io_cond.stage2_control_latent = io_cond.control_latent;
            io_cond.has_stage2_control_latent = true;
            if (trace_sink) trace_sink->controlnet_prepared = true;
            std::fprintf(stderr, "[STAGE-A-CTRL2] Prepared Stage-2 ControlNet latent [1,%lld,%lld,%lld,%lld] (%s, reused_p1)\n",
                         static_cast<long long>(io_cond.stage2_control_latent_shape[1]),
                         static_cast<long long>(io_cond.stage2_control_latent_shape[2]),
                         static_cast<long long>(io_cond.stage2_control_latent_shape[3]),
                         static_cast<long long>(io_cond.stage2_control_latent_shape[4]),
                         is_inpaint ? "inpaint_49ch" : "hint_24ch");
            return true;
        }

        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();

        const char* force_cpu_env = std::getenv("H3_FORCE_CPU_ENCODERS");
        const bool force_cpu_enc = (force_cpu_env != nullptr && std::strcmp(force_cpu_env, "1") == 0);
        int hip_dev_count = 0;
        const bool use_gpu_enc = !force_cpu_enc && (hipGetDeviceCount(&hip_dev_count) == hipSuccess && hip_dev_count > 0);

        bool enc_ok = false;
        bool used_gpu_enc = false;
        {
            video_vae::VideoVaeEncoderGpu local_v_enc_gpu;
            video_vae::VideoVaeMultiFrameEncoderCpu local_v_enc_cpu;
            VideoEncodeFn lazy_encode = [&](const float* ncthw, int32_t nf, int32_t h, int32_t w,
                                            std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                            std::string* e) -> bool {
                const auto t_enc0 = std::chrono::steady_clock::now();
                if (use_gpu_enc) {
                    if (!local_v_enc_gpu.is_loaded() && !local_v_enc_gpu.load(paths.video_vae_enc_path, e)) {
                        return false;
                    }
                    if (warm_ctx && warm_ctx->dit_currently_resident()) {
                        size_t free_b = 0, total_b = 0;
                        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (6ULL << 30)) {
                            warm_ctx->release_gpu_residency();
                        }
                    }
                    hipStream_t s = gpu_backend_compute_stream();
                    if (s == nullptr) {
                        if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu (A_ctrl2)";
                        return false;
                    }
                    used_gpu_enc = true;
                    VmmPool& pool = gpu_backend_vmm_pool();
                    bool ok = local_v_enc_gpu.encode_video_f32_vmm(pool, ncthw, nf, h, w, out_lat, oc, ot, oh, ow, s, e);
                    ok = ok && sync_persistent_streams();
                    if (telem) telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
                    local_v_enc_gpu.release_gpu();
                    pool.release_stage();
                    if (ok) {
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                        std::fprintf(stderr, "[STAGE-A-CTRL2-ENC] VideoVaeEncoderGpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                                     nf, w, h, oc, ot, oh, ow, ms);
                    }
                    return ok;
                }
                if (!local_v_enc_cpu.is_loaded() && !local_v_enc_cpu.load(paths.video_vae_enc_path, e)) {
                    return false;
                }
                const bool ok = local_v_enc_cpu.encode_video_f32(ncthw, nf, h, w, out_lat, oc, ot, oh, ow, 8, e);
                if (ok) {
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                    std::fprintf(stderr, "[STAGE-A-CTRL2-ENC] VideoVaeMultiFrameEncoderCpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                                 nf, w, h, oc, ot, oh, ow, ms);
                }
                return ok;
            };
            VideoControlEncodeU8Fn lazy_encode_u8 = nullptr;
            if (use_gpu_enc) {
                lazy_encode_u8 = [&](const uint8_t* src_u8, int32_t src_t, int32_t src_h, int32_t src_w,
                                     int32_t target_f, int32_t dh, int32_t dw,
                                     int32_t cref_w, int32_t cref_h,
                                     std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                     std::string* e) -> bool {
                    const auto t_enc0 = std::chrono::steady_clock::now();
                    if (!local_v_enc_gpu.is_loaded() && !local_v_enc_gpu.load(paths.video_vae_enc_path, e)) {
                        return false;
                    }
                    if (warm_ctx && warm_ctx->dit_currently_resident()) {
                        size_t free_b = 0, total_b = 0;
                        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (6ULL << 30)) {
                            warm_ctx->release_gpu_residency();
                        }
                    }
                    hipStream_t s = gpu_backend_compute_stream();
                    if (s == nullptr) {
                        if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu (A_ctrl2_u8)";
                        return false;
                    }
                    used_gpu_enc = true;
                    VmmPool& pool = gpu_backend_vmm_pool();
                    bool ok = local_v_enc_gpu.encode_control_video_u8_vmm(
                        pool, src_u8, src_t, src_h, src_w, target_f, dh, dw,
                        cref_w, cref_h, out_lat, oc, ot, oh, ow, s, e);
                    ok = ok && sync_persistent_streams();
                    if (telem) telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
                    local_v_enc_gpu.release_gpu();
                    pool.release_stage();
                    if (ok) {
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                        std::fprintf(stderr, "[STAGE-A-CTRL2-ENC] VideoVaeEncoderGpu(u8) T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                                     target_f, dw, dh, oc, ot, oh, ow, ms);
                    }
                    return ok;
                };
            }
            enc_ok = encode_controlnet_latent_for_canvas(
                req, paths.video_vae_enc_path, dst_w, dst_h, t_lat,
                eff_media, is_inpaint, lazy_encode,
                io_cond.stage2_control_latent_shape, io_cond.stage2_control_latent, err,
                dst_w, dst_h, lazy_encode_u8);
            local_v_enc_gpu.release_gpu();
        }
        (void)sync_persistent_streams();
        const uint64_t delta_mib = gpu_backend_release_and_measure_delta_mib("A_ctrl2");
        if (telem) telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
        if (!enc_ok) return false;
        if (delta_mib > kParityVmmPostFreeGateMiB) {
            if (err) {
                *err = "VMM post-free residual gate exceeded after stage A_ctrl2: delta=" +
                       std::to_string(delta_mib) + " MiB > " +
                       std::to_string(kParityVmmPostFreeGateMiB) + " MiB";
            }
            return false;
        }
        io_cond.has_stage2_control_latent = true;
        if (trace_sink) trace_sink->controlnet_prepared = true;
        std::fprintf(stderr, "[STAGE-A-CTRL2] Prepared Stage-2 ControlNet latent [1,%lld,%lld,%lld,%lld] (%s, vmm_delta=%llu MiB%s)\n",
                     static_cast<long long>(io_cond.stage2_control_latent_shape[1]),
                     static_cast<long long>(io_cond.stage2_control_latent_shape[2]),
                     static_cast<long long>(io_cond.stage2_control_latent_shape[3]),
                     static_cast<long long>(io_cond.stage2_control_latent_shape[4]),
                     is_inpaint ? "inpaint_49ch" : "hint_24ch",
                     static_cast<unsigned long long>(delta_mib),
                     used_gpu_enc ? ", gpu_enc" : ", cache_or_cpu");
        return true;
    };

    hooks.run_dit_pass = [trace_sink, telem, dit_residency, warm_ctx, extend_ctx, relay_slots](
        const FullModeExecutionPlan& plan, const DitPassInvokeContext& ctx, DitPassResult& out_res, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        if (!ctx.cond || ctx.cond->text_embed_bf16.empty()) {
            if (err) *err = "Stage B received empty Qwen3-VL text embeddings";
            return false;
        }
        const auto paths = resolve_live_paths(plan.request);
        const int32_t vt = static_cast<int32_t>(ctx.video_shape[2]);
        const int32_t lh = static_cast<int32_t>(ctx.video_shape[3]);
        const int32_t lw = static_cast<int32_t>(ctx.video_shape[4]);
        const int32_t at = static_cast<int32_t>(ctx.audio_shape[3]);

        std::vector<H3ResolvedRefBlock> refs;
        const auto& mm = ctx.cond->mm_bundle;
        for (size_t i = 0; i < mm.ordered_items.size(); ++i) {
            const auto& it = mm.ordered_items[i];
            if (it.comfy_kind == H3ComfySegmentKind::RefImg && it.cond_video_index >= 0) {
                const auto& vm = mm.video_metas[static_cast<size_t>(it.cond_video_index)];
                refs.push_back({H3RefBlockKind::Image, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]), 0, nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::CondAudio && i + 1 < mm.ordered_items.size() &&
                       mm.ordered_items[i + 1].comfy_kind == H3ComfySegmentKind::Cond) {
                const auto& am = mm.audio_metas[static_cast<size_t>(it.cond_audio_index)];
                const auto& vm = mm.video_metas[static_cast<size_t>(mm.ordered_items[++i].cond_video_index)];
                refs.push_back({H3RefBlockKind::VideoAudio, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]),
                    static_cast<int32_t>(am.shape[3]), nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::Cond && it.cond_video_index >= 0) {
                const auto& vm = mm.video_metas[static_cast<size_t>(it.cond_video_index)];
                refs.push_back({H3RefBlockKind::Video, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]), 0, nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::RefAudio && it.cond_audio_index >= 0) {
                const auto& am = mm.audio_metas[static_cast<size_t>(it.cond_audio_index)];
                refs.push_back({H3RefBlockKind::Audio, 0, 0, 0, static_cast<int32_t>(am.shape[3]), nullptr, 0, nullptr, 0});
            }
        }

        std::span<const H3ResolvedKeyframe> active_kfs{};
        if (ctx.pass_index == 1 && !ctx.cond->encoded_keyframes.empty()) {
            active_kfs = ctx.cond->encoded_keyframes;
        }

        H3LayoutConfig lcfg = plan.full_spec.layout_cfg.value_or(H3LayoutConfig{});
        lcfg.sink_decouple = plan.request.sink_decouple;
        H3MultimodalPackedLayout cond_layout{}, uncond_layout{};
        if (!build_h3_multimodal_packed_layout(
                ctx.cond->text_tokens, active_kfs, refs, at, {vt, lh, lw}, cond_layout, lcfg, err)) {
            return false;
        }
        H3CondPackage cond_pkg{}, uncond_pkg{};
        build_in_memory_cond_package(
            ctx.cond->text_tokens, ctx.cond->text_dim, ctx.cond->text_embed_bf16.data(), ctx.cond->text_token_tags.data(),
            ctx.video_shape, ctx.video_numel, ctx.audio_shape, ctx.audio_numel,
            &mm, active_kfs, cond_layout, ctx.schedule_cfg.spark_topk, ctx.seed, cond_pkg);

        const bool use_cfg = (ctx.schedule_cfg.cfg_scale > 1.0f);
        if (use_cfg) {
            if (ctx.cond->neg_text_embed_bf16.empty()) {
                if (err) *err = "CFG > 1 requested in DiT pass without negative text embeddings";
                return false;
            }
            if (!build_h3_multimodal_packed_layout(
                    ctx.cond->neg_text_tokens, {}, {}, at, {vt, lh, lw}, uncond_layout, lcfg, err)) {
                return false;
            }
            build_in_memory_cond_package(
                ctx.cond->neg_text_tokens, ctx.cond->neg_text_dim, ctx.cond->neg_text_embed_bf16.data(),
                ctx.cond->neg_text_token_tags.data(), ctx.video_shape, ctx.video_numel,
                ctx.audio_shape, ctx.audio_numel, nullptr, {}, uncond_layout, ctx.schedule_cfg.spark_topk, ctx.seed, uncond_pkg);
        }

        std::vector<H3LoraSpec> loras = ctx.active_loras;
        for (auto& l : loras) l.path = resolve_lora_file(paths.models_dir, l.path);
        if (ctx.pass_index == 2 && loras.empty()) {
            const std::string def_turbo = resolve_default_turbo_lora(paths.models_dir, plan.validated.mode);
            if (!def_turbo.empty()) loras.push_back({def_turbo, 1.0f, true});
        }

        H3LoraCompatMode lora_compat_mode = H3LoraCompatMode::Exact;
        if (!plan.request.lora_compat.empty() &&
            !parse_h3_lora_compat_mode(plan.request.lora_compat, lora_compat_mode, err)) {
            return false;
        }

        H3DualPassScheduleConfig run_cfg = ctx.schedule_cfg;
        if (use_cfg) run_cfg.reuse_kv = false;
        run_cfg.tvd_beta = plan.request.tvd_beta;
        run_cfg.cfg_cache = plan.request.cfg_cache && use_cfg;
        run_cfg.dc_fbcache = (ctx.pass_index == 1) ? plan.request.dc_fbcache : false;
        if (plan.request.solver == "abm32" && !run_cfg.use_abm32) {
            run_cfg.use_abm32 = true;
            run_cfg.use_unipc = false;
            run_cfg.abm32_gamma = (ctx.pass_index == 2)
                ? plan.request.pass2_abm32_gamma
                : plan.request.abm32_gamma;
            run_cfg.abm32_max_order = 3;
            const float eff_pin_strength = (ctx.pass_index == 2)
                ? plan.request.effective_pass2_control_strength()
                : plan.request.control_strength;
            const float eff_pin_end = (ctx.pass_index == 2)
                ? plan.request.effective_pass2_control_end()
                : plan.request.control_end;
            const bool cn_pin_active =
                plan.validated.controlnet_active &&
                (ctx.pass_index == 1 || (ctx.pass_index == 2 && plan.request.pass2_controlnet)) &&
                eff_pin_strength > 0.0f &&
                eff_pin_end > 0.0f && eff_pin_end < 1.0f;
            if (cn_pin_active && run_cfg.abm32_knot_pin_b.empty()) {
                run_cfg.abm32_knot_pin_b.push_back(1.0f - eff_pin_end);
            }
        } else if ((plan.request.solver == "unipc" || plan.request.solver == "unipc3m" || plan.request.unipc_3m) &&
                   !run_cfg.use_unipc) {
            const bool req_unipc_3m = plan.request.unipc_3m || (plan.request.solver == "unipc3m");
            run_cfg.use_unipc = true;
            run_cfg.use_unipc_3m = req_unipc_3m;
            run_cfg.unipc_max_order = req_unipc_3m ? 3 : 2;
            run_cfg.use_abm32 = false;
            run_cfg.use_pass2_curvature_grid = (ctx.pass_index == 2) && plan.request.pass2_curvature_grid;
            run_cfg.use_curvature_grid_v2 = plan.request.curvature_grid_v2;
            const float eff_pin_strength = (ctx.pass_index == 2)
                ? plan.request.effective_pass2_control_strength()
                : plan.request.control_strength;
            const float eff_pin_end = (ctx.pass_index == 2)
                ? plan.request.effective_pass2_control_end()
                : plan.request.control_end;
            const bool cn_pin_active =
                plan.validated.controlnet_active &&
                (ctx.pass_index == 1 || (ctx.pass_index == 2 && plan.request.pass2_controlnet)) &&
                eff_pin_strength > 0.0f &&
                eff_pin_end > 0.0f && eff_pin_end < 1.0f;
            if (cn_pin_active && run_cfg.abm32_knot_pin_b.empty()) {
                run_cfg.abm32_knot_pin_b.push_back(1.0f - eff_pin_end);
            }
        }
        if (run_cfg.use_unipc) {
            const bool req_unipc_3m = plan.request.unipc_3m || (plan.request.solver == "unipc3m") || run_cfg.use_unipc_3m;
            run_cfg.use_unipc_3m = req_unipc_3m;
            run_cfg.unipc_max_order = req_unipc_3m ? 3 : std::max<int32_t>(2, run_cfg.unipc_max_order);
            run_cfg.use_curvature_grid_v2 = run_cfg.use_curvature_grid_v2 || plan.request.curvature_grid_v2;
        }
        std::vector<float> effective_sigmas_v = ctx.schedule_table.sigmas_v;
        if (run_cfg.use_abm32 && !ctx.schedule_table.is_abm32) {
            H3Abm32ScheduleConfig abm_cfg{};
            abm_cfg.steps = run_cfg.steps;
            abm_cfg.denoise = run_cfg.denoise;
            abm_cfg.shift_v = run_cfg.shift_v;
            abm_cfg.shift_a = run_cfg.shift_a;
            abm_cfg.gamma = run_cfg.abm32_gamma;
            abm_cfg.lock_audio = run_cfg.lock_audio;
            abm_cfg.knot_pin_b_values = run_cfg.abm32_knot_pin_b;
            abm_cfg.max_order = run_cfg.abm32_max_order;
            abm_cfg.final_kp = 2;
            H3Abm32Schedule abm_sched{};
            if (!build_abm32_schedule(abm_cfg, abm_sched, err)) {
                return false;
            }
            effective_sigmas_v = std::move(abm_sched.sigmas_v);
        } else if (run_cfg.use_unipc && !ctx.schedule_table.is_unipc) {
            H3UniPcScheduleConfig u_cfg{};
            u_cfg.steps = run_cfg.steps;
            u_cfg.denoise = run_cfg.denoise;
            u_cfg.shift_v = run_cfg.shift_v;
            u_cfg.shift_a = run_cfg.shift_a;
            u_cfg.gamma = (ctx.pass_index == 2)
                ? plan.request.pass2_abm32_gamma
                : plan.request.abm32_gamma;
            u_cfg.lock_audio = run_cfg.lock_audio;
            u_cfg.use_pass2_curvature_grid = run_cfg.use_pass2_curvature_grid;
            u_cfg.use_curvature_grid_v2 = run_cfg.use_curvature_grid_v2;
            u_cfg.enable_unipc_3m = run_cfg.use_unipc_3m;
            u_cfg.knot_pin_b_values = run_cfg.abm32_knot_pin_b;
            u_cfg.max_order = run_cfg.use_unipc_3m ? 3 : std::max<int32_t>(2, run_cfg.unipc_max_order);
            u_cfg.tvd_beta = run_cfg.tvd_beta;
            H3UniPcSchedule u_sched{};
            if (!build_unipc_schedule(u_cfg, u_sched, err)) {
                return false;
            }
            effective_sigmas_v = std::move(u_sched.sigmas_v);
        }
        const auto t_sched = collect_unique_timesteps(
            effective_sigmas_v, run_cfg.shift_v, run_cfg.shift_a,
            run_cfg.lock_audio, cond_pkg.has_visual_cond(), cond_pkg.has_audio_cond());
        if (ctx.pass_index == 1) {
            run_cfg.spark_topk_schedule = plan.request.spark_topk_schedule;
            run_cfg.spark_topk_per_step = plan.validated.spark_topk_per_step;
            run_cfg.spark_layer_mask_reuse = plan.validated.spark_layer_mask_reuse;
        } else {
            run_cfg.spark_topk_schedule = plan.request.pass2_spark_topk_schedule;
            if (plan.validated.twopass_plan.has_value()) {
                run_cfg.spark_topk_per_step = plan.validated.twopass_plan->stage2_spark_topk_per_step;
                run_cfg.spark_layer_mask_reuse = plan.validated.twopass_plan->stage2_spark_layer_mask_reuse;
            } else {
                run_cfg.spark_layer_mask_reuse = plan.validated.spark_layer_mask_reuse;
            }
        }
        float max_topk_hint = run_cfg.spark_topk;
        for (float tk : run_cfg.spark_topk_per_step) {
            max_topk_hint = std::max(max_topk_hint, tk);
        }
        if (plan.request.outlier_protect || plan.request.layer_adaptive_topk || plan.request.cube_sparse_v2) {
            max_topk_hint = std::max(max_topk_hint, kDefaultOutlierB2Topk);
        }

        const std::vector<uint8_t>* pass_cn_active_steps = nullptr;
        if (plan.validated.controlnet_active) {
            if (ctx.pass_index == 1) {
                pass_cn_active_steps = &plan.validated.controlnet_active_steps;
            } else if (ctx.pass_index == 2 && plan.request.pass2_controlnet &&
                       plan.validated.twopass_plan.has_value()) {
                pass_cn_active_steps = &plan.validated.twopass_plan->stage2_controlnet_active_steps;
            }
        }
        const float eff_cn_strength = (ctx.pass_index == 1)
            ? plan.request.control_strength
            : plan.request.effective_pass2_control_strength();
        const bool cn_has_active_step =
            (pass_cn_active_steps != nullptr) &&
            std::any_of(pass_cn_active_steps->begin(), pass_cn_active_steps->end(),
                        [](uint8_t x) { return x != 0u; });
        const bool cn_enabled_this_pass = cn_has_active_step && (eff_cn_strength > 0.0f);

        const int32_t max_seq_hint = use_cfg ? std::max(cond_pkg.seq_len, uncond_pkg.seq_len) : cond_pkg.seq_len;
        float attn_temp_scale = 1.0f;
        if (ctx.frame_count > 362) {
            const int32_t vid_tok_per_t = ((lh + 1) / 2) * ((lw + 1) / 2);
            const int32_t extra_vt = std::max<int32_t>(0, vt - kLongTakeB2MaxGlobalLatentT);
            const int32_t at_362 = (at > 0)
                ? static_cast<int32_t>(std::lround(static_cast<double>(at) * 362.0 / static_cast<double>(ctx.frame_count)))
                : 0;
            const int32_t extra_at = std::max<int32_t>(0, at - at_362);
            const int32_t ref_seq_362 = std::max<int32_t>(1, max_seq_hint - extra_vt * vid_tok_per_t - extra_at);
            attn_temp_scale = compute_long_take_attn_temp(max_seq_hint, ref_seq_362);
        }

        H3ModelLoadOptions lo{};
        lo.model_path = paths.dit_path;
        lo.reuse_kv = run_cfg.reuse_kv;
        lo.lock_audio = run_cfg.lock_audio;
        lo.mlp_chunk_tokens = 0;
        lo.loras = loras;
        lo.max_seq_len_hint = max_seq_hint;
        lo.max_text_len_hint = use_cfg ? std::max(cond_pkg.text_len, uncond_pkg.text_len) : cond_pkg.text_len;
        lo.spark_layer_mask_reuse = run_cfg.spark_layer_mask_reuse;
        lo.spark_topk_max_hint = max_topk_hint;
        lo.cube_sparse = plan.request.cube_sparse || plan.request.cube_sparse_v2;
        lo.cube_sparse_v2 = plan.request.cube_sparse_v2;
        lo.layer_adaptive_topk = plan.request.layer_adaptive_topk;
        lo.layer_adaptive_action = plan.request.layer_adaptive_topk &&
                                   (cn_enabled_this_pass || plan.validated.controlnet_active);
        lo.outlier_b1_topk = 0.36f;
        lo.image_fast_prefix_kv = false;
        lo.cn_cache_stride = cn_enabled_this_pass ? std::clamp(plan.request.cn_cache_stride, 1, 2) : 1;
        lo.cn_share_spark_mask = cn_enabled_this_pass && plan.request.cn_share_spark_mask;
        // Red-team Veto #22: taylorseer is hard-locked OFF in Stage B2 and when ControlNet is active
        lo.taylorseer = (ctx.pass_index == 1) && !cn_enabled_this_pass && plan.request.taylorseer;
        lo.sink_decouple = plan.request.sink_decouple;
        lo.outlier_layer_protect = plan.request.outlier_protect;
        lo.outlier_qk_threshold = kDefaultOutlierQkThreshold;
        lo.outlier_b2_topk = kDefaultOutlierB2Topk;
        lo.ctrl_active = cn_enabled_this_pass;
        lo.lora_compat = lora_compat_mode;
        lo.enable_step_megagraph = true;
        lo.cfg_cache = plan.request.cfg_cache;
        lo.is_pass2_stage = (ctx.pass_index == 2);
        lo.dc_fbcache = (ctx.pass_index == 1) ? plan.request.dc_fbcache : false;
        lo.tvd_beta = plan.request.tvd_beta;
        lo.attn_temp_scale = attn_temp_scale;

        const int32_t eff_dense = std::clamp(run_cfg.dense_steps, 0, run_cfg.steps);
        const char* solver_name = run_cfg.use_unipc
            ? (run_cfg.use_unipc_3m ? "unipc3m" : "unipc")
            : (run_cfg.use_abm32 ? "abm32" : "euler");
        std::fprintf(stderr,
                     "[STAGE-%s-DiT] %dx%d frames=%d S=%d steps=%d (%dD+%dS) spark_topk=%.2f mask_reuse=%d cfg=%.2f reuse_kv=%d lock_audio=%d solver=%s lora_compat=%s cfg_cache=%d dc_fbcache=%d tvd_beta=%.3f attn_temp=%.4f cube=%d sink_decouple=%d outlier_protect=%d\n",
                     ctx.stage_code.c_str(), ctx.width, ctx.height, ctx.frame_count, cond_pkg.seq_len,
                     run_cfg.steps, eff_dense, run_cfg.steps - eff_dense, run_cfg.spark_topk,
                     run_cfg.spark_layer_mask_reuse, run_cfg.cfg_scale,
                     run_cfg.reuse_kv ? 1 : 0, run_cfg.lock_audio ? 1 : 0,
                     solver_name, to_string(lo.lora_compat),
                     lo.cfg_cache ? 1 : 0, lo.dc_fbcache ? 1 : 0,
                     lo.tvd_beta, lo.attn_temp_scale,
                     lo.cube_sparse ? 1 : 0, lo.sink_decouple ? 1 : 0,
                     lo.outlier_layer_protect ? 1 : 0);

        if (warm_ctx && warm_ctx->impl()) {
            if (warm_ctx->impl()->resident_image_vae) {
                warm_ctx->impl()->release_image_vae(&gpu_backend_vmm_pool());
            }
            StageTransitionRecord trec{};
            if (!warm_ctx->impl()->stage_manager.transition_to(ActiveStage::DIT_VIDEO, paths.dit_path, &trec, err)) {
                dit_residency->release_all();
                return false;
            }
        }
        H3Model* model_ptr = &dit_residency->ensure_model();
        if (model_ptr->weights_loaded() && model_ptr->loaded_model_path() != paths.dit_path) {
            dit_residency->release_all();
            model_ptr = &dit_residency->ensure_model();
        }
        H3Model& model = *model_ptr;
        model.set_lora_compat(lora_compat_mode);
        if (model.weights_loaded()) {
            if (!model.reconfigure_loras(loras, err)) {
                dit_residency->release_all();
                return false;
            }
        } else {
            if (!model.load_persistent_weights(paths.dit_path, loras, err)) {
                dit_residency->release_all();
                return false;
            }
        }
        // v0.6.0 Wave 2: Single-pass B1+B2 joint AdaLN precomputation + Swap==0B standby pagecache policy
        if (ctx.pass_index == 1 && plan.is_twopass && plan.validated.twopass_plan.has_value()) {
            const auto& tp = *plan.validated.twopass_plan;
            H3DualPassScheduleConfig b2_sc = H3DualPassScheduler::make_stage_b2_config(
                tp.stage2_sample_cfg.steps, tp.stage2_sample_cfg.denoise, tp.stage2_cfg_plan.cfg_scale,
                true, tp.stage2_sample_cfg.shift_v, tp.stage2_sample_cfg.shift_a);
            b2_sc.dense_steps = tp.stage2_sample_cfg.dense_steps;
            b2_sc.spark_topk = tp.stage2_sample_cfg.spark_topk;
            b2_sc.reuse_kv = tp.stage2_sample_cfg.reuse_kv;
            b2_sc.use_abm32 = (plan.request.solver == "abm32");
            b2_sc.use_unipc = (plan.request.solver == "unipc");
            b2_sc.use_pass2_curvature_grid = plan.request.pass2_curvature_grid;
            b2_sc.abm32_gamma = plan.request.pass2_abm32_gamma;
            b2_sc.abm32_max_order = 3;
            const float eff_p2_cn_strength = plan.request.effective_pass2_control_strength();
            const float eff_p2_cn_end = plan.request.effective_pass2_control_end();
            if ((b2_sc.use_abm32 || b2_sc.use_unipc) && plan.validated.controlnet_active && plan.request.pass2_controlnet &&
                eff_p2_cn_strength > 0.0f && eff_p2_cn_end > 0.0f && eff_p2_cn_end < 1.0f) {
                b2_sc.abm32_knot_pin_b.push_back(1.0f - eff_p2_cn_end);
            }
            H3DualPassScheduleTable b2_tbl{};
            if (H3DualPassScheduler::build_schedule(b2_sc, b2_tbl, nullptr)) {
                std::vector<float> combined_t = t_sched.unique_t;
                for (const auto& sp2 : b2_tbl.steps) {
                    combined_t.push_back(1.0f - sp2.sigma_v);
                    combined_t.push_back(1.0f - sp2.sigma_a);
                }
                std::sort(combined_t.begin(), combined_t.end());
                std::vector<float> dedup_t;
                dedup_t.reserve(combined_t.size());
                for (float tv : combined_t) {
                    if (dedup_t.empty() || std::fabs(dedup_t.back() - tv) > 1e-6f) {
                        dedup_t.push_back(tv);
                    }
                }
                if (!dedup_t.empty() && !model.has_joint_adaln_for(dedup_t)) {
                    if (!model.precompute_joint_adaln(dedup_t, err)) {
                        dit_residency->release_all();
                        return false;
                    }
                }
            }
        }
        model.evict_model_pagecache();
        if (warm_ctx && warm_ctx->impl()) {
            const std::string standby_path = resolve_standby_backbone_path(paths.models_dir, /*active_is_image=*/false);
            std::string policy_action;
            (void)warm_ctx->impl()->stage_manager.advise_standby_backbone_policy(
                paths.dit_path, standby_path, query_file_size_bytes(standby_path), &policy_action);
        }
        const bool want_362f_windowed =
            (ctx.pass_index == 2) && plan.request.b2_windowed_362f &&
            (vt >= kLongTakeB2MaxGlobalLatentT) && (vt > kLongTakeB2Window362fLatentT);
        const bool use_b2_sliding_window =
            (ctx.pass_index == 2) && (ctx.video_numel > 0) &&
            ((vt > kLongTakeB2MaxGlobalLatentT) || want_362f_windowed);
        if (!use_b2_sliding_window) {
            if (!model.init_session(lo, cond_pkg, t_sched, err)) {
                dit_residency->release_all();
                return false;
            }
            if (use_cfg && !model.init_uncond_branch(uncond_pkg, err)) {
                dit_residency->release_all();
                return false;
            }
            // v0.6.0 Wave 3: Inject Stage C z_up 3D Laplacian brick priority into Cube-Sparse 2.0
            if (ctx.pass_index == 2 && lo.cube_sparse_v2 && ctx.video_init != nullptr && ctx.video_numel > 0) {
                const int32_t vc_p = static_cast<int32_t>(ctx.video_shape[1]);
                const size_t z_bytes = ctx.video_numel * sizeof(float);
                const bool can_reuse_slot1 =
                    (relay_slots && relay_slots->d_slot1 != nullptr &&
                     relay_slots->slot1_bytes >= z_bytes &&
                     vt <= kLongTakeStageCWindowT);
                if (can_reuse_slot1) {
                    if (!model.set_video_brick_priority_from_device_latent(
                            relay_slots->d_slot1, vc_p, vt, lh, lw, 0.15f, err)) {
                        dit_residency->release_all();
                        return false;
                    }
                } else {
                    float* d_z_up_tmp = nullptr;
                    if (hipMalloc(&d_z_up_tmp, z_bytes) != hipSuccess || !d_z_up_tmp) {
                        if (err) *err = "hipMalloc failed for Stage B2 z_up Laplacian priority buffer";
                        dit_residency->release_all();
                        return false;
                    }
                    const bool prio_ok =
                        pinned_h2d_once(d_z_up_tmp, ctx.video_init, z_bytes, model.compute_stream()) &&
                        model.set_video_brick_priority_from_device_latent(
                            d_z_up_tmp, vc_p, vt, lh, lw, 0.15f, err) &&
                        (hipStreamSynchronize(model.compute_stream()) == hipSuccess);
                    (void)hipFree(d_z_up_tmp);
                    if (!prio_ok) {
                        dit_residency->release_all();
                        return false;
                    }
                }
            }
        }

        H3ControlNetGpu ctrl;
        const bool keep_cn_pinned_for_b2 =
            (ctx.pass_index == 1 && plan.is_twopass && plan.request.pass2_controlnet);
        ctrl.set_keep_pinned_cache_for_b2(keep_cn_pinned_for_b2);
        struct ControlNetDetachGuard {
            H3Model* model = nullptr;
            H3ControlNetGpu* ctrl = nullptr;
            bool active = false;
            ~ControlNetDetachGuard() {
                if (active) {
                    if (model) model->detach_controlnet();
                    if (ctrl) ctrl->release();
                }
            }
        } cn_guard{&model, &ctrl, false};
        if (cn_enabled_this_pass && !use_b2_sliding_window) {
            const std::vector<float>* cn_latent_vec = nullptr;
            std::array<int64_t, 5> cn_latent_shape{1, 0, 0, 0, 0};
            if (ctx.pass_index == 2) {
                if (ctx.cond->has_stage2_control_latent && !ctx.cond->stage2_control_latent.empty()) {
                    cn_latent_vec = &ctx.cond->stage2_control_latent;
                    cn_latent_shape = ctx.cond->stage2_control_latent_shape;
                } else if (ctx.cond->has_control_latent && !ctx.cond->control_latent.empty() &&
                           static_cast<int32_t>(ctx.cond->control_latent_shape[2]) == vt &&
                           static_cast<int32_t>(ctx.cond->control_latent_shape[3]) == lh &&
                           static_cast<int32_t>(ctx.cond->control_latent_shape[4]) == lw) {
                    cn_latent_vec = &ctx.cond->control_latent;
                    cn_latent_shape = ctx.cond->control_latent_shape;
                }
            } else if (ctx.cond->has_control_latent && !ctx.cond->control_latent.empty()) {
                cn_latent_vec = &ctx.cond->control_latent;
                cn_latent_shape = ctx.cond->control_latent_shape;
            }
            if (cn_latent_vec == nullptr || cn_latent_vec->empty()) {
                dit_residency->release_all();
                if (err) {
                    *err = (ctx.pass_index == 2)
                        ? ("ControlNet active in Stage " + ctx.stage_code +
                           " but Stage-2 control_latent is empty (and Pass-1 control_latent does not match [" +
                           std::to_string(vt) + "x" + std::to_string(lh) + "x" + std::to_string(lw) + "])")
                        : ("ControlNet active in Stage " + ctx.stage_code + " but Stage-A control_latent is empty");
                }
                return false;
            }
            const int32_t c_ctrl = static_cast<int32_t>(cn_latent_shape[1]);
            const int32_t ct = static_cast<int32_t>(cn_latent_shape[2]);
            const int32_t ch = static_cast<int32_t>(cn_latent_shape[3]);
            const int32_t cw = static_cast<int32_t>(cn_latent_shape[4]);
            if (ct != vt || ch != lh || cw != lw) {
                dit_residency->release_all();
                if (err) {
                    *err = "ControlNet latent spatial/temporal shape [" + std::to_string(ct) + "x" +
                           std::to_string(ch) + "x" + std::to_string(cw) +
                           "] does not match Stage " + ctx.stage_code + " target [" +
                           std::to_string(vt) + "x" + std::to_string(lh) + "x" + std::to_string(lw) + "]";
                }
                return false;
            }
            const std::string cn_path = resolve_controlnet_file(paths.models_dir, plan.request.controlnet_path);
            const size_t hidden_sz = static_cast<size_t>(
                model.config().hidden_size > 0 ? model.config().hidden_size : 5376);
            const size_t n_vid_tokens =
                static_cast<size_t>(vt) *
                static_cast<size_t>((lh + 1) / 2) *
                static_cast<size_t>((lw + 1) / 2);
            const size_t embed_est_bytes = n_vid_tokens * 196ULL * sizeof(float);
            const size_t max_branch_seq = static_cast<size_t>(std::max<int32_t>(
                0, use_cfg ? std::max(model.seq_len(), model.uncond_seq_len()) : model.seq_len()));
            const size_t stream_est_bytes =
                max_branch_seq * hidden_sz * sizeof(__hip_bfloat16) * (use_cfg ? 2ULL : 1ULL);
            const size_t expected_branch_vram_bytes =
                embed_est_bytes + stream_est_bytes + (256ULL << 20);
            const bool force_streaming_slots =
                (ctx.pass_index == 2) || (static_cast<int64_t>(lh) * static_cast<int64_t>(lw) >= 64LL * 96LL);
            cn_guard.active = true;
            if (!ctrl.load_and_precompute_adaln(
                    cn_path, eff_cn_strength, t_sched, *pass_cn_active_steps,
                    model.t_emb_all_dev(), model.unique_t_count(),
                    model.blas_context(), model.compute_stream(), err,
                    /*rot_dim=*/96, /*norm_eps=*/1e-6f, /*qk_norm_eps=*/1e-6f,
                    force_streaming_slots, expected_branch_vram_bytes) ||
                !ctrl.init_branch(
                    false, model.seq_len(), cond_pkg.segments, model.cond_mod_segment_count(),
                    &model.blas_context(), cn_latent_vec->data(),
                    c_ctrl, vt, lh, lw, model.compute_stream(), err) ||
                (use_cfg && !ctrl.init_branch(
                    true, model.uncond_seq_len(), uncond_pkg.segments, model.uncond_mod_segment_count(),
                    nullptr, nullptr, 0, 0, 0, 0, model.compute_stream(), err))) {
                model.detach_controlnet();
                ctrl.release();
                cn_guard.active = false;
                dit_residency->release_all();
                return false;
            }
            model.attach_controlnet(&ctrl);
            std::fprintf(stderr, "[STAGE-%s-CTRL] Attached H3ControlNetGpu (C=%d, strength=%.2f, active_steps=%d/%d, i8=%d, resident=%d, force_stream=%d, slot_mib=%.1f, pinned_mib=%.1f)\n",
                         ctx.stage_code.c_str(), c_ctrl, eff_cn_strength,
                         ctrl.stats().active_step_count, run_cfg.steps,
                         ctrl.stats().convrot_i8_mode ? 1 : 0,
                         ctrl.stats().resident_blocks_mode ? 1 : 0,
                         force_streaming_slots ? 1 : 0,
                         static_cast<double>(ctrl.stats().slot_vram_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ctrl.stats().pinned_host_bytes) / (1024.0 * 1024.0));
        }

        std::vector<float> v_noise, a_noise;
        if (!prepare_av_noise_f32(ctx.seed, ctx.video_numel, ctx.audio_numel, run_cfg.lock_audio, v_noise, a_noise, err)) {
            if (cn_guard.active) { model.detach_controlnet(); ctrl.release(); cn_guard.active = false; }
            dit_residency->release_all();
            return false;
        }
        out_res.video_latent.assign(ctx.video_numel, 0.0f);
        out_res.audio_latent.assign(ctx.audio_numel, 0.0f);

        bool ok = false;
        if (use_b2_sliding_window) {
            B2SlidingWindowPlanConfig wcfg{};
            if (vt <= kLongTakeB2MaxGlobalLatentT && plan.request.b2_windowed_362f) {
                wcfg.allow_362f_windowed = true;
                wcfg.window_t = kLongTakeB2Window362fLatentT;
                wcfg.overlap_t = (plan.request.b2_window_overlap_explicit && plan.request.b2_window_overlap > 0)
                    ? plan.request.b2_window_overlap
                    : kLongTakeB2Overlap362fLatentT;
                wcfg.enforce_period5_lock = (wcfg.overlap_t >= kLongTakeB2OverlapLockedT);
            } else {
                wcfg.allow_362f_windowed = plan.request.b2_windowed_362f;
                wcfg.window_t = kLongTakeB2WindowLatentT;
                if (plan.request.b2_window_overlap == kLongTakeB2OverlapLockedT) {
                    wcfg.overlap_t = kLongTakeB2OverlapLockedT;
                    wcfg.enforce_period5_lock = true;
                } else if (plan.request.b2_window_overlap == kLongTakeB2OverlapDraftT) {
                    wcfg.overlap_t = kLongTakeB2OverlapDraftT;
                    wcfg.enforce_period5_lock = false;
                } else if (plan.request.b2_window_overlap > 0) {
                    wcfg.overlap_t = plan.request.b2_window_overlap;
                    wcfg.enforce_period5_lock = false;
                } else {
                    wcfg.overlap_t = kLongTakeB2OverlapLatentT;
                    wcfg.enforce_period5_lock = false;
                }
            }
            // Guardrail: when P2-CN is active, forbid expanding W > 62
            if (cn_enabled_this_pass && wcfg.window_t > kLongTakeB2Window362fLatentT) {
                wcfg.window_t = kLongTakeB2Window362fLatentT;
            }
            const auto windows = build_long_take_b2_windows_v2(vt, wcfg, err);
            if (windows.empty()) {
                dit_residency->release_all();
                return false;
            }
            const int32_t vc = static_cast<int32_t>(ctx.video_shape[1]);
            const size_t hw = static_cast<size_t>(lh) * static_cast<size_t>(lw);
            const int32_t ac = (at > 0) ? static_cast<int32_t>(ctx.audio_shape[1]) : 0;
            const int32_t as = (at > 0) ? static_cast<int32_t>(ctx.audio_shape[2]) : 0;

            H3DualPassScheduleTable b2_win_sched{};
            if (!H3DualPassScheduler::build_schedule(run_cfg, b2_win_sched, err)) {
                dit_residency->release_all();
                return false;
            }
            bool cn_loaded_for_win = false;

            std::fprintf(stderr,
                         "[STAGE-B2-WINDOW] MultiDiffusion-in-Time (4xF32 GPU-resident) active: vt=%d windows=%zu W=%d O=%d p5_lock=%d steps=%d solver=%s",
                         vt, windows.size(), wcfg.window_t, wcfg.overlap_t,
                         wcfg.enforce_period5_lock ? 1 : 0,
                         run_cfg.steps, solver_name);
            for (size_t wi = 0; wi < windows.size(); ++wi) {
                std::fprintf(stderr, " w%zu=[%d,%d)", wi, windows[wi].t_start, windows[wi].t_end);
            }
            std::fprintf(stderr, "\n");
            if (telem) telem->long_take_windowed_executed = true;

            // Precompute proportional locked-audio slices per window (equal length for equal win_vt so HIP graphs reuse).
            struct WinAudioSlice {
                int32_t a_start = 0;
                int32_t a_len = 0;
            };
            std::vector<WinAudioSlice> win_audio_slices(windows.size());
            int32_t max_w_vt = 0;
            for (size_t m = 0; m < windows.size(); ++m) {
                const int32_t wlen = windows[m].valid_len();
                max_w_vt = std::max(max_w_vt, wlen);
                if (at <= 0) continue;
                int32_t alen = std::clamp<int32_t>(
                    static_cast<int32_t>(std::lround(static_cast<double>(at) * static_cast<double>(wlen) / static_cast<double>(vt))),
                    1, at);
                int32_t astart = static_cast<int32_t>(std::lround(
                    static_cast<double>(at) * static_cast<double>(windows[m].t_start) / static_cast<double>(vt)));
                if (windows[m].t_end >= vt) {
                    astart = std::max<int32_t>(0, at - alen);
                }
                astart = std::clamp<int32_t>(astart, 0, std::max<int32_t>(0, at - alen));
                win_audio_slices[m] = {astart, alen};
            }
            if (ctx.audio_numel > 0 && ctx.audio_init != nullptr) {
                std::memcpy(out_res.audio_latent.data(), ctx.audio_init, ctx.audio_numel * sizeof(float));
            }

            // Compute per-frame inverse Raised-Cosine weight sum [vt] on host (uploaded once to GPU).
            std::vector<double> w_sum_f64(static_cast<size_t>(vt), 0.0);
            for (const auto& w : windows) {
                for (int32_t lt = 0; lt < w.valid_len(); ++lt) {
                    w_sum_f64[static_cast<size_t>(w.t_start + lt)] += static_cast<double>(w.weights[static_cast<size_t>(lt)]);
                }
            }
            std::vector<float> inv_w_sum_f32(static_cast<size_t>(vt), 1.0f);
            for (int32_t t = 0; t < vt; ++t) {
                const double ws = w_sum_f64[static_cast<size_t>(t)];
                if (!(ws > 0.0) || !std::isfinite(ws)) {
                    if (err) *err = "Windowed Stage B2: zero or non-finite Raised-Cosine weight sum at t=" + std::to_string(t);
                    dit_residency->release_all();
                    return false;
                }
                inv_w_sum_f32[static_cast<size_t>(t)] = static_cast<float>(1.0 / ws);
            }

            // Device-resident 4xF32 global state (strictly FP32, never BF16):
            // d_x_global, d_v_accum, d_v_hist1, d_v_hist2 + per-window slice/CFG/weight buffers.
            const size_t video_bytes = ctx.video_numel * sizeof(float);
            const size_t max_win_v_numel = static_cast<size_t>(vc) * static_cast<size_t>(std::max<int32_t>(max_w_vt, 1)) * hw;
            const size_t max_win_v_bytes = max_win_v_numel * sizeof(float);
            const bool partial_denoise = (run_cfg.denoise < 0.9999f);
            const bool need_z_up_dev = (ctx.video_init != nullptr) && (partial_denoise || lo.cube_sparse_v2);

            struct DeviceWindowBufs {
                float* d_x_global = nullptr;
                float* d_v_accum = nullptr;
                float* d_v_hist1 = nullptr;
                float* d_v_hist2 = nullptr;
                float* d_win_vx = nullptr;
                float* d_win_v_cond = nullptr;
                float* d_win_v_guided = nullptr;
                float* d_z_up_global = nullptr;
                float* d_z_up_win = nullptr;
                float* d_noise_init = nullptr;
                float* d_inv_w_sum = nullptr;
                float* d_win_weights_flat = nullptr;
                uint32_t* d_nan_flag = nullptr;
                ~DeviceWindowBufs() {
                    if (d_nan_flag) (void)hipFree(d_nan_flag);
                    if (d_win_weights_flat) (void)hipFree(d_win_weights_flat);
                    if (d_inv_w_sum) (void)hipFree(d_inv_w_sum);
                    if (d_noise_init) (void)hipFree(d_noise_init);
                    if (d_z_up_win) (void)hipFree(d_z_up_win);
                    if (d_z_up_global) (void)hipFree(d_z_up_global);
                    if (d_win_v_guided) (void)hipFree(d_win_v_guided);
                    if (d_win_v_cond) (void)hipFree(d_win_v_cond);
                    if (d_win_vx) (void)hipFree(d_win_vx);
                    if (d_v_hist2) (void)hipFree(d_v_hist2);
                    if (d_v_hist1) (void)hipFree(d_v_hist1);
                    if (d_v_accum) (void)hipFree(d_v_accum);
                    if (d_x_global) (void)hipFree(d_x_global);
                }
            } dwb;

            size_t total_win_weight_floats = 0;
            std::vector<size_t> win_weight_offsets(windows.size(), 0);
            for (size_t m = 0; m < windows.size(); ++m) {
                win_weight_offsets[m] = total_win_weight_floats;
                total_win_weight_floats += static_cast<size_t>(windows[m].valid_len());
            }
            std::vector<float> h_win_weights_flat(total_win_weight_floats, 1.0f);
            for (size_t m = 0; m < windows.size(); ++m) {
                std::memcpy(h_win_weights_flat.data() + win_weight_offsets[m],
                            windows[m].weights.data(),
                            static_cast<size_t>(windows[m].valid_len()) * sizeof(float));
            }

            auto alloc_dev_f32 = [](float** ptr, size_t bytes) -> bool {
                return hipMalloc(ptr, std::max<size_t>(bytes, 256ULL)) == hipSuccess && (*ptr != nullptr);
            };
            hipStream_t win_stream = model.compute_stream();
            if (!win_stream) win_stream = gpu_backend_compute_stream();

            bool dev_alloc_ok =
                alloc_dev_f32(&dwb.d_x_global, video_bytes) &&
                alloc_dev_f32(&dwb.d_v_accum, video_bytes) &&
                alloc_dev_f32(&dwb.d_v_hist1, video_bytes) &&
                alloc_dev_f32(&dwb.d_v_hist2, video_bytes) &&
                alloc_dev_f32(&dwb.d_win_vx, max_win_v_bytes) &&
                alloc_dev_f32(&dwb.d_noise_init, video_bytes) &&
                alloc_dev_f32(&dwb.d_inv_w_sum, static_cast<size_t>(vt) * sizeof(float)) &&
                alloc_dev_f32(&dwb.d_win_weights_flat, total_win_weight_floats * sizeof(float)) &&
                (hipMalloc(&dwb.d_nan_flag, sizeof(uint32_t)) == hipSuccess && dwb.d_nan_flag != nullptr);
            if (dev_alloc_ok && use_cfg) {
                dev_alloc_ok =
                    alloc_dev_f32(&dwb.d_win_v_cond, max_win_v_bytes) &&
                    alloc_dev_f32(&dwb.d_win_v_guided, max_win_v_bytes);
            }
            if (dev_alloc_ok && need_z_up_dev) {
                dev_alloc_ok =
                    alloc_dev_f32(&dwb.d_z_up_global, video_bytes) &&
                    (!lo.cube_sparse_v2 || alloc_dev_f32(&dwb.d_z_up_win, max_win_v_bytes));
            }
            if (!dev_alloc_ok) {
                if (err) *err = "Windowed Stage B2: failed to allocate device-resident 4xF32 buffers";
                dit_residency->release_all();
                return false;
            }

            // One-time H2D upload of noise, z_up, and window weights + GPU state init (0 per-step host ping-pong).
            PinnedStagingBuffer win_io;
            if (!win_io.init(std::min<size_t>(PinnedStagingBuffer::kDefaultChunkBytes,
                                              std::max<size_t>(max_win_v_bytes, 4ULL << 20)))) {
                if (err) *err = "Windowed Stage B2: failed to init PinnedStagingBuffer";
                dit_residency->release_all();
                return false;
            }
            bool init_ok =
                win_io.h2d(dwb.d_noise_init, v_noise.data(), video_bytes, win_stream) &&
                win_io.h2d(dwb.d_inv_w_sum, inv_w_sum_f32.data(), static_cast<size_t>(vt) * sizeof(float), win_stream) &&
                win_io.h2d(dwb.d_win_weights_flat, h_win_weights_flat.data(), total_win_weight_floats * sizeof(float), win_stream) &&
                (!need_z_up_dev || win_io.h2d(dwb.d_z_up_global, ctx.video_init, video_bytes, win_stream)) &&
                (hipMemsetAsync(dwb.d_v_accum, 0, video_bytes, win_stream) == hipSuccess) &&
                (hipMemsetAsync(dwb.d_v_hist1, 0, video_bytes, win_stream) == hipSuccess) &&
                (hipMemsetAsync(dwb.d_v_hist2, 0, video_bytes, win_stream) == hipSuccess) &&
                (hipMemsetAsync(dwb.d_nan_flag, 0, sizeof(uint32_t), win_stream) == hipSuccess);
            if (!init_ok) {
                if (err) *err = "Windowed Stage B2: failed to initialize device-resident 4xF32 state";
                dit_residency->release_all();
                return false;
            }
            const float sigma_v0 = b2_win_sched.sigmas_v.front();
            launch_init_euler_state_f64acc(
                dwb.d_noise_init,
                (partial_denoise && need_z_up_dev) ? dwb.d_z_up_global : nullptr,
                dwb.d_x_global,
                ctx.video_numel,
                sigma_v0,
                partial_denoise && (ctx.video_init != nullptr),
                win_stream);
            (void)hipStreamSynchronize(win_stream);
            (void)hipFree(dwb.d_noise_init);
            dwb.d_noise_init = nullptr;

            const std::vector<float>* cn_latent_full = nullptr;
            int32_t cn_c_full = 0;
            if (cn_enabled_this_pass) {
                if (ctx.cond->has_stage2_control_latent && !ctx.cond->stage2_control_latent.empty()) {
                    cn_latent_full = &ctx.cond->stage2_control_latent;
                    cn_c_full = static_cast<int32_t>(ctx.cond->stage2_control_latent_shape[1]);
                } else if (ctx.cond->has_control_latent && !ctx.cond->control_latent.empty()) {
                    cn_latent_full = &ctx.cond->control_latent;
                    cn_c_full = static_cast<int32_t>(ctx.cond->control_latent_shape[1]);
                }
            }

            int32_t active_win_vt = -1;
            int32_t active_win_at = -1;
            H3CondPackage active_win_cond_pkg{};
            H3CondPackage active_win_uncond_pkg{};
            std::vector<float> win_vx(max_win_v_numel, 0.0f);
            std::vector<float> win_ax;
            std::vector<float> win_vv_cond(max_win_v_numel, 0.0f);
            std::vector<float> win_vv_uncond(use_cfg ? max_win_v_numel : 0, 0.0f);
            std::vector<float> win_cn;

            ok = true;
            for (const auto& sp : b2_win_sched.steps) {
                if (sp.step < 0 || sp.step >= static_cast<int32_t>(t_sched.step_maps.size())) {
                    if (err) *err = "Windowed Stage B2 step index out of range";
                    ok = false;
                    break;
                }
                H3StepContext sctx{};
                sctx.step = sp.step;
                sctx.total_steps = sp.total_steps;
                sctx.use_spark = sp.use_spark;
                sctx.spark_topk = sp.spark_topk;
                sctx.lock_audio = true;
                sctx.reuse_kv = false;
                sctx.tmap = t_sched.step_maps[static_cast<size_t>(sp.step)];

                // Ping-pong window traversal across steps halves session re-inits when tail window is shorter.
                const bool reverse_order = ((sp.step & 1) == 1);
                for (size_t wi_ord = 0; wi_ord < windows.size(); ++wi_ord) {
                    const size_t m = reverse_order ? (windows.size() - 1 - wi_ord) : wi_ord;
                    const auto& w = windows[m];
                    const int32_t w_vt = w.valid_len();
                    const int32_t w_at = win_audio_slices[m].a_len;
                    const int32_t w_as = win_audio_slices[m].a_start;
                    const size_t w_v_numel = static_cast<size_t>(vc) * static_cast<size_t>(w_vt) * hw;
                    const size_t w_a_numel = (w_at > 0) ? (static_cast<size_t>(ac) * static_cast<size_t>(as) * static_cast<size_t>(w_at)) : 0;

                    if (w_vt != active_win_vt || w_at != active_win_at) {
                        H3MultimodalPackedLayout w_cond_layout{}, w_uncond_layout{};
                        const std::array<int64_t, 5> w_v_shape{1, vc, w_vt, lh, lw};
                        const std::array<int64_t, 4> w_a_shape{1, ac, as, w_at};
                        if (!build_h3_multimodal_packed_layout(
                                ctx.cond->text_tokens, active_kfs, refs, w_at, {w_vt, lh, lw},
                                w_cond_layout, lcfg, err)) {
                            ok = false;
                            break;
                        }
                        build_in_memory_cond_package(
                            ctx.cond->text_tokens, ctx.cond->text_dim,
                            ctx.cond->text_embed_bf16.data(), ctx.cond->text_token_tags.data(),
                            w_v_shape, w_v_numel, w_a_shape, w_a_numel,
                            &mm, active_kfs, w_cond_layout, run_cfg.spark_topk, ctx.seed,
                            active_win_cond_pkg);
                        if (use_cfg) {
                            if (!build_h3_multimodal_packed_layout(
                                    ctx.cond->neg_text_tokens, {}, {}, w_at, {w_vt, lh, lw},
                                    w_uncond_layout, lcfg, err)) {
                                ok = false;
                                break;
                            }
                            build_in_memory_cond_package(
                                ctx.cond->neg_text_tokens, ctx.cond->neg_text_dim,
                                ctx.cond->neg_text_embed_bf16.data(), ctx.cond->neg_text_token_tags.data(),
                                w_v_shape, w_v_numel, w_a_shape, w_a_numel,
                                nullptr, {}, w_uncond_layout, run_cfg.spark_topk, ctx.seed,
                                active_win_uncond_pkg);
                        }
                        H3ModelLoadOptions lo_win = lo;
                        lo_win.max_seq_len_hint = use_cfg
                            ? std::max(active_win_cond_pkg.seq_len, active_win_uncond_pkg.seq_len)
                            : active_win_cond_pkg.seq_len;
                        lo_win.attn_temp_scale = 1.0f; // Inside <=211f golden RoPE training domain
                        if (!model.init_session(lo_win, active_win_cond_pkg, t_sched, err) ||
                            (use_cfg && !model.init_uncond_branch(active_win_uncond_pkg, err))) {
                            ok = false;
                            break;
                        }
                        win_stream = model.compute_stream();
                        active_win_vt = w_vt;
                        active_win_at = w_at;
                    }

                    // Inject per-window Stage C z_up 3D Laplacian brick priority on device when Cube-Sparse 2.0 is active.
                    if (lo.cube_sparse_v2 && dwb.d_z_up_global != nullptr && dwb.d_z_up_win != nullptr) {
                        r9700::kernels::launch_window_slice_copy_fp32(
                            dwb.d_z_up_global, dwb.d_z_up_win,
                            vc, vt, w.t_start, w_vt, static_cast<int64_t>(hw), win_stream);
                        if (!model.set_video_brick_priority_from_device_latent(
                                dwb.d_z_up_win, vc, w_vt, lh, lw, 0.15f, err)) {
                            ok = false;
                            break;
                        }
                    }

                    if (cn_enabled_this_pass && cn_latent_full != nullptr && cn_c_full > 0) {
                        if (!cn_loaded_for_win) {
                            const std::string cn_path = resolve_controlnet_file(paths.models_dir, plan.request.controlnet_path);
                            const size_t hidden_sz = static_cast<size_t>(
                                model.config().hidden_size > 0 ? model.config().hidden_size : 5376);
                            const size_t n_vid_tokens_w =
                                static_cast<size_t>(w_vt) *
                                static_cast<size_t>((lh + 1) / 2) *
                                static_cast<size_t>((lw + 1) / 2);
                            const size_t max_branch_seq_w = static_cast<size_t>(std::max<int32_t>(
                                0, use_cfg ? std::max(model.seq_len(), model.uncond_seq_len()) : model.seq_len()));
                            const size_t expected_branch_vram_w =
                                n_vid_tokens_w * 196ULL * sizeof(float) +
                                max_branch_seq_w * hidden_sz * sizeof(__hip_bfloat16) * (use_cfg ? 2ULL : 1ULL) +
                                (256ULL << 20);
                            cn_guard.active = true;
                            if (!ctrl.load_and_precompute_adaln(
                                    cn_path, eff_cn_strength, t_sched, *pass_cn_active_steps,
                                    model.t_emb_all_dev(), model.unique_t_count(),
                                    model.blas_context(), model.compute_stream(), err,
                                    /*rot_dim=*/96, /*norm_eps=*/1e-6f, /*qk_norm_eps=*/1e-6f,
                                    /*force_streaming_slots=*/true, expected_branch_vram_w)) {
                                ok = false;
                                break;
                            }
                            model.attach_controlnet(&ctrl);
                            cn_loaded_for_win = true;
                        }
                        win_cn.resize(static_cast<size_t>(cn_c_full) * static_cast<size_t>(w_vt) * hw);
                        for (int32_t c = 0; c < cn_c_full; ++c) {
                            const float* src = cn_latent_full->data() +
                                (static_cast<size_t>(c) * static_cast<size_t>(vt) + static_cast<size_t>(w.t_start)) * hw;
                            float* dst = win_cn.data() + static_cast<size_t>(c) * static_cast<size_t>(w_vt) * hw;
                            std::memcpy(dst, src, static_cast<size_t>(w_vt) * hw * sizeof(float));
                        }
                        const uint64_t cn_gen0 = ctrl.arena_generation();
                        if (!ctrl.init_control_embed(
                                model.blas_context(), win_cn.data(), cn_c_full, w_vt, lh, lw,
                                model.compute_stream(), err) ||
                            !ctrl.init_branch(
                                false, model.seq_len(), active_win_cond_pkg.segments,
                                model.cond_mod_segment_count(), nullptr, nullptr, 0, 0, 0, 0,
                                model.compute_stream(), err) ||
                            (use_cfg && !ctrl.init_branch(
                                true, model.uncond_seq_len(), active_win_uncond_pkg.segments,
                                model.uncond_mod_segment_count(), nullptr, nullptr, 0, 0, 0, 0,
                                model.compute_stream(), err))) {
                            ok = false;
                            break;
                        }
                        if (ctrl.arena_generation() != cn_gen0) {
                            model.release_controlnet_graphs();
                        }
                    }

                    // Device-side slice: d_x_global [vc, vt, lh, lw] -> d_win_vx [vc, w_vt, lh, lw]
                    r9700::kernels::launch_window_slice_copy_fp32(
                        dwb.d_x_global, dwb.d_win_vx,
                        vc, vt, w.t_start, w_vt, static_cast<int64_t>(hw), win_stream);
                    if (!win_io.d2h(win_vx.data(), dwb.d_win_vx, w_v_numel * sizeof(float), win_stream)) {
                        if (err) *err = "Windowed Stage B2: failed to stage window input slice";
                        ok = false;
                        break;
                    }
                    // Slice locked audio [ac, as, at] -> win_ax [ac, as, w_at]
                    win_ax.resize(w_a_numel);
                    if (w_a_numel > 0 && ctx.audio_init != nullptr) {
                        const int32_t n_ch_stereo = ac * as;
                        for (int32_t cs = 0; cs < n_ch_stereo; ++cs) {
                            const float* src = ctx.audio_init +
                                static_cast<size_t>(cs) * static_cast<size_t>(at) + static_cast<size_t>(w_as);
                            float* dst = win_ax.data() + static_cast<size_t>(cs) * static_cast<size_t>(w_at);
                            std::memcpy(dst, src, static_cast<size_t>(w_at) * sizeof(float));
                        }
                    }

                    const float* d_win_v_out = nullptr;
                    if (sp.need_uncond_pass) {
                        if (!model.run_step(sctx, win_vx.data(), w_a_numel > 0 ? win_ax.data() : nullptr,
                                            win_vv_cond.data(), nullptr, err)) {
                            ok = false;
                            break;
                        }
                        ++out_res.cond_evals;
                        ++out_res.model_evals;
                        if (hipMemcpyAsync(dwb.d_win_v_cond, model.last_video_out_device(),
                                           w_v_numel * sizeof(float), hipMemcpyDeviceToDevice, win_stream) != hipSuccess) {
                            if (err) *err = "Windowed Stage B2: D2D copy cond velocity failed";
                            ok = false;
                            break;
                        }
                        if (!model.run_step_branch(sctx, true, win_vx.data(), w_a_numel > 0 ? win_ax.data() : nullptr,
                                                   win_vv_uncond.data(), nullptr, err)) {
                            ok = false;
                            break;
                        }
                        ++out_res.uncond_evals;
                        ++out_res.model_evals;
                        // Compute CFG-guided velocity on device in FP64 accumulation: 0 + 1.0 * (v_u + cfg*(v_c - v_u))
                        if (hipMemsetAsync(dwb.d_win_v_guided, 0, w_v_numel * sizeof(float), win_stream) != hipSuccess) {
                            if (err) *err = "Windowed Stage B2: hipMemsetAsync d_win_v_guided failed";
                            ok = false;
                            break;
                        }
                        launch_cfg_euler_step_f64acc(
                            dwb.d_win_v_guided, nullptr,
                            dwb.d_win_v_cond, model.last_video_out_device(),
                            w_v_numel, run_cfg.cfg_scale, 0.0f, 1.0f,
                            dwb.d_nan_flag, win_stream);
                        d_win_v_out = dwb.d_win_v_guided;
                    } else {
                        if (!model.run_step(sctx, win_vx.data(), w_a_numel > 0 ? win_ax.data() : nullptr,
                                            win_vv_cond.data(), nullptr, err)) {
                            ok = false;
                            break;
                        }
                        ++out_res.cond_evals;
                        ++out_res.model_evals;
                        d_win_v_out = model.last_video_out_device();
                    }

                    // Device-side Raised-Cosine weighted accumulation directly into d_v_accum (0 host blend).
                    r9700::kernels::launch_window_weighted_accum_fp32(
                        d_win_v_out,
                        dwb.d_win_weights_flat + win_weight_offsets[m],
                        dwb.d_v_accum,
                        vc, vt, w.t_start, w_vt, static_cast<int64_t>(hw),
                        /*zero_first=*/(wi_ord == 0),
                        win_stream);
                    if (telem) telem->record_peak(1, false);
                }
                if (!ok) break;

                // Device-side partition-of-unity normalization & global 4xF32 ODE step.
                r9700::kernels::launch_window_normalize_fp32(
                    dwb.d_v_accum, dwb.d_inv_w_sum, vc, vt, static_cast<int64_t>(hw), win_stream);

                if (run_cfg.use_unipc) {
                    const auto& uc = b2_win_sched.unipc_sched.steps[static_cast<size_t>(sp.step)].video;
                    if (uc.reset_history && sp.step > 0) {
                        if (hipMemsetAsync(dwb.d_v_hist1, 0, video_bytes, win_stream) != hipSuccess ||
                            hipMemsetAsync(dwb.d_v_hist2, 0, video_bytes, win_stream) != hipSuccess) {
                            if (err) *err = "Windowed Stage B2: hipMemsetAsync resetting UniPC history failed";
                            ok = false;
                            break;
                        }
                    }
                    launch_cfg_unipc_step_f64acc(
                        dwb.d_x_global, nullptr, dwb.d_v_accum, nullptr,
                        dwb.d_v_hist1, dwb.d_v_hist2,
                        ctx.video_numel, vc, static_cast<int32_t>(hw),
                        1.0f,
                        static_cast<double>(uc.c0), static_cast<double>(uc.c1), static_cast<double>(uc.c2),
                        static_cast<double>(uc.dt_euler),
                        /*update_history=*/true,
                        run_cfg.tvd_beta,
                        nullptr, 0, 0,
                        dwb.d_nan_flag, win_stream);
                } else if (run_cfg.use_abm32) {
                    const auto& ac_step = b2_win_sched.abm32_sched.steps[static_cast<size_t>(sp.step)].video;
                    if (ac_step.reset_history && sp.step > 0) {
                        if (hipMemsetAsync(dwb.d_v_hist1, 0, video_bytes, win_stream) != hipSuccess ||
                            hipMemsetAsync(dwb.d_v_hist2, 0, video_bytes, win_stream) != hipSuccess) {
                            if (err) *err = "Windowed Stage B2: hipMemsetAsync resetting ABM32 history failed";
                            ok = false;
                            break;
                        }
                    }
                    launch_cfg_abm32_pec_step_f64acc(
                        dwb.d_x_global, nullptr, dwb.d_v_accum, nullptr,
                        dwb.d_v_hist1, dwb.d_v_hist2,
                        ctx.video_numel, 1.0f,
                        static_cast<double>(ac_step.c0), static_cast<double>(ac_step.c1), static_cast<double>(ac_step.c2),
                        static_cast<double>(ac_step.dt_euler),
                        /*update_history=*/true,
                        nullptr, 0, 0,
                        dwb.d_nan_flag, win_stream);
                } else {
                    launch_cfg_euler_step_f64acc(
                        dwb.d_x_global, nullptr, dwb.d_v_accum, nullptr,
                        ctx.video_numel, 1.0f,
                        sp.sigma_v, sp.sigma_v_next,
                        dwb.d_nan_flag, win_stream);
                }
            }
            if (ok) {
                uint32_t nan_flag_host = 0;
                if (hipMemcpyAsync(&nan_flag_host, dwb.d_nan_flag, sizeof(uint32_t), hipMemcpyDeviceToHost, win_stream) != hipSuccess ||
                    hipStreamSynchronize(win_stream) != hipSuccess) {
                    if (err) *err = "Windowed Stage B2: failed syncing final 4xF32 state";
                    ok = false;
                } else if (nan_flag_host != 0u) {
                    if (err) *err = "Windowed Stage B2: non-finite velocity/state detected on GPU";
                    ok = false;
                } else if (!win_io.d2h(out_res.video_latent.data(), dwb.d_x_global, video_bytes, win_stream)) {
                    if (err) *err = "Windowed Stage B2: final D2H readout of d_x_global failed";
                    ok = false;
                }
            }
        } else if (extend_ctx && extend_ctx->active && extend_ctx->vid_shape[1] > 0 && extend_ctx->vid_shape[1] < vt) {
            // Route B Three-in-One Anti-Burn continuation loop:
            // (1) PrefixStream soft noise anchor (sigma_pre in [0.035, 0.050])
            // (2) Segment-local temporal RoPE [0, vt) (already built into cond_pkg)
            // (3) Cosine-squared overlap blend performed downstream in stitch/decode
            const int32_t vc = static_cast<int32_t>(ctx.video_shape[1]);
            const int32_t k_vid = extend_ctx->vid_shape[1];
            const int32_t ac = (at > 0) ? static_cast<int32_t>(ctx.audio_shape[1]) : 0;
            const int32_t as = (at > 0) ? static_cast<int32_t>(ctx.audio_shape[2]) : 0;
            const int32_t k_aud = (at > 0 && extend_ctx->aud_shape[2] > 0)
                ? std::min(at, extend_ctx->aud_shape[2])
                : 0;
            const bool need_ds = (lh != extend_ctx->vid_shape[2] || lw != extend_ctx->vid_shape[3]);
            std::vector<float> ds_vid_prefix;
            const float* vid_anc_ptr = extend_ctx->vid_prefix.data();
            if (need_ds) {
                ds_vid_prefix = downsample_video_prefix_2x_f32(
                    extend_ctx->vid_prefix.data(), vc, k_vid,
                    extend_ctx->vid_shape[2], extend_ctx->vid_shape[3], lh, lw);
                vid_anc_ptr = ds_vid_prefix.data();
            }
            const size_t vid_pre_elems = static_cast<size_t>(vc) * k_vid * lh * lw;
            const size_t aud_pre_elems = (k_aud > 0) ? (static_cast<size_t>(ac) * as * k_aud) : 0ULL;
            std::vector<float> v_eps_pre, a_eps_pre;
            generate_deterministic_prefix_noise(
                ctx.seed, extend_ctx->anti_burn.prefix_noise_seed_offset, vid_pre_elems, v_eps_pre);
            if (aud_pre_elems > 0) {
                generate_deterministic_prefix_noise(
                    ctx.seed, extend_ctx->anti_burn.prefix_noise_seed_offset + 1009LL, aud_pre_elems, a_eps_pre);
            }

            H3DualPassScheduleTable ext_sched{};
            if (!H3DualPassScheduler::build_schedule(run_cfg, ext_sched, err)) {
                dit_residency->release_all();
                return false;
            }
            std::vector<float> video_x(ctx.video_numel, 0.0f);
            std::vector<float> audio_x(ctx.audio_numel, 0.0f);
            const bool partial_denoise = (run_cfg.denoise < 0.9999f);
            if (partial_denoise && ctx.video_init != nullptr) {
                const double sv0 = static_cast<double>(ext_sched.sigmas_v.front());
                const double omv = 1.0 - sv0;
                for (size_t i = 0; i < ctx.video_numel; ++i) {
                    video_x[i] = static_cast<float>(sv0 * v_noise[i] + omv * ctx.video_init[i]);
                }
            } else {
                std::memcpy(video_x.data(), v_noise.data(), ctx.video_numel * sizeof(float));
            }
            if (ctx.audio_numel > 0) {
                if (run_cfg.lock_audio && ctx.audio_init != nullptr) {
                    std::memcpy(audio_x.data(), ctx.audio_init, ctx.audio_numel * sizeof(float));
                } else if (partial_denoise && ctx.audio_init != nullptr) {
                    const double sa0 = static_cast<double>(ext_sched.sigmas_a.front());
                    const double oma = 1.0 - sa0;
                    for (size_t i = 0; i < ctx.audio_numel; ++i) {
                        audio_x[i] = static_cast<float>(sa0 * a_noise[i] + oma * ctx.audio_init[i]);
                    }
                } else {
                    std::memcpy(audio_x.data(), a_noise.data(), ctx.audio_numel * sizeof(float));
                }
            }

            // PrefixStream soft anchor: add micro-noise sigma_pre in [0.035, 0.050] to clean
            // predecessor latents so multi-segment continuation avoids high-frequency contrast burn,
            // then inject along the exact Flow Matching trajectory (1 - sigma)*z_anc_soft + sigma*eps
            // so prefix tokens share the exact noise level expected by DiT AdaLN at every step.
            const float sigma_pre = std::clamp(
                extend_ctx->anti_burn.sigma_prefix,
                AntiBurnConfig::kMinSigmaPrefix,
                AntiBurnConfig::kMaxSigmaPrefix);
            std::vector<float> vid_anc_soft(vid_pre_elems, 0.0f);
            for (size_t i = 0; i < vid_pre_elems; ++i) {
                vid_anc_soft[i] = (1.0f - sigma_pre) * vid_anc_ptr[i] + sigma_pre * v_eps_pre[i];
            }
            std::vector<float> aud_anc_soft(aud_pre_elems, 0.0f);
            if (!run_cfg.lock_audio && k_aud > 0 && aud_pre_elems > 0) {
                for (size_t i = 0; i < aud_pre_elems; ++i) {
                    aud_anc_soft[i] = (1.0f - sigma_pre) * extend_ctx->aud_prefix[i] + sigma_pre * a_eps_pre[i];
                }
            }
            auto inject_prefix_on_trajectory = [](float* z_full,
                                                  const float* z_anc_soft,
                                                  const float* z_noise_full,
                                                  int32_t channels,
                                                  int32_t total_t,
                                                  int32_t k_pre,
                                                  int32_t sp_elems,
                                                  float sigma_cur) {
                const float s = std::clamp(sigma_cur, 0.0f, 1.0f);
                const float om = 1.0f - s;
                const size_t full_c = static_cast<size_t>(total_t) * static_cast<size_t>(sp_elems);
                const size_t pre_c = static_cast<size_t>(k_pre) * static_cast<size_t>(sp_elems);
                for (int32_t c = 0; c < channels; ++c) {
                    float* dst = z_full + static_cast<size_t>(c) * full_c;
                    const float* nsrc = z_noise_full + static_cast<size_t>(c) * full_c;
                    const float* asrc = z_anc_soft + static_cast<size_t>(c) * pre_c;
                    for (size_t idx = 0; idx < pre_c; ++idx) {
                        dst[idx] = om * asrc[idx] + s * nsrc[idx];
                    }
                }
            };
            inject_prefix_on_trajectory(
                video_x.data(), vid_anc_soft.data(), v_noise.data(),
                vc, vt, k_vid, lh * lw, ext_sched.sigmas_v.front());
            if (!run_cfg.lock_audio && k_aud > 0 && aud_pre_elems > 0) {
                inject_prefix_on_trajectory(
                    audio_x.data(), aud_anc_soft.data(), a_noise.data(),
                    ac * as, at, k_aud, 1, ext_sched.sigmas_a.front());
            }
            std::fprintf(stderr,
                         "[ROUTE-B-EXTEND] Stage=%s K_lat=%d/%d K_aud=%d/%d sigma_pre=%.3f steps=%d (local RoPE [0,%d))\n",
                         ctx.stage_code.c_str(), k_vid, vt, k_aud, at,
                         extend_ctx->anti_burn.sigma_prefix, run_cfg.steps, vt);

            std::vector<float> vv_cond(ctx.video_numel, 0.0f), vv_uncond;
            std::vector<float> va_cond(ctx.audio_numel, 0.0f), va_uncond;
            const bool need_hist = (run_cfg.use_unipc || run_cfg.use_abm32);
            std::vector<float> v_h1(need_hist ? ctx.video_numel : 0, 0.0f);
            std::vector<float> v_h2(need_hist ? ctx.video_numel : 0, 0.0f);
            std::vector<float> a_h1((need_hist && !run_cfg.lock_audio) ? ctx.audio_numel : 0, 0.0f);
            std::vector<float> a_h2((need_hist && !run_cfg.lock_audio) ? ctx.audio_numel : 0, 0.0f);

            ok = true;
            for (const auto& sp : ext_sched.steps) {
                if (!ok) break;
                if (sp.step < 0 || sp.step >= static_cast<int32_t>(t_sched.step_maps.size())) {
                    if (err) *err = "Route B extend step index out of range";
                    ok = false;
                    break;
                }
                H3StepContext sctx{};
                sctx.step = sp.step;
                sctx.total_steps = run_cfg.steps;
                sctx.use_spark = sp.use_spark;
                sctx.spark_topk = (sp.step < static_cast<int32_t>(run_cfg.spark_topk_per_step.size()))
                    ? run_cfg.spark_topk_per_step[static_cast<size_t>(sp.step)]
                    : run_cfg.spark_topk;
                sctx.lock_audio = run_cfg.lock_audio;
                sctx.reuse_kv = false;
                sctx.tmap = t_sched.step_maps[static_cast<size_t>(sp.step)];

                float* ax_ptr = ctx.audio_numel > 0 ? audio_x.data() : nullptr;
                float* vac_ptr = (!run_cfg.lock_audio && ctx.audio_numel > 0) ? va_cond.data() : nullptr;
                if (!model.run_step_branch(sctx, false, video_x.data(), ax_ptr, vv_cond.data(), vac_ptr, err)) {
                    ok = false;
                    break;
                }
                ++out_res.cond_evals;
                ++out_res.model_evals;
                if (sp.need_uncond_pass) {
                    vv_uncond.resize(ctx.video_numel);
                    if (vac_ptr) va_uncond.resize(ctx.audio_numel);
                    if (!model.run_step_branch(sctx, true, video_x.data(), ax_ptr,
                                               vv_uncond.data(), vac_ptr ? va_uncond.data() : nullptr, err)) {
                        ok = false;
                        break;
                    }
                    ++out_res.uncond_evals;
                    ++out_res.model_evals;
                    const float cfg_s = run_cfg.cfg_scale;
                    for (size_t i = 0; i < ctx.video_numel; ++i) {
                        vv_cond[i] = vv_uncond[i] + cfg_s * (vv_cond[i] - vv_uncond[i]);
                    }
                    if (vac_ptr) {
                        for (size_t i = 0; i < ctx.audio_numel; ++i) {
                            va_cond[i] = va_uncond[i] + cfg_s * (va_cond[i] - va_uncond[i]);
                        }
                    }
                }
                if (run_cfg.use_unipc) {
                    const auto& ucv = ext_sched.unipc_sched.steps[static_cast<size_t>(sp.step)].video;
                    if (ucv.reset_history && sp.step > 0) { std::fill(v_h1.begin(), v_h1.end(), 0.0f); std::fill(v_h2.begin(), v_h2.end(), 0.0f); }
                    unipc_step_host(video_x.data(), vv_cond.data(), v_h1.data(), v_h2.data(), ctx.video_numel, ucv, nullptr, true);
                    if (vac_ptr) {
                        const auto& uca = ext_sched.unipc_sched.steps[static_cast<size_t>(sp.step)].audio;
                        if (uca.reset_history && sp.step > 0) { std::fill(a_h1.begin(), a_h1.end(), 0.0f); std::fill(a_h2.begin(), a_h2.end(), 0.0f); }
                        unipc_step_host(audio_x.data(), va_cond.data(), a_h1.data(), a_h2.data(), ctx.audio_numel, uca, nullptr, true);
                    }
                } else if (run_cfg.use_abm32) {
                    const auto& acv = ext_sched.abm32_sched.steps[static_cast<size_t>(sp.step)].video;
                    if (acv.reset_history && sp.step > 0) { std::fill(v_h1.begin(), v_h1.end(), 0.0f); std::fill(v_h2.begin(), v_h2.end(), 0.0f); }
                    abm32_step_host(video_x.data(), vv_cond.data(), v_h1.data(), v_h2.data(), ctx.video_numel, acv, nullptr);
                    if (vac_ptr) {
                        const auto& aca = ext_sched.abm32_sched.steps[static_cast<size_t>(sp.step)].audio;
                        if (aca.reset_history && sp.step > 0) { std::fill(a_h1.begin(), a_h1.end(), 0.0f); std::fill(a_h2.begin(), a_h2.end(), 0.0f); }
                        abm32_step_host(audio_x.data(), va_cond.data(), a_h1.data(), a_h2.data(), ctx.audio_numel, aca, nullptr);
                    }
                } else {
                    euler_step_av(video_x.data(), vv_cond.data(), ctx.video_numel,
                                  sp.sigma_v, sp.sigma_v_next,
                                  ax_ptr, vac_ptr, ctx.audio_numel,
                                  sp.sigma_a, sp.sigma_a_next, run_cfg.lock_audio);
                }
                // Keep prefix anchored on the exact Flow Matching trajectory for all intermediate steps;
                // on the final step (sigma_next <= 1e-6), preserve the DiT's continuous denoised prefix
                // so multi-segment cosine-squared crossfade blends seamlessly without a t=K-1->K cliff.
                if (sp.sigma_v_next > 1e-6f) {
                    inject_prefix_on_trajectory(
                        video_x.data(), vid_anc_soft.data(), v_noise.data(),
                        vc, vt, k_vid, lh * lw, sp.sigma_v_next);
                }
                if (ok && !run_cfg.lock_audio && k_aud > 0 && aud_pre_elems > 0 && sp.sigma_a_next > 1e-6f) {
                    inject_prefix_on_trajectory(
                        audio_x.data(), aud_anc_soft.data(), a_noise.data(),
                        ac * as, at, k_aud, 1, sp.sigma_a_next);
                }
            }
            if (ok) {
                out_res.video_latent = std::move(video_x);
                out_res.audio_latent = std::move(audio_x);
            }
        } else {
            ok = model.sample_mode_runtime(
                run_cfg, t_sched, v_noise.data(), ctx.video_init, out_res.video_latent.data(),
                a_noise.data(), ctx.audio_init, out_res.audio_latent.data(),
                ctx.reinject_engine, &out_res.model_evals, &out_res.cond_evals, &out_res.uncond_evals, err);
        }
        if (ok && ctx.video_numel > 0) {
            const bool next_is_stage_c = (ctx.pass_index == 1 && plan.is_twopass && plan.validated.twopass_plan.has_value());
            const bool next_is_stage_d = (!next_is_stage_c && plan.request.decode_enabled);
            if (next_is_stage_c || next_is_stage_d) {
                VmmPool& pool = gpu_backend_vmm_pool();
                hipStream_t rs = gpu_backend_compute_stream();
                const size_t cur_bytes = ctx.video_numel * sizeof(float);
                if (next_is_stage_c) {
                    const auto& sh2 = plan.validated.twopass_plan->stage2_video_latent_shape;
                    const size_t b2_numel = static_cast<size_t>(std::max<int64_t>(1, sh2[0])) *
                                            static_cast<size_t>(std::max<int64_t>(1, sh2[1])) *
                                            static_cast<size_t>(std::max<int64_t>(1, sh2[2])) *
                                            static_cast<size_t>(std::max<int64_t>(1, sh2[3])) *
                                            static_cast<size_t>(std::max<int64_t>(1, sh2[4]));
                    if (rs && relay_slots->ensure_slots(pool, cur_bytes, b2_numel * sizeof(float), nullptr) &&
                        pinned_h2d_once(relay_slots->d_slot0, out_res.video_latent.data(), cur_bytes, rs)) {
                        out_res.d_video_latent = relay_slots->d_slot0;
                        out_res.device_relay_valid = true;
                    }
                } else if (next_is_stage_d) {
                    if (rs && relay_slots->ensure_slots(pool, cur_bytes, 0ULL, nullptr) &&
                        pinned_h2d_once(relay_slots->d_slot0, out_res.video_latent.data(), cur_bytes, rs)) {
                        out_res.d_video_latent = relay_slots->d_slot0;
                        out_res.device_relay_valid = true;
                    }
                }
            }
        }
        if (telem) telem->record_peak(1, false);
        if (cn_guard.active) {
            model.detach_controlnet();
            ctrl.release();
            cn_guard.active = false;
        }
        const bool keep_dit_weights =
            ok && ((ctx.pass_index == 1 && plan.is_twopass) || dit_residency->persist_across_jobs());
        if (keep_dit_weights) {
            model.release_session();
            (void)sync_persistent_streams();
            (void)hipDeviceSynchronize();
            (void)hipDeviceGraphMemTrim(0);
            const uint64_t used_now = gpu_backend_read_vram_bytes();
            const uint64_t base_now = gpu_backend_vram_base_bytes();
            const uint64_t actual_above_base = (used_now > base_now) ? (used_now - base_now) : 0ULL;
            const uint64_t w_bytes = model.weight_arena_bytes();
            const uint64_t max_expected_retained = w_bytes + (256ULL << 20);
            const uint64_t retained = std::min(std::max(w_bytes, actual_above_base), max_expected_retained);
            dit_residency->sync_retained_to_backend(retained);
            std::fprintf(stderr,
                         "[STAGE-%s-DiT] Persistent weights retained: weight_arena=%llu MiB, retained_baseline=%llu MiB\n",
                         ctx.stage_code.c_str(),
                         static_cast<unsigned long long>(w_bytes >> 20),
                         static_cast<unsigned long long>(retained >> 20));
        } else {
            dit_residency->release_all();
            (void)sync_persistent_streams();
        }
        if (telem) telem->add_pf_delta(1, pf0, gpu_backend_read_pf_count());
        if (!ok) return false;
        if (trace_sink) {
            trace_sink->lora_history.push_back({ctx.pass_index, ctx.stage_code, loras, static_cast<int32_t>(loras.size()), ctx.lora_refolded_from_prev_pass});
            trace_sink->pass_traces.push_back({ctx.pass_index, ctx.stage_code, ctx.width, ctx.height, ctx.frame_count,
                run_cfg.denoise, run_cfg.cfg_scale, run_cfg.lock_audio, out_res.model_evals, out_res.cond_evals,
                out_res.uncond_evals, ctx.video_init != nullptr, ctx.audio_init != nullptr, ctx.reinject_engine != nullptr});
        }
        return true;
    };

    hooks.run_upscaler_3d = [trace_sink, telem, relay_slots](
        const FullModeExecutionPlan& plan, const Upscale3DInvokeContext& ctx, std::vector<float>& out_up, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        const std::string up_path = !ctx.upscaler_path.empty() ? ctx.upscaler_path : paths.upscaler_path;
        upscaler_3d::LatentUpscaler3D up;
        if (!up.load_and_probe(up_path, err)) return false;
        const int32_t B = static_cast<int32_t>(ctx.input_shape[0]), C = static_cast<int32_t>(ctx.input_shape[1]);
        const int32_t T = static_cast<int32_t>(ctx.input_shape[2]), H = static_cast<int32_t>(ctx.input_shape[3]), W = static_cast<int32_t>(ctx.input_shape[4]);
        const int32_t oH = static_cast<int32_t>(ctx.target_shape[3]), oW = static_cast<int32_t>(ctx.target_shape[4]);
        hipStream_t s = gpu_backend_compute_stream();
        if (s == nullptr) {
            if (err) *err = "Persistent compute stream is null in run_upscaler_3d";
            return false;
        }
        const size_t out_numel = static_cast<size_t>(B) * C * T * oH * oW;
        out_up.assign(out_numel, 0.0f);
        VmmPool& pool = gpu_backend_vmm_pool();
        bool ok = false;
        const bool can_d2d = (ctx.use_device_relay && ctx.d_input_video_latent != nullptr &&
                              relay_slots->d_slot1 != nullptr &&
                              relay_slots->slot1_bytes >= out_numel * sizeof(float) &&
                              T <= kLongTakeStageCWindowT);
        if (can_d2d) {
            ok = up.stage_to_vmm(pool, B, T, H, W, oH, oW, s, err) &&
                 up.upscale_device_to_device(ctx.d_input_video_latent, relay_slots->d_slot1, B, T, H, W, oH, oW, s, err) &&
                 pinned_d2h_once(out_up.data(), relay_slots->d_slot1, out_numel * sizeof(float), s) &&
                 sync_persistent_streams();
        } else if (T > kLongTakeStageCWindowT) {
            std::fprintf(stderr,
                         "[STAGE-C-UP3D] Long-take chunked 3D upscale T=%d (>%d) window=%d halo=%d %dx%d->%dx%d\n",
                         T, kLongTakeStageCWindowT, kLongTakeStageCWindowT, kLongTakeStageCHaloT, W, H, oW, oH);
            ok = up.upscale_chunked_host_to_host(
                     pool, ctx.input_video_latent, out_up.data(),
                     B, T, H, W, oH, oW, s,
                     kLongTakeStageCWindowT, kLongTakeStageCHaloT, err) &&
                 sync_persistent_streams();
        } else {
            ok = up.stage_to_vmm(pool, B, T, H, W, oH, oW, s, err) &&
                 up.upscale_host_to_host(ctx.input_video_latent, out_up.data(), B, T, H, W, oH, oW, s, err) &&
                 sync_persistent_streams();
        }
        if (telem) telem->record_peak(2, gpu_backend_retained_vram_bytes() > 0);
        up.release_gpu(nullptr);
        pool.release_stage(VmmReleasePolicy::ReleaseToOs);
        pool.release_warm_slabs();
        if (telem) telem->add_pf_delta(2, pf0, gpu_backend_read_pf_count());
        if (ok && telem && telem->total_card_peak_mib > kMaxStageVramSafeMiB) {
            if (err) {
                *err = "Stage C total card VRAM peak exceeded safe 30 GiB limit: " +
                       std::to_string(telem->total_card_peak_mib) + " MiB";
            }
            return false;
        }
        if (ok && trace_sink) trace_sink->upscaler_invoked = true;
        return ok;
    };

    hooks.run_vae_mux = [trace_sink, telem, dit_residency, relay_slots](
        const FullModeExecutionPlan& plan, const VaeMuxInvokeContext& ctx, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        hipStream_t s = gpu_backend_compute_stream();
        if (s == nullptr) {
            if (err) *err = "Persistent compute stream is null in run_vae_mux";
            return false;
        }
        VmmPool& pool = gpu_backend_vmm_pool();

        // Check VRAM headroom if DiT weights are kept resident (--resident-dit).
        if (dit_residency->persist_across_jobs() && gpu_backend_retained_vram_bytes() > 0) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (9ULL << 30)) {
                std::fprintf(stderr,
                             "[STAGE-D-VAE] Free VRAM (%llu MiB) below 9 GiB headroom with resident DiT; evicting DiT\n",
                             static_cast<unsigned long long>(free_b >> 20));
                dit_residency->release_all();
            }
        }

        // 1) Run MiniMaxAudioVAE BEFORE VideoVAE so stereo PCM is ready before StreamingMp4Muxer opens.
        audio_vae::MiniMaxAudioVAE avae;
        if (!avae.probe_safetensors(paths.audio_vae_path, err)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        const int32_t ab = static_cast<int32_t>(ctx.audio_shape[0]);
        const int32_t ach = static_cast<int32_t>(ctx.audio_shape[2]);
        const int32_t at = static_cast<int32_t>(ctx.audio_shape[3]);
        const int32_t ns = at * avae.schema().hop_length;
        const bool has_audio_stream = (ctx.audio_latent != nullptr && ctx.audio_numel > 0 && at > 0 && ach > 0);
        std::vector<float> pcm(static_cast<size_t>(std::max<int32_t>(2, ach)) * std::max<int32_t>(1, ns), 0.0f);
        if (has_audio_stream) {
            const size_t aw = avae.required_weight_bytes(), aws = avae.required_workspace_bytes(ab, ach, at);
            const size_t ain = ctx.audio_numel * sizeof(float), aout = static_cast<size_t>(ab) * ach * ns * sizeof(float);
            bool aok = pool.allocate_stage(aw + aws + ain + aout + (16ULL << 20), err) != nullptr;
            void *daw = aok ? pool.sub_alloc(aw + 4096, 256) : nullptr, *daws = aok ? pool.sub_alloc(aws + 4096, 256) : nullptr;
            auto *dain = aok ? static_cast<float*>(pool.sub_alloc(ain, 256)) : nullptr, *daout = aok ? static_cast<float*>(pool.sub_alloc(aout, 256)) : nullptr;
            aok = aok && daw && daws && dain && daout && avae.upload_weights(daw, aw + 4096, s, err) &&
                  pinned_h2d_once(dain, ctx.audio_latent, ain, s) &&
                  avae.decode_gpu(dain, daout, ab, ach, at, daws, aws + 4096, s, err) &&
                  pinned_d2h_once(pcm.data(), daout, aout, s) && sync_persistent_streams();
            if (telem) telem->record_peak(3, gpu_backend_retained_vram_bytes() > 0);
            avae.release_device();
            pool.release_stage(VmmReleasePolicy::KeepSlabsWarm);
            if (!aok) {
                if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
                return false;
            }
        }
        if (telem) {
            const uint32_t qa_ch = has_audio_stream ? static_cast<uint32_t>(ach) : 2U;
            const size_t qa_samples = static_cast<size_t>(std::max<int32_t>(1, ns));
            telem->audio_qa = inspect_stereo_audio_f32(
                pcm.data(),
                qa_ch,
                qa_samples,
                static_cast<uint32_t>(avae.schema().sample_rate),
                !has_audio_stream || plan.request.lock_audio);
        }

        // 2) Probe VideoVAE, open StreamingMp4Muxer (double-buffered pinned D2H + ffmpeg pipe2+fork+execv),
        //    and stream GPU u8 chunks directly into ffmpeg while capturing mid-frame QA on-the-fly.
        video_vae::VideoVAE vae;
        if (!vae.load_and_probe(paths.video_vae_dec_path, err)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        const bool is_int8_dec = (vae.config().format == video_vae::VideoVaeWeightFormat::INT8_CONVROT);
        const bool use_rgb24 = ctx.mux_rgb24 || plan.request.mux_rgb24;
        const video_vae::MuxPixelFormat mux_pix_fmt = use_rgb24
            ? video_vae::MuxPixelFormat::Rgb24
            : video_vae::MuxPixelFormat::Yuv420pBt709;
        if (telem) telem->video_vae_dec_is_int8 = is_int8_dec;
        std::fprintf(stderr, "[STAGE-D-VAE] VideoVAE decoder: %s (format=%s, requested_mode=%s, pix_fmt=%s)\n",
                     paths.video_vae_dec_path.c_str(),
                     is_int8_dec ? "INT8_CONVROT" : "FP16",
                     plan.request.video_vae_mode.c_str(),
                     use_rgb24 ? "rgb24" : "yuv420p");

        const int32_t vz_b = static_cast<int32_t>(ctx.video_shape[0]);
        const int32_t vz_c = static_cast<int32_t>(ctx.video_shape[1]);
        const int32_t vz_t = static_cast<int32_t>(ctx.video_shape[2]);
        const int32_t vz_h = static_cast<int32_t>(ctx.video_shape[3]);
        const int32_t vz_w = static_cast<int32_t>(ctx.video_shape[4]);
        const int32_t full_frames = video_vae::compute_decoded_frame_count(
            vz_t, vae.config().patch_size_t, vae.config().clip_length, vae.config().token_drop, 0);
        const int32_t expected_out_frames =
            (ctx.frame_count > 0 && ctx.frame_count < full_frames) ? ctx.frame_count : full_frames;
        const int32_t expected_oh = vz_h * vae.config().patch_size;
        const int32_t expected_ow = vz_w * vae.config().patch_size;

        std::error_code ec;
        if (fs::path(ctx.out_path).has_parent_path()) fs::create_directories(fs::path(ctx.out_path).parent_path(), ec);

        const int32_t mid_f = std::max<int32_t>(0, expected_out_frames / 2);
        bool captured_mid_qa = false;
        video_vae::StreamingChunkHostCallback qa_cb = nullptr;
        if (telem) {
            qa_cb = [telem, mid_f, &captured_mid_qa](
                        const uint8_t* rgb24_chunk, int32_t frame_start, int32_t chunk_frames,
                        int32_t h, int32_t w) {
                if (captured_mid_qa || !rgb24_chunk || chunk_frames <= 0) return;
                if (mid_f >= frame_start && mid_f < frame_start + chunk_frames) {
                    const size_t offset_frames = static_cast<size_t>(mid_f - frame_start);
                    const size_t frame_bytes = static_cast<size_t>(h) * static_cast<size_t>(w) * 3ULL;
                    telem->frame_qa = inspect_frame_rgb_u8(
                        rgb24_chunk + offset_frames * frame_bytes,
                        static_cast<uint32_t>(w),
                        static_cast<uint32_t>(h));
                    telem->has_qa = true;
                    captured_mid_qa = true;
                }
            };
        }

        video_vae::StreamingMp4Muxer muxer;
        if (!muxer.open(
                expected_out_frames, expected_oh, expected_ow, 24,
                has_audio_stream ? pcm.data() : nullptr,
                has_audio_stream ? ach : 0,
                has_audio_stream ? std::max<int32_t>(1, ns) : 0,
                avae.schema().sample_rate,
                ctx.out_path,
                20,
                gpu_backend_dma_stream_0(),
                std::move(qa_cb),
                err,
                mux_pix_fmt)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }

        video_vae::VideoVaeGpuSession sess;
        int32_t nf = 0, oh = 0, ow = 0;
        const bool use_dev_z = (ctx.use_device_relay && ctx.d_video_latent != nullptr);
        const float* z_ptr = use_dev_z ? ctx.d_video_latent : ctx.video_latent;
        bool vok = video_vae::stage_video_vae_decoder_gpu(vae, pool, sess, 7, vae.config().tile_size, vae.config().tile_size, s, err) &&
                   video_vae::decode_video_vae_latents_u8_stream_gpu(
                       sess, z_ptr, vz_b, vz_c, vz_t, vz_h, vz_w,
                       expected_out_frames, muxer, nf, oh, ow, s, err, use_dev_z) &&
                   sync_persistent_streams() &&
                   muxer.wait_all_d2h(err);
        if (telem) telem->record_peak(3, gpu_backend_retained_vram_bytes() > 0);
        video_vae::release_video_vae_decoder_gpu(sess);
        relay_slots->release(pool);
        pool.release_to_idle();
        if (!vok) {
            muxer.abort();
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        if (!muxer.finish(err)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
        if (trace_sink) trace_sink->decode_invoked = true;
        return true;
    };

    hooks.release_stage_vmm = [relay_slots, release_intermediate_keep_warm](
        H3PipelineStageId stage_id, const std::string& stage_code, uint64_t* out_d, std::string*) -> bool {
        const bool is_final_release = (stage_id == H3PipelineStageId::StageD_DecodeMux || stage_code == "D");
        if (is_final_release) {
            VmmPool& pool = gpu_backend_vmm_pool();
            relay_slots->release(pool);
            pool.release_to_idle();
            const uint64_t d = gpu_backend_release_and_measure_delta_mib(stage_code);
            if (out_d) *out_d = d;
            return true;
        }
        const uint64_t d = release_intermediate_keep_warm(stage_code);
        if (out_d) *out_d = d;
        return true;
    };
    return hooks;
}

int execute_h3_image_gpu_render(
    const FullModeExecutionPlan& in_plan,
    Tier1BridgeResult* out_result,
    std::string* err,
    ParityWarmContext* warm_ctx)
{
    using Clock = std::chrono::steady_clock;
    const auto t_total0 = Clock::now();
    if (!gpu_backend_ensure_baseline(err)) return 1;
    const int64_t pf_before_all = gpu_backend_read_pf_count();

    FullModeExecutionPlan plan = in_plan;
    const auto paths = resolve_live_paths(plan.request);
    const auto& req = plan.request;
    const int32_t target_w = plan.validated.aligned_width;
    const int32_t target_h = plan.validated.aligned_height;
    if (target_w <= 0 || target_h <= 0 || (target_w % 32) != 0 || (target_h % 32) != 0) {
        if (err) {
            *err = "H3-Image target dimensions must be positive multiples of 32 (got " +
                   std::to_string(target_w) + "x" + std::to_string(target_h) + ")";
        }
        return 1;
    }

    // 1) Pre-flight: header-only H3-Image DiT probe (full unpruned AdaLN & zero INT4) + Image VAE probe
    H3ImageCheckpointProbe img_probe{};
    if (!probe_h3_image_checkpoint(paths.dit_path, img_probe, err)) {
        return 1;
    }
    std::shared_ptr<image_vae::H3ImageVAE> img_vae_holder;
    const bool want_resident_image_vae =
        (warm_ctx != nullptr && warm_ctx->impl() != nullptr &&
         warm_ctx->resident_dit_enabled() && warm_ctx->impl()->opts.keep_image_vae_resident);
    if (want_resident_image_vae) {
        auto* wimpl = warm_ctx->impl();
        if (!wimpl->resident_image_vae || wimpl->resident_image_vae_path != paths.image_vae_path) {
            wimpl->release_image_vae(&gpu_backend_vmm_pool());
            auto v = std::make_shared<image_vae::H3ImageVAE>();
            if (!v->load_and_probe(paths.image_vae_path, err)) {
                return 1;
            }
            wimpl->resident_image_vae = std::move(v);
            wimpl->resident_image_vae_path = paths.image_vae_path;
        }
        img_vae_holder = wimpl->resident_image_vae;
    } else {
        if (warm_ctx && warm_ctx->impl() && warm_ctx->impl()->resident_image_vae) {
            warm_ctx->impl()->release_image_vae(&gpu_backend_vmm_pool());
        }
        img_vae_holder = std::make_shared<image_vae::H3ImageVAE>();
        if (!img_vae_holder->load_and_probe(paths.image_vae_path, err)) {
            return 1;
        }
    }
    image_vae::H3ImageVAE& img_vae = *img_vae_holder;
    const int32_t sc = std::max<int32_t>(1, img_vae.config().patch_size);
    const int32_t lat_c = std::max<int32_t>(1, img_vae.config().z_channels > 0 ? img_vae.config().z_channels : img_vae.config().embed_dim);
    if ((target_h % sc) != 0 || (target_w % sc) != 0) {
        if (err) {
            *err = "H3-Image target dimensions must be divisible by probed Image VAE spatial compression (" +
                   std::to_string(sc) + ")";
        }
        return 1;
    }
    const int32_t lat_h = target_h / sc;
    const int32_t lat_w = target_w / sc;
    const size_t video_numel = static_cast<size_t>(lat_c) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    const bool use_cfg = (req.cfg > 1.0f);
    const bool has_mask_inpaint = !req.canvas_path.empty() && !req.mask_path.empty();
    if (req.ref_images.size() > static_cast<size_t>(H3ImageRequest::kMaxRefImages)) {
        if (err) *err = "H3-Image supports at most 3 --ref images";
        return 1;
    }

    auto telem = std::make_shared<LiveParityTelemetry>();
    auto dit_residency = std::make_shared<SharedDitResidency>();
    dit_residency->warm_ctx = warm_ctx;
    struct ImgCleanupGuard {
        std::shared_ptr<SharedDitResidency> res;
        ~ImgCleanupGuard() {
            if (res && !res->persist_across_jobs()) {
                res->release_all();
            }
        }
    } cleanup_guard{dit_residency};

    hipStream_t s = gpu_backend_compute_stream();
    if (s == nullptr) {
        if (err) *err = "Persistent compute stream is null in execute_h3_image_gpu_render";
        return 1;
    }
    VmmPool& pool = gpu_backend_vmm_pool();

    // ================= Stage A: Qwen3-VL Text/Vision + Image VAE Ref/Canvas Encode =================
    const auto t_a0 = Clock::now();
    const int64_t pf_a0 = gpu_backend_read_pf_count();

    codecs::qwen3vl::QwenBPETokenizer local_tok;
    const codecs::qwen3vl::QwenBPETokenizer* tok_ptr = nullptr;
    if (warm_ctx && warm_ctx->impl()) {
        auto* wimpl = warm_ctx->impl();
        if (!wimpl->tokenizer.is_loaded() || wimpl->resolved_tokenizer_dir != paths.tokenizer_dir) {
            if (!wimpl->tokenizer.load(paths.tokenizer_dir, true, err)) return 1;
            wimpl->resolved_tokenizer_dir = paths.tokenizer_dir;
        }
        tok_ptr = &wimpl->tokenizer;
    } else {
        if (!local_tok.load(paths.tokenizer_dir, true, err)) return 1;
        tok_ptr = &local_tok;
    }
    const auto& tok = *tok_ptr;

    int32_t qwen_patch_grid = 32;
    if (!req.ref_images.empty()) {
        codecs::qwen3vl::Qwen3VLEncoder qwen_probe;
        codecs::qwen3vl::Qwen3VLEncoderLimits probe_lim{};
        probe_lim.max_seq_len = 128;
        probe_lim.max_vision_patches = 0;
        if (qwen_probe.open_and_probe(paths.qwen_path, probe_lim, nullptr)) {
            const int32_t probed_grid =
                qwen_probe.config().vision.patch_size * qwen_probe.config().vision.spatial_merge_size;
            if (probed_grid > 0) qwen_patch_grid = probed_grid;
        }
    }

    std::vector<video_vae::LoadedRgbImage> loaded_refs(req.ref_images.size());
    std::vector<video_vae::LoadedRgbImage> qwen_resized_refs(req.ref_images.size());
    std::vector<codecs::qwen3vl::H3RefConditionInput> ref_items;
    ref_items.reserve(req.ref_images.size());
    for (size_t i = 0; i < req.ref_images.size(); ++i) {
        if (!video_vae::load_image_rgb_f32_ffmpeg(req.ref_images[i], loaded_refs[i], err)) return 1;
        const auto [qh, qw] = codecs::qwen3vl::compute_qwen_aligned_dims(
            loaded_refs[i].height, loaded_refs[i].width, 1024, qwen_patch_grid);
        if (qh == loaded_refs[i].height && qw == loaded_refs[i].width) {
            qwen_resized_refs[i] = loaded_refs[i];
        } else {
            if (!video_vae::resize_rgb_hwc_lanczos_f32(loaded_refs[i], qw, qh, qwen_resized_refs[i], err)) return 1;
        }
        codecs::qwen3vl::H3RefConditionInput rci{};
        rci.kind = codecs::qwen3vl::H3RefKind::Image;
        rci.rgb_hwc = qwen_resized_refs[i].rgb_hwc.data();
        rci.num_frames = 1;
        rci.height = qwen_resized_refs[i].height;
        rci.width = qwen_resized_refs[i].width;
        rci.channels = 3;
        ref_items.push_back(rci);
    }

    const auto pos_ep = tok.encode_h3(req.prompt, ref_items);
    codecs::qwen3vl::H3EncodedPrompt neg_ep{};
    if (use_cfg) {
        neg_ep = tok.encode_h3(req.negative_prompt, {});
    }
    StageACondArtifacts io_cond{};
    if (!encode_qwen_prompts_gpu(
            req, paths.qwen_path, pos_ep, use_cfg ? &neg_ep : nullptr, io_cond, telem.get(), warm_ctx, err)) {
        return 1;
    }

    // Encode --ref and/or --canvas via H3ImageVAE GPU tiled encoder
    std::vector<std::vector<float>> ref_latents;
    std::vector<std::pair<int32_t, int32_t>> ref_lat_shapes;
    std::vector<float> z_canvas_clean;
    std::vector<uint8_t> canvas_rgb24_u8;
    std::vector<float> m_px;

    auto hwc01_to_chw_neg1_1 = [](const float* hwc, int32_t h, int32_t w) {
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
        std::vector<float> chw(3ULL * hw);
        for (size_t i = 0; i < hw; ++i) {
            chw[i] = hwc[i * 3ULL + 0] * 2.0f - 1.0f;
            chw[hw + i] = hwc[i * 3ULL + 1] * 2.0f - 1.0f;
            chw[2ULL * hw + i] = hwc[i * 3ULL + 2] * 2.0f - 1.0f;
        }
        return chw;
    };

    if (!loaded_refs.empty() || !req.canvas_path.empty()) {
        LatentMediaCache img_ref_cache({}, r9700::kDefaultCacheMaxBytes, !req.no_prompt_cache);
        const int32_t max_ref_dim = std::min(1024, std::max(target_h, target_w));
        std::vector<std::string> ref_cache_keys(loaded_refs.size());
        std::vector<uint8_t> ref_cache_hits(loaded_refs.size(), 0u);
        ref_latents.resize(loaded_refs.size());
        ref_lat_shapes.resize(loaded_refs.size(), {0, 0});
        bool need_gpu_ref_enc = !req.canvas_path.empty();

        for (size_t i = 0; i < loaded_refs.size(); ++i) {
            const auto [vh, vw] = codecs::qwen3vl::compute_vae_aligned_dims(
                loaded_refs[i].height, loaded_refs[i].width, 32, max_ref_dim);
            LatentMediaCacheKeyInput rkin{};
            rkin.media_kind = "h3_image_ref";
            rkin.media_path = req.ref_images[i];
            rkin.vae_path = paths.image_vae_path;
            rkin.target_width = vw;
            rkin.target_height = vh;
            rkin.target_frames = 1;
            rkin.extract_audio = false;
            rkin.extra_tag = "h3_image_vae_fp16";
            EncodedRefVideoPayload cached{};
            if (img_ref_cache.enabled() &&
                LatentMediaCache::compute_key(rkin, ref_cache_keys[i], nullptr) &&
                img_ref_cache.get_video(ref_cache_keys[i], cached, nullptr) &&
                cached.video_shape[3] == (vh / sc) && cached.video_shape[4] == (vw / sc) &&
                !cached.video_latent.empty()) {
                ref_lat_shapes[i] = {static_cast<int32_t>(cached.video_shape[3]),
                                     static_cast<int32_t>(cached.video_shape[4])};
                ref_latents[i] = std::move(cached.video_latent);
                ref_cache_hits[i] = 1u;
                std::fprintf(stderr, "[H3-IMAGE-CACHE] LatentMediaCache HIT ref[%zu] [1,%lld,1,%lld,%lld]\n",
                             i,
                             static_cast<long long>(cached.video_shape[1]),
                             static_cast<long long>(cached.video_shape[3]),
                             static_cast<long long>(cached.video_shape[4]));
            } else {
                need_gpu_ref_enc = true;
            }
        }

        if (need_gpu_ref_enc) {
            if (warm_ctx && warm_ctx->dit_currently_resident()) {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (4ULL << 30)) {
                    warm_ctx->release_gpu_residency();
                }
            }
            bool enc_ok = img_vae.stage_encoder_to_vmm(pool, 256, 256, s, err);
            if (enc_ok) {
                for (size_t i = 0; i < loaded_refs.size(); ++i) {
                    if (ref_cache_hits[i]) continue;
                    const auto [vh, vw] = codecs::qwen3vl::compute_vae_aligned_dims(
                        loaded_refs[i].height, loaded_refs[i].width, 32, max_ref_dim);
                    video_vae::LoadedRgbImage rsz{};
                    if (vh == loaded_refs[i].height && vw == loaded_refs[i].width) {
                        rsz = loaded_refs[i];
                    } else if (!video_vae::resize_rgb_hwc_lanczos_f32(loaded_refs[i], vw, vh, rsz, err)) {
                        enc_ok = false;
                        break;
                    }
                    const std::vector<float> chw = hwc01_to_chw_neg1_1(rsz.rgb_hwc.data(), vh, vw);
                    std::vector<float> rlat;
                    if (!img_vae.encode_gpu(chw.data(), vh, vw, rlat, false, false, nullptr, true, s, err)) {
                        enc_ok = false;
                        break;
                    }
                    ref_lat_shapes[i] = {vh / sc, vw / sc};
                    ref_latents[i] = std::move(rlat);
                    if (img_ref_cache.enabled() && !ref_cache_keys[i].empty()) {
                        EncodedRefVideoPayload put_val{};
                        put_val.video_shape = {1, lat_c, 1, vh / sc, vw / sc};
                        put_val.video_latent = ref_latents[i];
                        put_val.has_audio = false;
                        (void)img_ref_cache.put_video(ref_cache_keys[i], put_val, nullptr);
                    }
                }
            }
            if (enc_ok && !req.canvas_path.empty()) {
                video_vae::LoadedRgbImage canvas_raw{}, canvas_fit{};
                if (!video_vae::load_image_rgb_f32_ffmpeg(req.canvas_path, canvas_raw, err)) {
                    enc_ok = false;
                } else {
                    if (canvas_raw.width == target_w && canvas_raw.height == target_h) {
                        canvas_fit = std::move(canvas_raw);
                    } else if (!video_vae::resize_rgb_hwc_lanczos_f32(canvas_raw, target_w, target_h, canvas_fit, err)) {
                        enc_ok = false;
                    }
                }
                if (enc_ok) {
                    const size_t rgb_elems = static_cast<size_t>(target_h) * static_cast<size_t>(target_w) * 3ULL;
                    canvas_rgb24_u8.resize(rgb_elems);
                    for (size_t i = 0; i < rgb_elems; ++i) {
                        const float v = std::clamp(canvas_fit.rgb_hwc[i], 0.0f, 1.0f);
                        canvas_rgb24_u8[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
                    }
                    const std::vector<float> chw = hwc01_to_chw_neg1_1(canvas_fit.rgb_hwc.data(), target_h, target_w);
                    enc_ok = img_vae.encode_gpu(chw.data(), target_h, target_w, z_canvas_clean, false, false, nullptr, true, s, err);
                }
            }
            (void)sync_persistent_streams();
            telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
            img_vae.release_encoder_gpu(&pool);
            if (!enc_ok) return 1;
        }
    }

    if (has_mask_inpaint) {
        video_vae::LoadedRgbImage mask_raw{}, mask_fit{};
        if (!video_vae::load_image_rgb_f32_ffmpeg(req.mask_path, mask_raw, err)) return 1;
        if (mask_raw.width == target_w && mask_raw.height == target_h) {
            mask_fit = std::move(mask_raw);
        } else if (!video_vae::resize_rgb_hwc_bilinear_f32(mask_raw, target_w, target_h, mask_fit, err)) {
            return 1;
        }
        const size_t hw = static_cast<size_t>(target_h) * static_cast<size_t>(target_w);
        std::vector<float> m_raw(hw, 0.0f);
        for (size_t i = 0; i < hw; ++i) {
            const float lum = 0.299f * mask_fit.rgb_hwc[i * 3ULL + 0] +
                              0.587f * mask_fit.rgb_hwc[i * 3ULL + 1] +
                              0.114f * mask_fit.rgb_hwc[i * 3ULL + 2];
            if (lum <= (1.0f / 255.0f)) m_raw[i] = 0.0f;
            else if (lum >= (254.0f / 255.0f)) m_raw[i] = 1.0f;
            else m_raw[i] = lum;
        }
        m_px.resize(hw, 0.0f);
        kernels::gaussian_feather_2d_fp32_cpu(
            m_raw.data(), m_px.data(), target_h, target_w,
            std::max<int32_t>(0, req.mask_feather_px), 0.0f, /*preserve_zero_guard=*/true);
    }

    const uint64_t delta_a = gpu_backend_release_and_measure_delta_mib("A_image");
    telem->add_pf_delta(0, pf_a0, gpu_backend_read_pf_count());
    const double ms_a = std::chrono::duration<double, std::milli>(Clock::now() - t_a0).count();

    // ================= Stage B: H3-Image 6-Step PDD DiT =================
    const auto t_b0 = Clock::now();
    const int64_t pf_b0 = gpu_backend_read_pf_count();

    H3PddScheduleConfig pdd_cfg{};
    pdd_cfg.mode = H3ScheduleMode::PDD_IMAGE_6STEP;
    pdd_cfg.steps = (req.steps > 0) ? req.steps : kH3ImageDefaultPddSteps;
    pdd_cfg.denoise = req.denoise;
    pdd_cfg.enable_dynamic_shift = req.dynamic_shift;
    pdd_cfg.checkpoint_pdd_sigmas = img_probe.pdd_sigmas;

    std::vector<float> pdd_sigmas;
    std::vector<PddHeadBlendWeights> head_spans;
    if (!build_h3_pdd_schedule(pdd_cfg, lat_h, lat_w, pdd_sigmas, head_spans, err)) return 1;
    const int32_t steps_exec = static_cast<int32_t>(head_spans.size());

    H3ImageRefLayout cond_layout{}, uncond_layout{};
    if (!build_h3_image_ref_layout(io_cond.text_tokens, lat_h, lat_w, ref_lat_shapes, cond_layout, err)) return 1;
    if (use_cfg) {
        if (io_cond.neg_text_embed_bf16.empty()) {
            if (err) *err = "H3-Image CFG > 1 requested without negative text embeddings";
            return 1;
        }
        if (!build_h3_image_ref_layout(io_cond.neg_text_tokens, lat_h, lat_w, {}, uncond_layout, err)) return 1;
    }

    auto fill_image_cond_pkg = [&](const H3ImageRefLayout& lay,
                                   int32_t tlen, int32_t tdim,
                                   const uint16_t* temb, const int32_t* ttags,
                                   bool include_refs,
                                   H3CondPackage& pkg) {
        pkg.reset();
        pkg.text_embeds = reinterpret_cast<const __hip_bfloat16*>(temb);
        pkg.text_len = tlen;
        pkg.text_dim = tdim;
        pkg.text_token_tags = ttags;
        pkg.video_shape = {1, lat_c, 1, lat_h, lat_w};
        pkg.video_numel = video_numel;
        pkg.audio_shape = {1, 32, 2, 0};
        pkg.audio_numel = 0;
        pkg.position_ids = lay.position_ids.empty() ? nullptr : &lay.position_ids[0][0];
        pkg.seq_len = lay.total_tokens;
        pkg.sigmas = pdd_sigmas;
        pkg.meta.steps = steps_exec;
        pkg.meta.denoise = req.denoise;
        pkg.meta.dense_steps = steps_exec;
        pkg.meta.lock_audio = true;
        pkg.meta.orig_t = 1;
        pkg.meta.orig_h = lat_h;
        pkg.meta.orig_w = lat_w;
        pkg.meta.stage = "h3_image";
        if (include_refs) {
            pkg.cond_videos.reserve(ref_latents.size());
            for (size_t i = 0; i < ref_latents.size(); ++i) {
                H3CondVideoView v{};
                v.key = "cond_video_" + std::to_string(i);
                v.shape = {1, lat_c, 1, ref_lat_shapes[i].first, ref_lat_shapes[i].second};
                v.data = ref_latents[i].data();
                v.numel = ref_latents[i].size();
                pkg.cond_videos.push_back(std::move(v));
            }
            pkg.meta.num_cond_videos = static_cast<int32_t>(ref_latents.size());
        }
        pkg.segments.reserve(lay.segments.size());
        for (const auto& sg : lay.segments) {
            pkg.segments.push_back(H3SegmentDesc{sg.start, sg.stop, static_cast<int32_t>(sg.kind), sg.sub_index});
        }
    };

    H3CondPackage cond_pkg{}, uncond_pkg{};
    fill_image_cond_pkg(cond_layout, io_cond.text_tokens, io_cond.text_dim,
                        io_cond.text_embed_bf16.data(),
                        io_cond.text_token_tags.empty() ? nullptr : io_cond.text_token_tags.data(),
                        true, cond_pkg);
    if (use_cfg) {
        fill_image_cond_pkg(uncond_layout, io_cond.neg_text_tokens, io_cond.neg_text_dim,
                            io_cond.neg_text_embed_bf16.data(),
                            io_cond.neg_text_token_tags.empty() ? nullptr : io_cond.neg_text_token_tags.data(),
                            false, uncond_pkg);
    }

    // Build H3TimestepSchedule from exact PDD sigmas (with 0.999f visual condition anchor when refs present)
    H3TimestepSchedule t_sched{};
    t_sched.sigmas_v = pdd_sigmas;
    t_sched.sigmas_a.assign(pdd_sigmas.size(), 0.0f);
    const bool has_vcond = !ref_latents.empty();
    std::vector<float> all_t;
    all_t.reserve(static_cast<size_t>(steps_exec) * 2ULL);
    for (int32_t i = 0; i < steps_exec; ++i) {
        const float tv = 1.0f - pdd_sigmas[static_cast<size_t>(i)];
        all_t.push_back(tv);
        if (has_vcond) all_t.push_back(std::max(tv, kH3ImageRefCondTimestep));
    }
    std::sort(all_t.begin(), all_t.end());
    for (float v : all_t) {
        if (t_sched.unique_t.empty() || std::fabs(t_sched.unique_t.back() - v) > 1e-6f) {
            t_sched.unique_t.push_back(v);
        }
    }
    auto find_t_idx = [&](float target_t) -> int32_t {
        for (size_t k = 0; k < t_sched.unique_t.size(); ++k) {
            if (std::fabs(t_sched.unique_t[k] - target_t) <= 1e-5f) return static_cast<int32_t>(k);
        }
        return 0;
    };
    t_sched.step_maps.resize(static_cast<size_t>(steps_exec));
    for (int32_t i = 0; i < steps_exec; ++i) {
        auto& sm = t_sched.step_maps[static_cast<size_t>(i)];
        sm.step = i;
        sm.sigma_v = pdd_sigmas[static_cast<size_t>(i)];
        sm.sigma_v_next = pdd_sigmas[static_cast<size_t>(i + 1)];
        sm.t_v = 1.0f - sm.sigma_v;
        sm.t_vcond = has_vcond ? std::max(sm.t_v, kH3ImageRefCondTimestep) : kH3ImageRefCondTimestep;
        sm.idx_v = find_t_idx(sm.t_v);
        sm.idx_vcond = has_vcond ? find_t_idx(sm.t_vcond) : -1;
        sm.idx_a = -1;
        sm.idx_acond = -1;
    }

    bool dit_resident_hit = false;
    if (warm_ctx && warm_ctx->impl()) {
        StageTransitionRecord trec{};
        if (!warm_ctx->impl()->stage_manager.transition_to(ActiveStage::DIT_IMAGE, paths.dit_path, &trec, err)) {
            return 1;
        }
        dit_resident_hit = trec.resident_hit;
    }

    H3Model* model_ptr = &dit_residency->ensure_model();
    if (model_ptr->weights_loaded() && model_ptr->loaded_model_path() != paths.dit_path) {
        dit_residency->release_all();
        model_ptr = &dit_residency->ensure_model();
    }
    H3Model& model = *model_ptr;
    model.set_lora_compat(H3LoraCompatMode::Exact);
    if (!model.weights_loaded()) {
        if (!model.load_persistent_weights(paths.dit_path, {}, err)) {
            dit_residency->release_all();
            return 1;
        }
    } else {
        dit_resident_hit = true;
        if (!model.reconfigure_loras({}, err)) {
            dit_residency->release_all();
            return 1;
        }
    }

    const bool keep_image_session_warm = dit_residency->persist_across_jobs();
    H3ModelLoadOptions lo{};
    lo.model_path = paths.dit_path;
    lo.lock_audio = true;
    lo.enable_step_megagraph = true;
    lo.keep_session_arena_warm = keep_image_session_warm;
    lo.image_fast_prefix_kv = req.image_fast;
    model.evict_model_pagecache();
    if (warm_ctx && warm_ctx->impl()) {
        const std::string standby_path = resolve_standby_backbone_path(paths.models_dir, /*active_is_image=*/true);
        std::string policy_action;
        (void)warm_ctx->impl()->stage_manager.advise_standby_backbone_policy(
            paths.dit_path, standby_path, query_file_size_bytes(standby_path), &policy_action);
    }
    if (!model.init_session(lo, cond_pkg, t_sched, err)) {
        dit_residency->release_all();
        return 1;
    }
    if (use_cfg && !model.init_uncond_branch(uncond_pkg, err)) {
        dit_residency->release_all();
        return 1;
    }

    std::vector<float> eps_0, dummy_a_noise, z_lat;
    if (!prepare_av_noise_f32(req.seed, video_numel, 0, true, eps_0, dummy_a_noise, err)) {
        dit_residency->release_all();
        return 1;
    }
    H3LatentMaskInpainter inpainter;
    if (has_mask_inpaint) {
        if (!inpainter.initialize(
                m_px.data(), target_h, target_w, lat_c, lat_h, lat_w,
                /*latent_soft_dilate_cells=*/1, z_canvas_clean.data(), eps_0.data(), err) ||
            !inpainter.build_initial_latent(pdd_sigmas[0], z_lat, err)) {
            dit_residency->release_all();
            return 1;
        }
    } else if (!z_canvas_clean.empty()) {
        z_lat.resize(video_numel);
        const float s0 = pdd_sigmas[0];
        const float oms0 = 1.0f - s0;
        for (size_t i = 0; i < video_numel; ++i) {
            z_lat[i] = oms0 * z_canvas_clean[i] + s0 * eps_0[i];
        }
    } else {
        z_lat = eps_0;
    }

    std::fprintf(stderr,
                 "[H3-IMAGE-DiT] %dx%d (lat=%dx%d C=%d) S=%d refs=%zu mask=%d steps=%d cfg=%.2f dynamic_shift=%d resident_hit=%d\n",
                 target_w, target_h, lat_w, lat_h, lat_c, cond_pkg.seq_len,
                 ref_latents.size(), has_mask_inpaint ? 1 : 0, steps_exec,
                 req.cfg, req.dynamic_shift ? 1 : 0, dit_resident_hit ? 1 : 0);

    std::vector<float> v_cond(video_numel, 0.0f), v_uncond;
    bool dit_ok = true;
    for (int32_t i = 0; i < steps_exec; ++i) {
        if (img_probe.pdd_steps > 1) {
            const auto& bw = head_spans[static_cast<size_t>(i)].block_weights;
            if (!model.update_pdd_video_head(bw.data(), static_cast<int32_t>(bw.size()), err)) {
                dit_ok = false;
                break;
            }
        }
        H3StepContext sctx{};
        sctx.step = i;
        sctx.total_steps = steps_exec;
        sctx.use_spark = false;
        sctx.spark_topk = 1.0f;
        sctx.lock_audio = true;
        sctx.reuse_kv = false;
        sctx.tmap = t_sched.step_maps[static_cast<size_t>(i)];
        if (!model.run_step_branch(sctx, false, z_lat.data(), nullptr, v_cond.data(), nullptr, err)) {
            dit_ok = false;
            break;
        }
        if (use_cfg) {
            v_uncond.resize(video_numel);
            if (!model.run_step_branch(sctx, true, z_lat.data(), nullptr, v_uncond.data(), nullptr, err)) {
                dit_ok = false;
                break;
            }
            const float cfg_s = req.cfg;
            for (size_t j = 0; j < video_numel; ++j) {
                v_cond[j] = v_uncond[j] + cfg_s * (v_cond[j] - v_uncond[j]);
            }
        }
        const float dt = pdd_sigmas[static_cast<size_t>(i + 1)] - pdd_sigmas[static_cast<size_t>(i)];
        for (size_t j = 0; j < video_numel; ++j) {
            z_lat[j] += dt * v_cond[j];
        }
        if (has_mask_inpaint) {
            if (!inpainter.step(z_lat.data(), pdd_sigmas[static_cast<size_t>(i + 1)], z_lat.data(), err)) {
                dit_ok = false;
                break;
            }
        }
    }
    telem->record_peak(1, false);
    if (dit_ok && dit_residency->persist_across_jobs()) {
        if (!keep_image_session_warm) {
            model.release_session();
            (void)hipDeviceGraphMemTrim(0);
        }
        (void)sync_persistent_streams();
        (void)hipDeviceSynchronize();
        const uint64_t used_now = gpu_backend_read_vram_bytes();
        const uint64_t base_now = gpu_backend_vram_base_bytes();
        const uint64_t actual_above_base = (used_now > base_now) ? (used_now - base_now) : 0ULL;
        const uint64_t w_bytes = static_cast<uint64_t>(model.weight_arena_bytes());
        const uint64_t vae_res_bytes = (warm_ctx && warm_ctx->impl()) ? warm_ctx->impl()->resident_image_vae_bytes : 0ULL;
        const uint64_t warm_cap = keep_image_session_warm
            ? (w_bytes + vae_res_bytes + (4ULL << 30))
            : (w_bytes + vae_res_bytes + (256ULL << 20));
        const uint64_t retained = std::min<uint64_t>(std::max<uint64_t>(w_bytes + vae_res_bytes, actual_above_base), warm_cap);
        dit_residency->sync_retained_to_backend(retained);
    } else {
        dit_residency->release_all();
        (void)sync_persistent_streams();
    }
    const uint64_t delta_b = gpu_backend_release_and_measure_delta_mib("B_image");
    telem->add_pf_delta(1, pf_b0, gpu_backend_read_pf_count());
    const double ms_b = std::chrono::duration<double, std::milli>(Clock::now() - t_b0).count();
    if (!dit_ok) return 1;

    // Optional .latent v2 persistence for H3-Image
    if (!req.save_latent_path.empty()) {
        H3LatentV2Metadata lmeta{};
        lmeta.fps = 24;
        lmeta.aud_hz = 40;
        lmeta.pixel_frames = 1;
        lmeta.seed = req.seed;
        lmeta.stage = "h3_image";
        lmeta.prompt_hash = io_cond.prompt_cache_key;
        if (!write_latent_container_v2(
                req.save_latent_path, z_lat.data(), {lat_c, 1, lat_h, lat_w},
                nullptr, {32, 2, 0}, lmeta, LatentPayloadDType::BF16, LatentPayloadDType::F32, err)) {
            return 1;
        }
    }

    // ================= Stage D: H3ImageVAE Decode + Exact Mask Lock + PNG Write =================
    const auto t_d0 = Clock::now();
    const int64_t pf_d0 = gpu_backend_read_pf_count();
    uint64_t delta_d = 0;
    double ms_d = 0.0;
    FrameQaReport frame_qa{};
    frame_qa.passed = true;
    if (req.decode_enabled) {
        std::vector<uint8_t> out_rgb24;
        bool dec_ok = false;
        if (want_resident_image_vae && warm_ctx && warm_ctx->impl()) {
            auto* wimpl = warm_ctx->impl();
            if (!wimpl->resident_image_vae || wimpl->resident_image_vae.get() != img_vae_holder.get()) {
                wimpl->resident_image_vae = img_vae_holder;
                wimpl->resident_image_vae_path = paths.image_vae_path;
            }
            const int32_t stage_h = std::max(target_h, 2048);
            const int32_t stage_w = std::max(target_w, 2048);
            const bool need_stage =
                !img_vae.is_gpu_staged() ||
                pool.aperture_base(VmmAperture::Transient) == nullptr ||
                wimpl->resident_image_vae_max_h < target_h ||
                wimpl->resident_image_vae_max_w < target_w;
            if (need_stage) {
                img_vae.release_gpu(nullptr);
                pool.release_aperture(VmmAperture::Transient, VmmReleasePolicy::ReleaseToOs);
                dec_ok = img_vae.stage_to_vmm_aperture(
                    pool, VmmAperture::Transient, stage_h, stage_w, /*max_tile_batch=*/10, s, err);
                if (dec_ok) {
                    wimpl->resident_image_vae_max_h = stage_h;
                    wimpl->resident_image_vae_max_w = stage_w;
                    wimpl->resident_image_vae_bytes = pool.aperture_mapped_bytes(VmmAperture::Transient);
                }
            } else {
                dec_ok = true;
            }
            if (dec_ok) {
                dec_ok = img_vae.decode_gpu(z_lat.data(), false, lat_h, lat_w, &out_rgb24, nullptr, true, s, err) &&
                         sync_persistent_streams();
            }
            telem->record_peak(3, gpu_backend_retained_vram_bytes() > 0);
            if (dec_ok) {
                const uint64_t used_now = gpu_backend_read_vram_bytes();
                const uint64_t base_now = gpu_backend_vram_base_bytes();
                const uint64_t actual_above_base = (used_now > base_now) ? (used_now - base_now) : 0ULL;
                const uint64_t min_ret = static_cast<uint64_t>(model.weight_arena_bytes()) + wimpl->resident_image_vae_bytes;
                const uint64_t retained = std::min<uint64_t>(std::max<uint64_t>(min_ret, actual_above_base), min_ret + (4ULL << 30));
                dit_residency->sync_retained_to_backend(retained);
                delta_d = gpu_backend_release_and_measure_delta_mib("D_image");
            } else {
                wimpl->release_image_vae(&pool);
                pool.release_to_idle();
                delta_d = gpu_backend_release_and_measure_delta_mib("D_image");
            }
        } else {
            if (dit_residency->persist_across_jobs() && gpu_backend_retained_vram_bytes() > 0) {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (4ULL << 30)) {
                    dit_residency->release_all();
                }
            }
            dec_ok = img_vae.stage_to_vmm(pool, target_h, target_w, s, err) &&
                     img_vae.decode_gpu(z_lat.data(), false, lat_h, lat_w, &out_rgb24, nullptr, true, s, err) &&
                     sync_persistent_streams();
            telem->record_peak(3, gpu_backend_retained_vram_bytes() > 0);
            img_vae.release_gpu(&pool);
            pool.release_to_idle();
            delta_d = gpu_backend_release_and_measure_delta_mib("D_image");
        }
        telem->add_pf_delta(3, pf_d0, gpu_backend_read_pf_count());
        if (!dec_ok) return 1;

        if (has_mask_inpaint) {
            std::vector<uint8_t> composited;
            H3MaskCompositeMetrics mmetrics{};
            if (!image_vae::composite_masked_rgb24_exact(
                    out_rgb24.data(), canvas_rgb24_u8.data(), m_px.data(),
                    target_h, target_w, composited, &mmetrics)) {
                if (err) *err = "composite_masked_rgb24_exact failed";
                return 1;
            }
            std::fprintf(stderr,
                         "[H3-IMAGE-MASK] protected=%lld active=%lld feather=%lld protected_mae=%.6f protected_max_abs=%d\n",
                         static_cast<long long>(mmetrics.protected_pixels),
                         static_cast<long long>(mmetrics.active_pixels),
                         static_cast<long long>(mmetrics.feather_pixels),
                         mmetrics.protected_mae,
                         mmetrics.protected_max_abs_diff);
            if (mmetrics.protected_mae != 0.0 || mmetrics.protected_max_abs_diff != 0) {
                if (err) *err = "Bit-exact mask protection violated (protected_mae != 0.0)";
                return 1;
            }
            out_rgb24 = std::move(composited);
        }

        std::error_code ec;
        if (fs::path(req.out_path).has_parent_path()) {
            fs::create_directories(fs::path(req.out_path).parent_path(), ec);
        }
        if (!video_vae::write_rgb24_png_ffmpeg(out_rgb24.data(), target_w, target_h, req.out_path, err)) {
            return 1;
        }
        frame_qa = inspect_frame_rgb_u8(out_rgb24.data(), static_cast<uint32_t>(target_w), static_cast<uint32_t>(target_h));
        ms_d = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
    }

    const int64_t pf_after_all = gpu_backend_read_pf_count();
    const uint64_t total_pf_delta = (pf_after_all > pf_before_all)
        ? static_cast<uint64_t>(pf_after_all - pf_before_all) : 0ULL;
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total0).count();
    std::fprintf(stderr,
                 "[H3-IMAGE-METRICS] A=%.2fms B=%.2fms D=%.2fms total=%.2fms | raw_peak_vram_mib: A=%llu B=%llu D=%llu card_peak=%llu | vmm_post_free=%llu/%llu/%llu MiB PF_DELTA=%llu\n",
                 ms_a, ms_b, ms_d, total_ms,
                 static_cast<unsigned long long>(telem->peak_vram_mib[0]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[1]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[3]),
                 static_cast<unsigned long long>(telem->total_card_peak_mib),
                 static_cast<unsigned long long>(delta_a),
                 static_cast<unsigned long long>(delta_b),
                 static_cast<unsigned long long>(delta_d),
                 static_cast<unsigned long long>(total_pf_delta));

    if (out_result) {
        out_result->decode_invoked = req.decode_enabled;
        out_result->pipeline_result.completed = true;
        out_result->pipeline_result.muxed_output_path = req.out_path;
        out_result->pipeline_result.saved_latent_path = req.save_latent_path;
        out_result->pipeline_result.max_post_free_delta_mib = std::max({delta_a, delta_b, delta_d});
        out_result->pipeline_result.stage_metrics = {
            TwoPassStageMetric{H3PipelineStageId::StageA_EncodeCond, "A", "Stage A Qwen3-VL", true, true, delta_a, ms_a, 0},
            TwoPassStageMetric{H3PipelineStageId::StageB1_Pass1DiT, "B1", "Stage B H3-Image PDD DiT", true, true, delta_b, ms_b, steps_exec},
            TwoPassStageMetric{H3PipelineStageId::StageC_LatentUpscale3D, "C", "Stage C Skipped", false, true, 0ULL, 0.0, 0},
            TwoPassStageMetric{H3PipelineStageId::StageB2_Pass2DiT, "B2", "Stage B2 Skipped", false, true, 0ULL, 0.0, 0},
            TwoPassStageMetric{H3PipelineStageId::StageD_DecodeMux, "D", "Stage D H3-Image VAE PNG", req.decode_enabled, true, delta_d, ms_d, 0},
        };
    }

    ReleaseManifest mf{};
    mf.run_id = "h3_image_" + std::to_string(req.seed);
    mf.output_mp4_path = req.out_path;
    mf.solver = "pdd_euler";
    mf.lora_compat = "exact";
    mf.pixel_format = "rgb24_png";
    mf.frame_qa = frame_qa;
    mf.audio_qa.passed = true;
    StageGateMetrics ga{}; ga.stage_id = "stage_a_qwen3vl"; ga.stage_name = "Stage A Qwen3-VL"; ga.precision_tag = "int8_convrot_bf16";
    ga.enabled = true; ga.executed = true; ga.succeeded = true; ga.vmm_released = true;
    ga.elapsed_ms = std::max(1e-3, ms_a); ga.peak_vram_mib = std::max<uint64_t>(1ULL, telem->peak_vram_mib[0]);
    ga.vram_limit_mib = kStageABudgetLimitMiB; ga.vmm_post_free_mib = delta_a; ga.pf_delta = telem->pf_delta[0];
    StageGateMetrics gb{}; gb.stage_id = "stage_b_dit"; gb.stage_name = "Stage B H3-Image 6-Step PDD DiT"; gb.precision_tag = "int8_convrot_bf16";
    gb.enabled = true; gb.executed = true; gb.succeeded = true; gb.vmm_released = true;
    gb.elapsed_ms = std::max(1e-3, ms_b); gb.max_elapsed_ms = 3600000.0; gb.peak_vram_mib = std::max<uint64_t>(1ULL, telem->peak_vram_mib[1]);
    gb.vram_limit_mib = kStageBBudgetLimitMiB; gb.vmm_post_free_mib = delta_b; gb.pf_delta = telem->pf_delta[1];
    StageGateMetrics gc{}; gc.stage_id = "stage_c_upscaler3d"; gc.stage_name = "Stage C Skipped"; gc.precision_tag = "bf16";
    gc.enabled = false; gc.executed = false; gc.succeeded = true; gc.vmm_released = true;
    StageGateMetrics gd{}; gd.stage_id = "stage_d_vae_mux"; gd.stage_name = "Stage D H3-Image VAE PNG"; gd.precision_tag = "fp16_image_vae";
    gd.enabled = req.decode_enabled; gd.executed = req.decode_enabled; gd.succeeded = true; gd.vmm_released = true;
    gd.elapsed_ms = req.decode_enabled ? std::max(1e-3, ms_d) : 0.0;
    gd.peak_vram_mib = req.decode_enabled ? std::max<uint64_t>(1ULL, telem->peak_vram_mib[3]) : 0ULL;
    gd.vram_limit_mib = kStageDBudgetLimitMiB; gd.vmm_post_free_mib = delta_d; gd.pf_delta = telem->pf_delta[3];
    mf.stages = {ga, gb, gc, gd};
    const bool gate_ok = finalize_release_manifest(mf);
    const std::string manifest_path = req.out_path + ".manifest.json";
    if (!write_release_manifest_atomic(manifest_path, mf, err)) return 1;
    if (total_pf_delta > 0 || mf.gate.total_pf_delta > 0) {
        if (err) *err = "GPU page fault detected during H3-Image render";
        return 1;
    }
    if (!gate_ok) {
        if (err) *err = "H3-Image release manifest gate failed: " + (mf.gate.reasons.empty() ? std::string("unknown") : mf.gate.reasons.front());
        return 1;
    }
    return kExitOk;
}

}  // namespace

TwoPassBackendHooks make_gpu_parity_backend_hooks(Tier1BridgeResult* trace_sink) {
    return make_gpu_parity_backend_hooks_impl(trace_sink, nullptr);
}

int execute_full_h3_parity_render(
    const FullModeExecutionPlan& in_plan,
    Tier1BridgeResult* out_result,
    std::string* err,
    ParityWarmContext* warm_ctx) {
    std::lock_guard<std::mutex> serial_gpu_lock(shared_gpu_serial_mutex());
    if (in_plan.request.mode == H3GenerationMode::H3Image) {
        return execute_h3_image_gpu_render(in_plan, out_result, err, warm_ctx);
    }

    // Route B pre-flight compatibility check BEFORE touching GPU or loading any models (Exit Code 2 on mismatch)
    auto extend_ctx = std::make_shared<RouteBExtendPrefix>();
    if (!in_plan.request.extend_spec.empty()) {
        if (!parse_extend_slice_spec(in_plan.request.extend_spec, extend_ctx->spec, err)) {
            return kLatentCompatMismatchExitCode;
        }
        if (extend_ctx->spec.was_auto_aligned && !extend_ctx->spec.warning_msg.empty()) {
            std::fprintf(stderr, "[WARNING] [ROUTE-B] %s\n", extend_ctx->spec.warning_msg.c_str());
        }
        if (!probe_latent_segment(extend_ctx->spec.path, extend_ctx->info, err)) {
            return kLatentCompatMismatchExitCode;
        }
        const auto& final_vsh = (in_plan.is_twopass && in_plan.validated.twopass_plan.has_value())
            ? in_plan.validated.twopass_plan->stage2_video_latent_shape
            : in_plan.validated.video_latent_shape;
        const int32_t target_vc = static_cast<int32_t>(final_vsh[1]);
        const int32_t target_lh = static_cast<int32_t>(final_vsh[3]);
        const int32_t target_lw = static_cast<int32_t>(final_vsh[4]);
        if (!validate_extend_compatibility(extend_ctx->info, target_vc, target_lh, target_lw, 32, 24, err)) {
            return kLatentCompatMismatchExitCode;
        }
        if (!read_latent_slice_streaming(
                extend_ctx->spec.path, extend_ctx->spec,
                extend_ctx->vid_prefix, extend_ctx->vid_shape,
                extend_ctx->aud_prefix, extend_ctx->aud_shape,
                extend_ctx->info, err)) {
            return kLatentCompatMismatchExitCode;
        }
        extend_ctx->active = true;
    }

    if (!gpu_backend_ensure_baseline(err)) return 1;

    FullModeExecutionPlan plan = in_plan;
    const auto paths = resolve_live_paths(plan.request);
    plan.request.dit_model_path = paths.dit_path;
    plan.request.qwen_model_path = paths.qwen_path;
    // NOTE: preserve plan.request.video_vae_path (empty unless user explicitly passed --video-vae)
    // so Stage D resolve_live_paths() honors --video-vae-mode (fp16 vs int8) instead of being
    // clobbered by the FP16 encoder path.
    plan.request.audio_vae_path = paths.audio_vae_path;
    plan.request.upscaler_3d_path = paths.upscaler_path;
    plan.request.tokenizer_dir = paths.tokenizer_dir;

    auto telem = std::make_shared<LiveParityTelemetry>();
    auto dit_residency = std::make_shared<SharedDitResidency>();
    dit_residency->warm_ctx = warm_ctx;
    struct DitResidencyCleanupGuard {
        std::shared_ptr<SharedDitResidency> res;
        ~DitResidencyCleanupGuard() {
            if (res && !res->persist_across_jobs()) {
                res->release_all();
            }
        }
    } dit_cleanup_guard{dit_residency};

    Tier1BridgeConfig bcfg{};
    bcfg.probe_weights_on_disk = true;
    bcfg.max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
    Tier1BridgeResult local_res{};
    Tier1BridgeResult& res = out_result ? *out_result : local_res;

    // Stage A reference encoders: prefer R9700 GPU encoders (VmmPool-staged, released before Stage A exit)
    // with explicit CPU encoder fallback when H3_FORCE_CPU_ENCODERS=1 or no HIP device is visible.
    // In --from-latent mode, VideoVAE is NOT eagerly loaded here; hooks.prepare_stage2_control_latent
    // lazily loads a local encoder only on LatentMediaCache miss when pass2_controlnet is active.
    const bool from_latent = !plan.request.from_latent_path.empty();
    const bool from_cond = !plan.request.from_cond_path.empty();
    const bool extract_rv_audio = should_extract_ref_video_audio(plan.request);
    const bool need_venc = !from_latent && (
                           (!from_cond &&
                            (!plan.request.ref_images.empty() || !plan.request.ref_videos.empty() ||
                             !plan.request.first_frame_path.empty() || !plan.request.last_frame_path.empty() ||
                             !plan.request.guides.empty() || plan.validated.controlnet_active)) ||
                           (from_cond && plan.validated.controlnet_active && plan.request.pass2_controlnet && plan.is_twopass));
    const bool need_aenc = !from_latent && !from_cond &&
                           (!plan.request.ref_audios.empty() || (extract_rv_audio && !plan.request.ref_videos.empty()));

    const char* force_cpu_env = std::getenv("H3_FORCE_CPU_ENCODERS");
    const bool force_cpu_enc = (force_cpu_env != nullptr && std::strcmp(force_cpu_env, "1") == 0);
    int hip_dev_count = 0;
    const bool use_gpu_enc = !force_cpu_enc && (hipGetDeviceCount(&hip_dev_count) == hipSuccess && hip_dev_count > 0);

    video_vae::VideoVaeEncoderGpu v_enc_gpu;
    audio_vae::AudioVaeEncoderGpu a_enc_gpu;
    video_vae::VideoVaeMultiFrameEncoderCpu v_enc_cpu;
    audio_vae::AudioVaeEncoderCpu a_enc_cpu;

    if (use_gpu_enc && (need_venc || need_aenc)) {
        if (need_venc && !v_enc_gpu.load(paths.video_vae_enc_path, err)) return 1;
        if (need_aenc && !a_enc_gpu.load(paths.audio_vae_path, err)) return 1;
    } else {
        if (need_venc && !v_enc_cpu.load(paths.video_vae_enc_path, err)) return 1;
        if (need_aenc && !a_enc_cpu.load(paths.audio_vae_path, err)) return 1;
    }

    auto run_video_encode = [&](const float* ncthw, int32_t nf, int32_t h, int32_t w,
                                std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                std::string* e) -> bool {
        const auto t_enc0 = std::chrono::steady_clock::now();
        if (use_gpu_enc) {
            if (!gpu_backend_ensure_baseline(e)) return false;
            if (warm_ctx && warm_ctx->dit_currently_resident()) {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (6ULL << 30)) {
                    warm_ctx->release_gpu_residency();
                }
            }
            hipStream_t s = gpu_backend_compute_stream();
            if (s == nullptr) {
                if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu";
                return false;
            }
            const int64_t pf0 = gpu_backend_read_pf_count();
            VmmPool& pool = gpu_backend_vmm_pool();
            bool ok = v_enc_gpu.encode_video_f32_vmm(pool, ncthw, nf, h, w, out_lat, oc, ot, oh, ow, s, e);
            ok = ok && sync_persistent_streams();
            telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
            v_enc_gpu.release_gpu();
            pool.release_stage();
            telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[STAGE-A-ENC] VideoVaeEncoderGpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                             nf, w, h, oc, ot, oh, ow, ms);
            }
            return ok;
        }
        const bool ok = v_enc_cpu.encode_video_f32(ncthw, nf, h, w, out_lat, oc, ot, oh, ow, 8, e);
        if (ok) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
            std::fprintf(stderr, "[STAGE-A-ENC] VideoVaeMultiFrameEncoderCpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                         nf, w, h, oc, ot, oh, ow, ms);
        }
        return ok;
    };

    VideoControlEncodeU8Fn run_control_video_encode_u8 = nullptr;
    if (use_gpu_enc) {
        run_control_video_encode_u8 = [&](const uint8_t* src_u8, int32_t src_t, int32_t src_h, int32_t src_w,
                                          int32_t target_f, int32_t dh, int32_t dw,
                                          int32_t cref_w, int32_t cref_h,
                                          std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                          std::string* e) -> bool {
            const auto t_enc0 = std::chrono::steady_clock::now();
            if (!gpu_backend_ensure_baseline(e)) return false;
            if (warm_ctx && warm_ctx->dit_currently_resident()) {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b < (6ULL << 30)) {
                    warm_ctx->release_gpu_residency();
                }
            }
            hipStream_t s = gpu_backend_compute_stream();
            if (s == nullptr) {
                if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu(u8)";
                return false;
            }
            const int64_t pf0 = gpu_backend_read_pf_count();
            VmmPool& pool = gpu_backend_vmm_pool();
            bool ok = v_enc_gpu.encode_control_video_u8_vmm(
                pool, src_u8, src_t, src_h, src_w, target_f, dh, dw,
                cref_w, cref_h, out_lat, oc, ot, oh, ow, s, e);
            ok = ok && sync_persistent_streams();
            telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
            v_enc_gpu.release_gpu();
            pool.release_stage();
            telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[STAGE-A-ENC] VideoVaeEncoderGpu(u8) T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                             target_f, dw, dh, oc, ot, oh, ow, ms);
            }
            return ok;
        };
    }

    bcfg.external_hook_overrides = make_gpu_parity_backend_hooks_impl(
        &res, telem, dit_residency, warm_ctx, run_video_encode, run_control_video_encode_u8, extend_ctx);

    auto run_audio_encode = [&](const float* wave_2xn, int32_t samples,
                                std::vector<float>& out_lat, int32_t& oc, int32_t& os, int32_t& ot,
                                std::string* e) -> bool {
        const auto t_enc0 = std::chrono::steady_clock::now();
        if (use_gpu_enc) {
            if (!gpu_backend_ensure_baseline(e)) return false;
            hipStream_t s = gpu_backend_compute_stream();
            if (s == nullptr) {
                if (e) *e = "Persistent compute stream is null in AudioVaeEncoderGpu";
                return false;
            }
            const int64_t pf0 = gpu_backend_read_pf_count();
            VmmPool& pool = gpu_backend_vmm_pool();
            bool ok = a_enc_gpu.encode_stereo_f32_vmm(pool, wave_2xn, 1, 2, samples, out_lat, oc, os, ot, s, e);
            ok = ok && sync_persistent_streams();
            telem->record_peak(0, gpu_backend_retained_vram_bytes() > 0);
            a_enc_gpu.release_gpu();
            pool.release_stage();
            telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[STAGE-A-ENC] AudioVaeEncoderGpu samples=%d -> [1,%d,%d,%d] in %.2f ms\n",
                             samples, oc, os, ot, ms);
            }
            return ok;
        }
        const bool ok = a_enc_cpu.encode_f32(wave_2xn, samples, out_lat, oc, os, ot, 8, e);
        if (ok) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
            std::fprintf(stderr, "[STAGE-A-ENC] AudioVaeEncoderCpu samples=%d -> [1,%d,%d,%d] in %.2f ms\n",
                         samples, oc, os, ot, ms);
        }
        return ok;
    };

    const bool audio_enc_ready = use_gpu_enc ? a_enc_gpu.is_loaded() : a_enc_cpu.is_loaded();
    LatentMediaCache media_cache({}, r9700::kDefaultCacheMaxBytes, !plan.request.no_prompt_cache);

    bcfg.external_hook_overrides.encode_ref_video_cpu = [&](
        const std::string& mpath, int32_t tw, int32_t th, int32_t max_f, bool single_img,
        EncodedRefVideoPayload& out, std::string* e) -> bool {
        const int32_t dst_w = tw > 0 ? tw : plan.validated.aligned_width;
        const int32_t dst_h = th > 0 ? th : plan.validated.aligned_height;
        LatentMediaCacheKeyInput mkin{};
        mkin.media_kind = single_img ? "ref_image" : "ref_video";
        mkin.media_path = mpath;
        mkin.vae_path = paths.video_vae_enc_path;
        mkin.target_width = single_img ? dst_w : 0;
        mkin.target_height = single_img ? dst_h : 0;
        mkin.target_frames = single_img ? 1 : std::max(1, max_f);
        mkin.extract_audio = !single_img && extract_rv_audio && audio_enc_ready;
        mkin.extra_tag = mkin.extract_audio ? paths.audio_vae_path : "";
        std::string mkey;
        if (media_cache.enabled() &&
            LatentMediaCache::compute_key(mkin, mkey, nullptr) &&
            media_cache.get_video(mkey, out, nullptr)) {
            std::fprintf(stderr, "[STAGE-A-CACHE] LatentMediaCache HIT %s [1,%lld,%lld,%lld,%lld]\n",
                         mkin.media_kind.c_str(),
                         static_cast<long long>(out.video_shape[1]),
                         static_cast<long long>(out.video_shape[2]),
                         static_cast<long long>(out.video_shape[3]),
                         static_cast<long long>(out.video_shape[4]));
            if (single_img) ++res.encoded_guide_items;
            else ++res.encoded_ref_videos;
            return true;
        }
        if (single_img) {
            video_vae::LoadedRgbImage raw{}, rsz{};
            std::vector<float> ncthw;
            int32_t oc = 0, ot = 0, oh = 0, ow = 0;
            if (!video_vae::load_image_rgb_f32_ffmpeg(mpath, raw, e) ||
                !video_vae::resize_rgb_hwc_lanczos_f32(raw, dst_w, dst_h, rsz, e) ||
                !video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz.rgb_hwc.data(), 1, dst_h, dst_w, ncthw, e) ||
                !run_video_encode(ncthw.data(), 1, dst_h, dst_w, out.video_latent, oc, ot, oh, ow, e)) return false;
            out.video_shape = {1, oc, ot, oh, ow};
            out.has_audio = false;
            out.audio_shape = {1, 32, 2, 0};
            out.audio_latent.clear();
            if (media_cache.enabled() && !mkey.empty()) {
                (void)media_cache.put_video(mkey, out, nullptr);
            }
            ++res.encoded_guide_items;
            return true;
        }
        std::vector<float> thwc, rsz_thwc, ncthw;
        int32_t ft = 0, fh = 0, fw = 0, oc = 0, ot = 0, oh = 0, ow = 0;
        if (!video_vae::load_video_frames_rgb_f32_ffmpeg(mpath, 24.0, std::max(1, max_f), thwc, ft, fh, fw, e)) return false;
        auto [sw, sh] = compute_h3_ref_video_size(fw, fh);
        const int32_t cf = ft < 5 ? 1 : (17 * ((ft - 5) / 17) + 5);
        rsz_thwc.resize(static_cast<size_t>(cf) * sh * sw * 3ULL);
        for (int32_t f = 0; f < cf; ++f) {
            std::vector<float> f_out;
            if (!video_vae::resize_rgb_hwc_bilinear_f32(thwc.data() + static_cast<size_t>(f) * fh * fw * 3ULL, fw, fh, sw, sh, f_out, e)) return false;
            std::memcpy(rsz_thwc.data() + static_cast<size_t>(f) * sh * sw * 3ULL, f_out.data(), f_out.size() * sizeof(float));
        }
        if (!video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz_thwc.data(), cf, sh, sw, ncthw, e) ||
            !run_video_encode(ncthw.data(), cf, sh, sw, out.video_latent, oc, ot, oh, ow, e)) return false;
        out.video_shape = {1, oc, ot, oh, ow};
        out.has_audio = false;
        out.audio_shape = {1, 32, 2, 0};
        out.audio_latent.clear();
        std::vector<float> pcm; int32_t nsamp = 0, ac = 0, as = 0, at_out = 0;
        if (extract_rv_audio && audio_enc_ready &&
            audio_vae::load_audio_stereo_f32_ffmpeg(mpath, 32000, pcm, nsamp, nullptr) && nsamp > 0 &&
            run_audio_encode(pcm.data(), nsamp, out.audio_latent, ac, as, at_out, nullptr)) {
            out.has_audio = true;
            out.audio_shape = {1, ac, as, at_out};
        }
        if (media_cache.enabled() && !mkey.empty()) {
            (void)media_cache.put_video(mkey, out, nullptr);
        }
        ++res.encoded_ref_videos;
        return true;
    };

    bcfg.external_hook_overrides.encode_ref_audio_cpu = [&](
        const std::string& apath, int32_t, EncodedRefAudioPayload& out, std::string* e) -> bool {
        LatentMediaCacheKeyInput akin{};
        akin.media_kind = "ref_audio";
        akin.media_path = apath;
        akin.vae_path = paths.audio_vae_path;
        std::string akey;
        if (media_cache.enabled() &&
            LatentMediaCache::compute_key(akin, akey, nullptr) &&
            media_cache.get_audio(akey, out, nullptr)) {
            std::fprintf(stderr, "[STAGE-A-CACHE] LatentMediaCache HIT ref_audio [1,%lld,%lld,%lld]\n",
                         static_cast<long long>(out.audio_shape[1]),
                         static_cast<long long>(out.audio_shape[2]),
                         static_cast<long long>(out.audio_shape[3]));
            ++res.encoded_ref_audios;
            return true;
        }
        std::vector<float> wave;
        int32_t samples = 0, oc = 0, os = 0, ot = 0;
        if (!audio_vae::load_audio_stereo_f32_ffmpeg(apath, 32000, wave, samples, e) ||
            !run_audio_encode(wave.data(), samples, out.audio_latent, oc, os, ot, e)) return false;
        out.audio_shape = {1, oc, os, ot};
        if (media_cache.enabled() && !akey.empty()) {
            (void)media_cache.put_audio(akey, out, nullptr);
        }
        ++res.encoded_ref_audios;
        return true;
    };

    const int64_t pf_before_all = gpu_backend_read_pf_count();
    if (warm_ctx && warm_ctx->impl() && warm_ctx->impl()->resident_image_vae) {
        warm_ctx->impl()->release_image_vae(&gpu_backend_vmm_pool());
    }
    Tier1ParityBridge bridge(std::move(bcfg));
    const bool exec_ok = bridge.execute_plan(plan, res, err);
    H3ControlNetGpu::release_shared_pinned_cache();
    gpu_backend_vmm_pool().release_to_idle();
    const int64_t pf_after_all = gpu_backend_read_pf_count();
    const uint64_t total_pf_delta = (pf_after_all > pf_before_all)
        ? static_cast<uint64_t>(pf_after_all - pf_before_all)
        : 0ULL;

    if (!exec_ok) return 1;

    const auto& sm = res.pipeline_result.stage_metrics;
    if (sm.size() < 5) {
        if (err) *err = "Incomplete stage metrics after parity execution";
        return 1;
    }

    ReleaseManifest mf{};
    mf.run_id = "parity_" + std::to_string(plan.request.seed);
    mf.output_mp4_path = plan.request.out_path;
    mf.solver = plan.request.solver.empty() ? std::string("euler") : plan.request.solver;
    mf.lora_compat = plan.request.lora_compat.empty() ? std::string("exact") : plan.request.lora_compat;
    mf.pixel_format = plan.request.mux_rgb24 ? "rgb24" : "yuv420p";
    mf.pass2_controlnet = plan.validated.controlnet_active && plan.request.pass2_controlnet && plan.is_twopass;
    mf.long_take_windowed = telem->long_take_windowed_executed;
    mf.frame_qa = telem->frame_qa;
    mf.audio_qa = telem->audio_qa;

    const bool stage_a_skipped = from_latent || (from_cond && !sm[0].executed);
    StageGateMetrics ga{};
    ga.stage_id = "stage_a_qwen3vl";
    ga.stage_name = sm[0].stage_name;
    ga.precision_tag = "int8_convrot_bf16";
    ga.enabled = !stage_a_skipped;
    ga.executed = sm[0].executed;
    ga.succeeded = stage_a_skipped || sm[0].executed;
    ga.vmm_released = stage_a_skipped || sm[0].vmm_released;
    ga.elapsed_ms = stage_a_skipped ? 0.0 : std::max(1e-3, sm[0].elapsed_ms);
    ga.peak_vram_mib = stage_a_skipped
        ? 0ULL
        : std::max<uint64_t>(1ULL, telem->peak_vram_mib[0]);
    ga.vram_limit_mib = kStageABudgetLimitMiB;
    ga.vmm_post_free_mib = sm[0].post_free_delta_mib;
    ga.pf_delta = telem->pf_delta[0];

    StageGateMetrics gb{};
    gb.stage_id = "stage_b_dit";
    gb.stage_name = from_latent ? "Stage B2 DiT Refine" : (plan.is_twopass ? "Stage B1+B2 DiT Dual-Pass" : sm[1].stage_name);
    gb.precision_tag = "int8_convrot_bf16";
    gb.enabled = true;
    gb.executed = from_latent ? sm[3].executed : (sm[1].executed && (!plan.is_twopass || sm[3].executed));
    gb.succeeded = gb.executed;
    gb.vmm_released = from_latent ? sm[3].vmm_released : (sm[1].vmm_released && (!plan.is_twopass || sm[3].vmm_released));
    gb.elapsed_ms = std::max(1e-3, (from_latent ? 0.0 : sm[1].elapsed_ms) + (plan.is_twopass ? sm[3].elapsed_ms : 0.0));
    gb.max_elapsed_ms = 3600000.0;
    gb.peak_vram_mib = std::max<uint64_t>(1ULL, telem->peak_vram_mib[1]);
    gb.vram_limit_mib = kStageBBudgetLimitMiB;
    gb.vmm_post_free_mib = std::max<uint64_t>(sm[1].post_free_delta_mib, plan.is_twopass ? sm[3].post_free_delta_mib : uint64_t{0});
    gb.pf_delta = telem->pf_delta[1];

    StageGateMetrics gc{};
    gc.stage_id = "stage_c_upscaler3d";
    gc.stage_name = sm[2].stage_name;
    gc.precision_tag = "bf16";
    gc.enabled = plan.is_twopass;
    gc.executed = sm[2].executed;
    gc.succeeded = !plan.is_twopass || sm[2].executed;
    gc.vmm_released = !plan.is_twopass || sm[2].vmm_released;
    gc.elapsed_ms = plan.is_twopass ? std::max(1e-3, sm[2].elapsed_ms) : 0.0;
    gc.peak_vram_mib = plan.is_twopass
        ? std::max<uint64_t>(1ULL, telem->peak_vram_mib[2])
        : 0ULL;
    gc.vram_limit_mib = kStageCBudgetLimitMiB;
    gc.vmm_post_free_mib = sm[2].post_free_delta_mib;
    gc.pf_delta = telem->pf_delta[2];

    const bool decode_on = plan.request.decode_enabled;
    StageGateMetrics gd{};
    gd.stage_id = "stage_d_vae_mux";
    gd.stage_name = sm[4].stage_name;
    gd.precision_tag = telem->video_vae_dec_is_int8 ? "int8_convrot_fp32_audio" : "fp16_video_fp32_audio";
    gd.enabled = decode_on;
    gd.executed = sm[4].executed;
    gd.succeeded = !decode_on || sm[4].executed;
    gd.vmm_released = !decode_on || sm[4].vmm_released;
    gd.elapsed_ms = decode_on ? std::max(1e-3, sm[4].elapsed_ms) : 0.0;
    gd.max_elapsed_ms = 1200000.0;
    gd.peak_vram_mib = decode_on ? std::max<uint64_t>(1ULL, telem->peak_vram_mib[3]) : 0ULL;
    gd.vram_limit_mib = kStageDBudgetLimitMiB;
    gd.vmm_post_free_mib = decode_on ? sm[4].post_free_delta_mib : 0ULL;
    gd.pf_delta = telem->pf_delta[3];

    std::fprintf(stderr,
                 "[STAGE-METRICS] A=%.3fms B1=%.3fms C=%.3fms B2=%.3fms D=%.3fms | raw_peak_vram_mib: A=%llu B=%llu C=%llu D=%llu card_peak=%llu\n",
                 sm[0].elapsed_ms, sm[1].elapsed_ms, sm[2].elapsed_ms, sm[3].elapsed_ms, sm[4].elapsed_ms,
                 static_cast<unsigned long long>(telem->peak_vram_mib[0]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[1]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[2]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[3]),
                 static_cast<unsigned long long>(telem->total_card_peak_mib));

    const uint64_t stage_pf_sum = ga.pf_delta + gb.pf_delta + gc.pf_delta + gd.pf_delta;
    if (total_pf_delta > stage_pf_sum) {
        gd.pf_delta += (total_pf_delta - stage_pf_sum);
    }
    mf.stages = {ga, gb, gc, gd};

    const bool gate_ok = finalize_release_manifest(mf);
    const std::string manifest_path = plan.request.out_path + ".manifest.json";
    if (!write_release_manifest_atomic(manifest_path, mf, err)) return 1;

    if (total_pf_delta > 0 || mf.gate.total_pf_delta > 0) {
        const uint64_t bad_pf = std::max(total_pf_delta, mf.gate.total_pf_delta);
        std::fprintf(stderr, "[FATAL] R9700 GPU page fault delta != 0 (PF_DELTA=%llu)\n",
                     static_cast<unsigned long long>(bad_pf));
        if (err) *err = "GPU page fault detected during parity render: PF_DELTA=" + std::to_string(bad_pf);
        return 1;
    }
    if (!gate_ok) {
        if (err) {
            *err = "Release manifest gate failed: " +
                   (mf.gate.reasons.empty() ? std::string("unknown") : mf.gate.reasons.front());
        }
        return 1;
    }
    return kExitOk;
}

namespace {

struct BatchManifestJsonItem {
    std::string prompt;
    std::string negative_prompt;
    std::vector<std::string> ref_images;
    std::string control_video;
    std::string out_cond;
    int32_t width = 0;
    int32_t height = 0;
    int32_t frames = 0;
    int64_t seed = 0;
    bool has_negative_prompt = false;
    bool has_width = false;
    bool has_height = false;
    bool has_frames = false;
    bool has_seed = false;
};

class MiniJsonLineParser {
public:
    explicit MiniJsonLineParser(std::string_view sv) : s_(sv) {}

    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    bool eof() const { return p_ >= s_.size(); }

    bool parse_string(std::string& out, std::string* err) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != '"') {
            if (err) *err = "expected JSON string";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) {
                    if (err) *err = "unterminated JSON escape";
                    return false;
                }
                const char esc = s_[p_++];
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
                        if (p_ + 4 > s_.size()) {
                            if (err) *err = "short \\u escape in JSON string";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[p_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + (h - 'a'));
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + (h - 'A'));
                            else {
                                if (err) *err = "invalid hex in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        out.push_back(esc);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "unterminated JSON string";
        return false;
    }

    bool parse_int64(int64_t& out, std::string* err) {
        skip_ws();
        const size_t start = p_;
        if (p_ < s_.size() && (s_[p_] == '-' || s_[p_] == '+')) ++p_;
        while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        if (p_ == start || (p_ == start + 1 && (s_[start] == '-' || s_[start] == '+'))) {
            if (err) *err = "expected JSON integer";
            return false;
        }
        try {
            out = std::stoll(std::string(s_.substr(start, p_ - start)));
        } catch (...) {
            if (err) *err = "invalid JSON integer";
            return false;
        }
        return true;
    }

    bool parse_string_array(std::vector<std::string>& out, std::string* err) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != '[') {
            if (err) *err = "expected JSON array";
            return false;
        }
        ++p_;
        out.clear();
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') {
            ++p_;
            return true;
        }
        while (p_ < s_.size()) {
            std::string elem;
            if (!parse_string(elem, err)) return false;
            out.push_back(std::move(elem));
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                return true;
            }
            if (err) *err = "expected ',' or ']' in JSON string array";
            return false;
        }
        if (err) *err = "unterminated JSON array";
        return false;
    }

    bool skip_value(std::string* err) {
        skip_ws();
        if (p_ >= s_.size()) {
            if (err) *err = "unexpected EOF in JSON value";
            return false;
        }
        const char c = s_[p_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
            while (p_ < s_.size()) {
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (p_ >= s_.size() || s_[p_] != ':') { if (err) *err = "expected ':'"; return false; }
                ++p_;
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
                if (err) *err = "expected ',' or '}'";
                return false;
            }
            if (err) *err = "unterminated JSON object";
            return false;
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
            while (p_ < s_.size()) {
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
                if (err) *err = "expected ',' or ']'";
                return false;
            }
            if (err) *err = "unterminated JSON array";
            return false;
        }
        if (s_.substr(p_, 4) == "true") { p_ += 4; return true; }
        if (s_.substr(p_, 5) == "false") { p_ += 5; return true; }
        if (s_.substr(p_, 4) == "null") { p_ += 4; return true; }
        const size_t start = p_;
        while (p_ < s_.size() &&
               (std::isdigit(static_cast<unsigned char>(s_[p_])) ||
                s_[p_] == '-' || s_[p_] == '+' || s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
        }
        if (p_ == start) {
            if (err) *err = "invalid JSON value";
            return false;
        }
        return true;
    }

    bool parse_batch_item(BatchManifestJsonItem& out, std::string* err) {
        out = BatchManifestJsonItem{};
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != '{') {
            if (err) *err = "JSONL line must be a JSON object";
            return false;
        }
        ++p_;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') {
            ++p_;
            return true;
        }
        while (p_ < s_.size()) {
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') {
                if (err) *err = "expected ':' after JSON key";
                return false;
            }
            ++p_;
            skip_ws();
            if (key == "prompt") {
                if (!parse_string(out.prompt, err)) return false;
            } else if (key == "negative_prompt") {
                if (p_ < s_.size() && s_.substr(p_, 4) == "null") {
                    p_ += 4;
                } else {
                    if (!parse_string(out.negative_prompt, err)) return false;
                    out.has_negative_prompt = true;
                }
            } else if (key == "ref_images") {
                if (p_ < s_.size() && s_.substr(p_, 4) == "null") {
                    p_ += 4;
                } else if (!parse_string_array(out.ref_images, err)) {
                    return false;
                }
            } else if (key == "control_video" || key == "control_video_path") {
                if (p_ < s_.size() && s_.substr(p_, 4) == "null") {
                    p_ += 4;
                } else if (!parse_string(out.control_video, err)) {
                    return false;
                }
            } else if (key == "out_cond" || key == "save_cond") {
                if (p_ < s_.size() && s_.substr(p_, 4) == "null") {
                    p_ += 4;
                } else if (!parse_string(out.out_cond, err)) {
                    return false;
                }
            } else if (key == "width") {
                int64_t v = 0;
                if (!parse_int64(v, err)) return false;
                out.width = static_cast<int32_t>(v);
                out.has_width = true;
            } else if (key == "height") {
                int64_t v = 0;
                if (!parse_int64(v, err)) return false;
                out.height = static_cast<int32_t>(v);
                out.has_height = true;
            } else if (key == "frames") {
                int64_t v = 0;
                if (!parse_int64(v, err)) return false;
                out.frames = static_cast<int32_t>(v);
                out.has_frames = true;
            } else if (key == "seed") {
                int64_t v = 0;
                if (!parse_int64(v, err)) return false;
                out.seed = v;
                out.has_seed = true;
            } else {
                if (!skip_value(err)) return false;
            }
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                skip_ws();
                if (!eof()) {
                    if (err) *err = "trailing characters after JSON object";
                    return false;
                }
                return true;
            }
            if (err) *err = "expected ',' or '}' in JSON object";
            return false;
        }
        if (err) *err = "unterminated JSON object";
        return false;
    }

private:
    std::string_view s_;
    size_t p_ = 0;
};

}  // namespace

int execute_stage_a_batch_manifest(
    const std::string& manifest_jsonl_path,
    const ParityCliRequest& base_req,
    StageABatchSummary* out_summary,
    std::string* err,
    ParityWarmContext* warm_ctx) {
    const auto t_start = std::chrono::steady_clock::now();
    StageABatchSummary summary{};
    auto finish_summary = [&](int code) -> int {
        summary.total_elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        if (out_summary) *out_summary = summary;
        return code;
    };

    std::lock_guard<std::mutex> serial_gpu_lock(shared_gpu_serial_mutex());
    if (!gpu_backend_ensure_baseline(err)) return finish_summary(1);
    const int64_t pf_before_all = gpu_backend_read_pf_count();

    if (manifest_jsonl_path.empty()) {
        if (err) *err = "--stage-a-batch requires a non-empty JSONL manifest path";
        return finish_summary(1);
    }
    std::ifstream ifs(manifest_jsonl_path);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open Stage A batch manifest: " + manifest_jsonl_path;
        return finish_summary(1);
    }

    const auto paths = resolve_live_paths(base_req);
    const fs::path default_out_dir = fs::path(manifest_jsonl_path).has_parent_path()
        ? fs::path(manifest_jsonl_path).parent_path()
        : fs::current_path();

    struct PreparedBatchShot {
        int32_t line_no = 0;
        int32_t item_idx = 0;
        bool ok = true;
        std::string error_msg;
        BatchManifestJsonItem json_item{};
        ParityCliRequest req{};
        FullModeExecutionPlan plan{};
        std::string out_cond_path;
        std::string pass1_ctrl_media;
        bool cn_is_inpaint = false;
        bool need_uncond = false;
        std::vector<video_vae::LoadedRgbImage> loaded_pics;
        codecs::qwen3vl::H3EncodedPrompt pos_ep{};
        codecs::qwen3vl::H3EncodedPrompt neg_ep{};
        std::string pos_key;
        std::string neg_key;
        bool pos_hit = false;
        bool neg_hit = false;
        StageACondArtifacts cond{};
    };

    std::vector<PreparedBatchShot> shots;
    std::string raw_line;
    int32_t line_no = 0;
    while (std::getline(ifs, raw_line)) {
        ++line_no;
        std::string_view sv(raw_line);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        if (sv.empty() || sv.front() == '#') continue;

        PreparedBatchShot shot{};
        shot.line_no = line_no;
        shot.item_idx = static_cast<int32_t>(shots.size());
        std::string parse_err;
        MiniJsonLineParser jp(sv);
        if (!jp.parse_batch_item(shot.json_item, &parse_err)) {
            shot.ok = false;
            shot.error_msg = "line " + std::to_string(line_no) + ": " + parse_err;
            shots.push_back(std::move(shot));
            continue;
        }
        if (shot.json_item.prompt.empty()) {
            shot.ok = false;
            shot.error_msg = "line " + std::to_string(line_no) + ": missing required 'prompt' field";
            shots.push_back(std::move(shot));
            continue;
        }

        shot.req = base_req;
        shot.req.dit_model_path = paths.dit_path;
        shot.req.qwen_model_path = paths.qwen_path;
        shot.req.audio_vae_path = paths.audio_vae_path;
        shot.req.upscaler_3d_path = paths.upscaler_path;
        shot.req.tokenizer_dir = paths.tokenizer_dir;
        shot.req.prompt = shot.json_item.prompt;
        if (shot.json_item.has_negative_prompt) {
            shot.req.negative_prompt = shot.json_item.negative_prompt;
        }
        shot.req.ref_images = shot.json_item.ref_images;
        if (!shot.json_item.control_video.empty()) {
            shot.req.control_video_path = shot.json_item.control_video;
        }
        if (shot.json_item.has_width && shot.json_item.width > 0) {
            shot.req.width = shot.json_item.width;
            shot.req.width_explicit = true;
        }
        if (shot.json_item.has_height && shot.json_item.height > 0) {
            shot.req.height = shot.json_item.height;
            shot.req.height_explicit = true;
        }
        if (shot.json_item.has_frames && shot.json_item.frames > 0) {
            shot.req.frames = shot.json_item.frames;
            shot.req.frames_explicit = true;
        }
        if (shot.json_item.has_seed) {
            shot.req.seed = shot.json_item.seed;
        }
        if (!shot.req.ref_images.empty() && !shot.req.mode_explicit &&
            shot.req.mode == H3GenerationMode::T2VA) {
            shot.req.mode = H3GenerationMode::Ref2VA;
        }
        // Batch Stage A strictly excludes 1088p Pass-2 ControlNet pre-encoding until director approval.
        shot.req.pass2_controlnet = false;
        shot.req.from_cond_path.clear();
        shot.req.from_latent_path.clear();
        shot.req.save_latent_path.clear();
        if (!shot.json_item.out_cond.empty()) {
            shot.out_cond_path = shot.json_item.out_cond;
        } else {
            shot.out_cond_path = (default_out_dir / ("shot_" + std::to_string(shot.item_idx) + ".cond.safetensors")).string();
        }
        shot.req.save_cond_path = shot.out_cond_path;

        std::string plan_err;
        if (!build_full_mode_execution_plan(shot.req, shot.plan, &plan_err)) {
            shot.ok = false;
            shot.error_msg = "line " + std::to_string(line_no) + ": plan failed: " + plan_err;
        } else {
            shot.cn_is_inpaint = (shot.req.control_mode == H3ControlNetMode::Inpaint) ||
                                 !shot.req.control_inpaint_mask_path.empty();
            shot.pass1_ctrl_media = !shot.req.control_video_path.empty()
                ? shot.req.control_video_path
                : shot.req.control_image_path;
            const auto& val = shot.plan.validated;
            shot.need_uncond = val.cfg_plan.enabled ||
                               (val.twopass_plan.has_value() && val.twopass_plan->stage2_cfg_plan.enabled);
        }
        shots.push_back(std::move(shot));
    }
    summary.total_items = static_cast<int32_t>(shots.size());
    if (shots.empty()) {
        if (err) *err = "Stage A batch manifest contains zero items: " + manifest_jsonl_path;
        return finish_summary(1);
    }

    // Load tokenizer once (CPU-only).
    codecs::qwen3vl::QwenBPETokenizer local_tok;
    const codecs::qwen3vl::QwenBPETokenizer* tok_ptr = nullptr;
    if (warm_ctx && warm_ctx->impl()) {
        auto* wimpl = warm_ctx->impl();
        if (!wimpl->tokenizer.is_loaded() || wimpl->resolved_tokenizer_dir != paths.tokenizer_dir) {
            if (!wimpl->tokenizer.load(paths.tokenizer_dir, true, err)) return finish_summary(1);
            wimpl->resolved_tokenizer_dir = paths.tokenizer_dir;
        }
        tok_ptr = &wimpl->tokenizer;
    } else {
        if (!local_tok.load(paths.tokenizer_dir, true, err)) return finish_summary(1);
        tok_ptr = &local_tok;
    }
    const auto& tok = *tok_ptr;

    // Resolve optional Qwen3VLPromptCache.
    const bool cache_enabled = !base_req.no_prompt_cache && (!warm_ctx || warm_ctx->prompt_cache_enabled());
    std::unique_ptr<codecs::qwen3vl::Qwen3VLPromptCache> local_cache;
    codecs::qwen3vl::Qwen3VLPromptCache* cache = nullptr;
    if (cache_enabled) {
        const std::string cdir = resolve_prompt_cache_dir_path(base_req, warm_ctx);
        if (warm_ctx && warm_ctx->prompt_cache_enabled() && warm_ctx->prompt_cache_dir() == cdir) {
            cache = warm_ctx->impl()->ensure_prompt_cache(cdir);
        } else if (!cdir.empty()) {
            local_cache = std::make_unique<codecs::qwen3vl::Qwen3VLPromptCache>(cdir);
            cache = local_cache.get();
        }
    }

    // Phase 1: CPU image resize, tokenization, and PromptCache lookup across all shots.
    bool any_qwen_miss = false;
    int32_t max_seq_len = 0;
    int32_t max_vis_patches = 0;
    for (auto& shot : shots) {
        if (!shot.ok) continue;
        const auto& req = shot.req;
        const auto& val = shot.plan.validated;
        shot.loaded_pics.resize(req.ref_images.size());
        std::vector<codecs::qwen3vl::H3RefConditionInput> ref_items;
        ref_items.reserve(req.ref_images.size());
        for (size_t i = 0; i < req.ref_images.size(); ++i) {
            video_vae::LoadedRgbImage raw_pic{};
            std::string img_err;
            if (!video_vae::load_image_rgb_f32_ffmpeg(req.ref_images[i], raw_pic, &img_err)) {
                shot.ok = false;
                shot.error_msg = "line " + std::to_string(shot.line_no) + ": load ref_image failed: " + img_err;
                break;
            }
            int32_t src_w = raw_pic.width;
            int32_t src_h = raw_pic.height;
            if (req.ref_image_size_px > 0) {
                const double scale = static_cast<double>(req.ref_image_size_px) /
                                     static_cast<double>(std::max<int32_t>(1, std::max(raw_pic.width, raw_pic.height)));
                src_w = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.width * scale)));
                src_h = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.height * scale)));
            }
            const auto [rw, rh] = compute_h3_ref_image_size(
                src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);
            if (!video_vae::resize_rgb_hwc_lanczos_f32(raw_pic, rw, rh, shot.loaded_pics[i], &img_err)) {
                shot.ok = false;
                shot.error_msg = "line " + std::to_string(shot.line_no) + ": resize ref_image failed: " + img_err;
                break;
            }
            codecs::qwen3vl::H3RefConditionInput ci{};
            ci.kind = codecs::qwen3vl::H3RefKind::Image;
            ci.rgb_hwc = shot.loaded_pics[i].rgb_hwc.data();
            ci.num_frames = 1;
            ci.height = shot.loaded_pics[i].height;
            ci.width = shot.loaded_pics[i].width;
            ci.channels = 3;
            ref_items.push_back(std::move(ci));
        }
        if (!shot.ok) continue;

        shot.pos_ep = tok.encode_h3(req.prompt, ref_items);
        if (shot.need_uncond) {
            shot.neg_ep = tok.encode_h3(req.negative_prompt, {});
        }

        codecs::qwen3vl::CachedPromptEmbedding pos_cached{}, neg_cached{};
        codecs::qwen3vl::PromptCacheKeyInput kin{};
        kin.model_path = paths.qwen_path;
        kin.prompt = req.prompt;
        for (const auto& p : req.ref_images) { kin.ref_paths.push_back(p); kin.ref_kinds.push_back(0); }
        kin.extra_tag = build_encoded_prompt_extra_tag(shot.pos_ep, "pos");
        if (codecs::qwen3vl::Qwen3VLPromptCache::compute_cache_key(kin, shot.pos_key, nullptr)) {
            shot.cond.prompt_cache_key = shot.pos_key;
            if (cache) {
                shot.pos_hit = cache->get(shot.pos_key, pos_cached, nullptr) &&
                               pos_cached.seq_len == static_cast<int32_t>(shot.pos_ep.expanded_token_ids.size()) &&
                               !pos_cached.text_embeds_bf16.empty();
            }
        }
        if (shot.pos_hit) {
            shot.cond.text_tokens = pos_cached.seq_len;
            shot.cond.text_dim = pos_cached.hidden_size;
            shot.cond.text_token_tags = shot.pos_ep.token_tags;
            shot.cond.text_embed_bf16 = std::move(pos_cached.text_embeds_bf16);
        } else {
            any_qwen_miss = true;
            max_seq_len = std::max<int32_t>(max_seq_len, static_cast<int32_t>(shot.pos_ep.expanded_token_ids.size()));
            int32_t tp = 0;
            for (const auto& sp : shot.pos_ep.vision_spans) {
                tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
            }
            max_vis_patches = std::max<int32_t>(max_vis_patches, tp);
        }

        if (shot.need_uncond) {
            codecs::qwen3vl::PromptCacheKeyInput nkin{};
            nkin.model_path = paths.qwen_path;
            nkin.prompt = req.negative_prompt;
            nkin.extra_tag = build_encoded_prompt_extra_tag(shot.neg_ep, "neg");
            if (codecs::qwen3vl::Qwen3VLPromptCache::compute_cache_key(nkin, shot.neg_key, nullptr)) {
                shot.cond.neg_prompt_cache_key = shot.neg_key;
                if (cache) {
                    shot.neg_hit = cache->get(shot.neg_key, neg_cached, nullptr) &&
                                   neg_cached.seq_len == static_cast<int32_t>(shot.neg_ep.expanded_token_ids.size()) &&
                                   !neg_cached.text_embeds_bf16.empty();
                }
            }
            if (shot.neg_hit) {
                shot.cond.neg_text_tokens = neg_cached.seq_len;
                shot.cond.neg_text_dim = neg_cached.hidden_size;
                shot.cond.neg_text_token_tags = shot.neg_ep.token_tags;
                shot.cond.neg_text_embed_bf16 = std::move(neg_cached.text_embeds_bf16);
            } else {
                any_qwen_miss = true;
                max_seq_len = std::max<int32_t>(max_seq_len, static_cast<int32_t>(shot.neg_ep.expanded_token_ids.size()));
                int32_t tp = 0;
                for (const auto& sp : shot.neg_ep.vision_spans) {
                    tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
                }
                max_vis_patches = std::max<int32_t>(max_vis_patches, tp);
            }
        }
    }

    // Phase 2: Single resident Qwen3-VL + AssetVisionCache GPU pass across all uncached shots.
    if (any_qwen_miss) {
        if (warm_ctx && warm_ctx->dit_currently_resident()) {
            warm_ctx->release_gpu_residency();
        }
        hipStream_t s = gpu_backend_compute_stream();
        if (s == nullptr) {
            if (err) *err = "Persistent compute stream is null in execute_stage_a_batch_manifest";
            return finish_summary(1);
        }
        codecs::qwen3vl::Qwen3VLAssetVisionCache asset_cache;
        codecs::qwen3vl::Qwen3VLEncoder qwen;
        qwen.set_drop_pagecache_on_release(!base_req.keep_qwen_pagecache);
        qwen.set_asset_vision_cache(&asset_cache);
        qwen.set_asset_vision_cache_enabled(cache_enabled);
        qwen.set_prefix_kv_cache_enabled(true);

        codecs::qwen3vl::Qwen3VLEncoderLimits lim{};
        lim.max_seq_len = std::max<int32_t>(128, ((max_seq_len + 127) / 128) * 128);
        lim.max_vision_patches = (max_vis_patches > 0) ? (((max_vis_patches + 3) / 4) * 4) : 0;
        if (!qwen.open_and_probe(paths.qwen_path, lim, err)) return finish_summary(1);

        VmmPool& pool = gpu_backend_vmm_pool();
        if (!qwen.load_stage_a(pool, s, err)) {
            qwen.release_stage_a(pool);
            (void)gpu_backend_release_and_measure_delta_mib("A_batch_qwen");
            return finish_summary(1);
        }
        std::fprintf(stderr,
                     "[STAGE-A-BATCH] Resident Qwen3-VL loaded (shots=%zu max_seq=%d max_vis_patches=%d)\n",
                     shots.size(), lim.max_seq_len, lim.max_vision_patches);

        for (auto& shot : shots) {
            if (!shot.ok) continue;
            if (!shot.pos_hit) {
                codecs::qwen3vl::Qwen3VLEncoderOutput qo_pos{};
                std::string enc_err;
                if (!qwen.encode(shot.pos_ep, qo_pos, s, &enc_err, /*populate_hidden_f32=*/false) ||
                    !sync_persistent_streams()) {
                    shot.ok = false;
                    shot.error_msg = "line " + std::to_string(shot.line_no) + ": Qwen3-VL pos encode failed: " + enc_err;
                    continue;
                }
                shot.cond.text_tokens = qo_pos.seq_len;
                shot.cond.text_dim = qo_pos.hidden_size;
                shot.cond.text_token_tags = shot.pos_ep.token_tags;
                shot.cond.text_embed_bf16.resize(qo_pos.hidden_bf16.size());
                std::memcpy(shot.cond.text_embed_bf16.data(), qo_pos.hidden_bf16.data(), qo_pos.hidden_bf16.size() * 2);
                if (cache && !shot.pos_key.empty()) {
                    codecs::qwen3vl::CachedPromptEmbedding ent{};
                    ent.cache_key_hex = shot.pos_key;
                    ent.seq_len = shot.cond.text_tokens;
                    ent.hidden_size = shot.cond.text_dim;
                    ent.text_embeds_bf16 = shot.cond.text_embed_bf16;
                    ent.token_tags = shot.cond.text_token_tags;
                    (void)cache->put(ent, nullptr);
                }
            }
            if (shot.need_uncond && !shot.neg_hit) {
                codecs::qwen3vl::Qwen3VLEncoderOutput qo_neg{};
                std::string enc_err;
                if (!qwen.encode(shot.neg_ep, qo_neg, s, &enc_err, /*populate_hidden_f32=*/false) ||
                    !sync_persistent_streams()) {
                    shot.ok = false;
                    shot.error_msg = "line " + std::to_string(shot.line_no) + ": Qwen3-VL neg encode failed: " + enc_err;
                    continue;
                }
                shot.cond.neg_text_tokens = qo_neg.seq_len;
                shot.cond.neg_text_dim = qo_neg.hidden_size;
                shot.cond.neg_text_token_tags = shot.neg_ep.token_tags;
                shot.cond.neg_text_embed_bf16.resize(qo_neg.hidden_bf16.size());
                std::memcpy(shot.cond.neg_text_embed_bf16.data(), qo_neg.hidden_bf16.data(), qo_neg.hidden_bf16.size() * 2);
                if (cache && !shot.neg_key.empty()) {
                    codecs::qwen3vl::CachedPromptEmbedding ent{};
                    ent.cache_key_hex = shot.neg_key;
                    ent.seq_len = shot.cond.neg_text_tokens;
                    ent.hidden_size = shot.cond.neg_text_dim;
                    ent.text_embeds_bf16 = shot.cond.neg_text_embed_bf16;
                    ent.token_tags = shot.cond.neg_text_token_tags;
                    (void)cache->put(ent, nullptr);
                }
            }
        }

        const auto avs = asset_cache.stats();
        summary.vision_cache_hits = static_cast<int32_t>(avs.mem_hits + avs.disk_hits);
        qwen.release_stage_a(pool);
        const uint64_t qwen_delta = gpu_backend_release_and_measure_delta_mib("A_batch_qwen");
        std::fprintf(stderr,
                     "[STAGE-A-BATCH] Qwen3-VL released (vision_hits=%d mem=%llu disk=%llu misses=%llu, vmm_delta=%llu MiB)\n",
                     summary.vision_cache_hits,
                     static_cast<unsigned long long>(avs.mem_hits),
                     static_cast<unsigned long long>(avs.disk_hits),
                     static_cast<unsigned long long>(avs.misses),
                     static_cast<unsigned long long>(qwen_delta));
        if (qwen_delta > kParityVmmPostFreeGateMiB) {
            if (err) {
                *err = "Stage A batch Qwen3-VL VMM post-free residual exceeded 32 MiB gate: " +
                       std::to_string(qwen_delta) + " MiB";
            }
            return finish_summary(1);
        }
    }

    // Release CPU vision buffers no longer needed before VideoVAE encoding.
    for (auto& shot : shots) {
        shot.loaded_pics.clear();
        shot.loaded_pics.shrink_to_fit();
    }

    // Phase 3: VideoVAE encoding for ref_images and B1 ControlNet (never 1088p Pass-2 CN).
    bool need_venc = false;
    for (const auto& shot : shots) {
        if (!shot.ok) continue;
        if (!shot.req.ref_images.empty() ||
            (shot.plan.validated.controlnet_active && !shot.pass1_ctrl_media.empty())) {
            need_venc = true;
            break;
        }
    }

    if (need_venc) {
        const char* force_cpu_env = std::getenv("H3_FORCE_CPU_ENCODERS");
        const bool force_cpu_enc = (force_cpu_env != nullptr && std::strcmp(force_cpu_env, "1") == 0);
        int hip_dev_count = 0;
        const bool use_gpu_enc = !force_cpu_enc && (hipGetDeviceCount(&hip_dev_count) == hipSuccess && hip_dev_count > 0);

        video_vae::VideoVaeEncoderGpu v_enc_gpu;
        video_vae::VideoVaeMultiFrameEncoderCpu v_enc_cpu;
        if (use_gpu_enc) {
            if (!v_enc_gpu.load(paths.video_vae_enc_path, err)) return finish_summary(1);
        } else {
            if (!v_enc_cpu.load(paths.video_vae_enc_path, err)) return finish_summary(1);
        }

        VideoEncodeFn run_video_encode = [&](const float* ncthw, int32_t nf, int32_t h, int32_t w,
                                             std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                             std::string* e) -> bool {
            if (use_gpu_enc) {
                hipStream_t s = gpu_backend_compute_stream();
                if (s == nullptr) {
                    if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu (A_batch)";
                    return false;
                }
                VmmPool& pool = gpu_backend_vmm_pool();
                bool ok = v_enc_gpu.encode_video_f32_vmm(pool, ncthw, nf, h, w, out_lat, oc, ot, oh, ow, s, e) &&
                          sync_persistent_streams();
                v_enc_gpu.release_gpu();
                pool.release_stage();
                return ok;
            }
            return v_enc_cpu.encode_video_f32(ncthw, nf, h, w, out_lat, oc, ot, oh, ow, 8, e);
        };

        VideoControlEncodeU8Fn run_control_video_encode_u8 = nullptr;
        if (use_gpu_enc) {
            run_control_video_encode_u8 = [&](const uint8_t* src_u8, int32_t src_t, int32_t src_h, int32_t src_w,
                                              int32_t target_f, int32_t dh, int32_t dw,
                                              int32_t cref_w, int32_t cref_h,
                                              std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                              std::string* e) -> bool {
                hipStream_t s = gpu_backend_compute_stream();
                if (s == nullptr) {
                    if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu(u8) (A_batch)";
                    return false;
                }
                VmmPool& pool = gpu_backend_vmm_pool();
                bool ok = v_enc_gpu.encode_control_video_u8_vmm(
                              pool, src_u8, src_t, src_h, src_w, target_f, dh, dw,
                              cref_w, cref_h, out_lat, oc, ot, oh, ow, s, e) &&
                          sync_persistent_streams();
                v_enc_gpu.release_gpu();
                pool.release_stage();
                return ok;
            };
        }

        LatentMediaCache media_cache({}, r9700::kDefaultCacheMaxBytes, !base_req.no_prompt_cache);
        for (auto& shot : shots) {
            if (!shot.ok) continue;
            const auto& req = shot.req;
            const auto& val = shot.plan.validated;

            if (!req.ref_images.empty()) {
                std::vector<std::pair<std::array<int64_t, 5>, std::vector<float>>> pic_latents;
                pic_latents.reserve(req.ref_images.size());
                for (const auto& img_path : req.ref_images) {
                    int32_t src_w = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_width;
                    int32_t src_h = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_height;
                    std::error_code fs_ec;
                    if (fs::exists(img_path, fs_ec)) {
                        int32_t pw = 0, ph = 0;
                        if (video_vae::probe_image_dimensions_ffprobe(img_path, pw, ph, nullptr) && pw > 0 && ph > 0) {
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
                    const auto [rw, rh] = compute_h3_ref_image_size(
                        src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);

                    EncodedRefVideoPayload p{};
                    LatentMediaCacheKeyInput mkin{};
                    mkin.media_kind = "ref_image";
                    mkin.media_path = img_path;
                    mkin.vae_path = paths.video_vae_enc_path;
                    mkin.target_width = rw;
                    mkin.target_height = rh;
                    mkin.target_frames = 1;
                    std::string mkey;
                    bool hit = media_cache.enabled() &&
                               LatentMediaCache::compute_key(mkin, mkey, nullptr) &&
                               media_cache.get_video(mkey, p, nullptr);
                    if (!hit) {
                        video_vae::LoadedRgbImage raw{}, rsz{};
                        std::vector<float> ncthw;
                        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
                        std::string v_err;
                        if (!video_vae::load_image_rgb_f32_ffmpeg(img_path, raw, &v_err) ||
                            !video_vae::resize_rgb_hwc_lanczos_f32(raw, rw, rh, rsz, &v_err) ||
                            !video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz.rgb_hwc.data(), 1, rh, rw, ncthw, &v_err) ||
                            !run_video_encode(ncthw.data(), 1, rh, rw, p.video_latent, oc, ot, oh, ow, &v_err)) {
                            shot.ok = false;
                            shot.error_msg = "line " + std::to_string(shot.line_no) + ": ref_image VAE encode failed: " + v_err;
                            break;
                        }
                        p.video_shape = {1, oc, ot, oh, ow};
                        p.has_audio = false;
                        if (media_cache.enabled() && !mkey.empty()) {
                            (void)media_cache.put_video(mkey, p, nullptr);
                        }
                    }
                    pic_latents.emplace_back(p.video_shape, std::move(p.video_latent));
                }
                if (!shot.ok) continue;
                std::string pack_err;
                if (!MultimodalCondPacker::pack_encoded_latents(pic_latents, {}, {}, shot.cond.mm_bundle, {1, 2, 2}, &pack_err)) {
                    shot.ok = false;
                    shot.error_msg = "line " + std::to_string(shot.line_no) + ": pack ref latents failed: " + pack_err;
                    continue;
                }
            }

            if (val.controlnet_active && !shot.pass1_ctrl_media.empty()) {
                const int32_t t_lat = std::max<int32_t>(1, static_cast<int32_t>(val.video_latent_shape[2]));
                const int32_t crop_ref_w = (shot.plan.is_twopass && val.twopass_plan.has_value())
                    ? val.twopass_plan->stage2_width
                    : val.aligned_width;
                const int32_t crop_ref_h = (shot.plan.is_twopass && val.twopass_plan.has_value())
                    ? val.twopass_plan->stage2_height
                    : val.aligned_height;
                std::string cn_err;
                if (!encode_controlnet_latent_for_canvas(
                        req, paths.video_vae_enc_path, val.aligned_width, val.aligned_height, t_lat,
                        shot.pass1_ctrl_media, shot.cn_is_inpaint, run_video_encode,
                        shot.cond.control_latent_shape, shot.cond.control_latent, &cn_err,
                        crop_ref_w, crop_ref_h, run_control_video_encode_u8)) {
                    shot.ok = false;
                    shot.error_msg = "line " + std::to_string(shot.line_no) + ": B1 ControlNet encode failed: " + cn_err;
                    continue;
                }
                shot.cond.has_control_latent = true;
            }
        }
        if (use_gpu_enc) {
            v_enc_gpu.release_gpu();
        }
        const uint64_t vae_delta = gpu_backend_release_and_measure_delta_mib("A_batch_vae");
        if (vae_delta > kParityVmmPostFreeGateMiB) {
            if (err) {
                *err = "Stage A batch VideoVAE VMM post-free residual exceeded 32 MiB gate: " +
                       std::to_string(vae_delta) + " MiB";
            }
            return finish_summary(1);
        }
    }

    // Phase 4: Persist compact .cond.safetensors artifacts (excluding B1 latents and 1088p CN).
    for (auto& shot : shots) {
        if (shot.ok) {
            H3TwoPassLatentBundle bundle{};
            pack_stage_a_cond_bundle(shot.plan, shot.cond, bundle);
            std::string save_err;
            if (!H3CondIO::save_cond_artifact(shot.out_cond_path, bundle, &save_err)) {
                shot.ok = false;
                shot.error_msg = "line " + std::to_string(shot.line_no) + ": save_cond_artifact failed: " + save_err;
            }
        }
        if (shot.ok) {
            ++summary.succeeded_items;
            summary.cond_paths.push_back(shot.out_cond_path);
        } else {
            ++summary.failed_items;
            summary.errors.push_back(shot.error_msg);
        }
    }

    const uint64_t final_delta = gpu_backend_release_and_measure_delta_mib("A_batch");
    const int64_t pf_after_all = gpu_backend_read_pf_count();
    const uint64_t total_pf_delta = (pf_after_all > pf_before_all)
        ? static_cast<uint64_t>(pf_after_all - pf_before_all)
        : 0ULL;
    std::fprintf(stderr,
                 "[STAGE-A-BATCH] Done: total=%d ok=%d failed=%d vision_hits=%d vmm_delta=%llu MiB pf_delta=%llu\n",
                 summary.total_items, summary.succeeded_items, summary.failed_items,
                 summary.vision_cache_hits,
                 static_cast<unsigned long long>(final_delta),
                 static_cast<unsigned long long>(total_pf_delta));
    if (total_pf_delta > 0) {
        if (err) *err = "GPU page fault detected during Stage A batch: PF_DELTA=" + std::to_string(total_pf_delta);
        return finish_summary(1);
    }
    if (final_delta > kParityVmmPostFreeGateMiB) {
        if (err) {
            *err = "Stage A batch VMM post-free residual exceeded 32 MiB gate: " +
                   std::to_string(final_delta) + " MiB";
        }
        return finish_summary(1);
    }
    if (summary.failed_items > 0) {
        if (err && !summary.errors.empty()) *err = summary.errors.front();
        return finish_summary(1);
    }
    return finish_summary(kExitOk);
}

int execute_multi_segment_decode_gpu(
    const MultiDecodeRequest& req,
    MultiDecodeResult* out_result,
    std::string* err)
{
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    MultiDecodeResult local_res{};
    MultiDecodeResult& res = out_result ? *out_result : local_res;
    res = MultiDecodeResult{};

    // 1) Pre-flight streaming pread probe, CRC32C, compatibility & cosine-squared stitch BEFORE GPU/model load
    std::vector<float> stitched_vid, stitched_aud;
    std::array<int32_t, 4> vid_shape{0, 0, 0, 0};
    std::array<int32_t, 3> aud_shape{0, 0, 0};
    uint32_t fps = 24, aud_hz = 40;
    int stitch_rc = 0;
    std::string stitch_err;
    if (!stitch_latent_segments_pread(
            req.segment_paths, req.verify_crc32c,
            stitched_vid, vid_shape, stitched_aud, aud_shape,
            fps, aud_hz, &stitch_rc, &stitch_err)) {
        res.exit_code = (stitch_rc != 0) ? stitch_rc : kLatentCompatMismatchExitCode;
        res.error = stitch_err;
        if (err) *err = stitch_err;
        return res.exit_code;
    }
    if (req.fps_override > 0) fps = req.fps_override;
    if (req.output_mp4_path.empty()) {
        res.exit_code = 1;
        res.error = "execute_multi_segment_decode_gpu: empty output_mp4_path";
        if (err) *err = res.error;
        return 1;
    }

    std::lock_guard<std::mutex> serial_gpu_lock(shared_gpu_serial_mutex());
    if (!gpu_backend_ensure_baseline(err)) {
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }
    hipStream_t s = gpu_backend_compute_stream();
    if (s == nullptr) {
        res.exit_code = 1;
        res.error = "Persistent compute stream is null in execute_multi_segment_decode_gpu";
        if (err) *err = res.error;
        return 1;
    }
    const int64_t pf0 = gpu_backend_read_pf_count();
    VmmPool& pool = gpu_backend_vmm_pool();
    uint64_t peak_vram_mib = 0;
    auto track_peak = [&]() {
        const uint64_t used_mib = gpu_backend_read_vram_bytes() >> 20;
        const uint64_t mapped_mib = pool.stage_mapped_bytes() >> 20;
        peak_vram_mib = std::max({peak_vram_mib, used_mib, mapped_mib});
    };

    const fs::path base(req.models_dir.empty() ? r9700::models::h3::default_models_dir() : req.models_dir);
    const std::string video_vae_path = !req.video_vae_path.empty()
        ? req.video_vae_path
        : (base / (req.video_vae_mode == "int8" ? "vae/minimax_h3_video_vae_int8_convrot.safetensors"
                                                : "vae/minimax_h3_video_vae_fp16.safetensors")).string();
    const std::string audio_vae_path = !req.audio_vae_path.empty()
        ? req.audio_vae_path
        : (base / "vae/minimax_h3_audio_vae_fp32.safetensors").string();

    // 2) AudioVAE decode (if stitched audio present)
    audio_vae::MiniMaxAudioVAE avae;
    if (!avae.probe_safetensors(audio_vae_path, err)) {
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }
    const int32_t ach = aud_shape[1];
    const int32_t at = aud_shape[2];
    const bool has_audio = (!stitched_aud.empty() && at > 0 && ach > 0);
    const int32_t ns = has_audio ? (at * avae.schema().hop_length) : 0;
    std::vector<float> pcm(static_cast<size_t>(std::max<int32_t>(2, ach)) * std::max<int32_t>(1, ns), 0.0f);
    if (has_audio) {
        const size_t aw = avae.required_weight_bytes();
        const size_t aws = avae.required_workspace_bytes(1, ach, at);
        const size_t ain = stitched_aud.size() * sizeof(float);
        const size_t aout = static_cast<size_t>(ach) * static_cast<size_t>(ns) * sizeof(float);
        bool aok = pool.allocate_stage(aw + aws + ain + aout + (16ULL << 20), err) != nullptr;
        void* daw = aok ? pool.sub_alloc(aw + 4096, 256) : nullptr;
        void* daws = aok ? pool.sub_alloc(aws + 4096, 256) : nullptr;
        auto* dain = aok ? static_cast<float*>(pool.sub_alloc(ain, 256)) : nullptr;
        auto* daout = aok ? static_cast<float*>(pool.sub_alloc(aout, 256)) : nullptr;
        aok = aok && daw && daws && dain && daout &&
              avae.upload_weights(daw, aw + 4096, s, err) &&
              pinned_h2d_once(dain, stitched_aud.data(), ain, s) &&
              avae.decode_gpu(dain, daout, 1, ach, at, daws, aws + 4096, s, err) &&
              pinned_d2h_once(pcm.data(), daout, aout, s) &&
              sync_persistent_streams();
        track_peak();
        avae.release_device();
        pool.release_stage(VmmReleasePolicy::KeepSlabsWarm);
        if (!aok) {
            res.exit_code = 1;
            if (err) res.error = *err;
            return 1;
        }
    }

    // 3) VideoVAE Causal Temporal Tiling decode (chunk <= 7 latents, VRAM strictly < 15.0 GiB)
    video_vae::VideoVAE vae;
    if (!vae.load_and_probe(video_vae_path, err)) {
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }
    const int32_t vz_c = vid_shape[0];
    const int32_t vz_t = vid_shape[1];
    const int32_t vz_h = vid_shape[2];
    const int32_t vz_w = vid_shape[3];
    const int32_t expected_frames = video_vae::compute_decoded_frame_count(
        vz_t, vae.config().patch_size_t, vae.config().clip_length, vae.config().token_drop, 0);
    const int32_t expected_oh = vz_h * vae.config().patch_size;
    const int32_t expected_ow = vz_w * vae.config().patch_size;
    const double vid_sec = static_cast<double>(expected_frames) / static_cast<double>(fps);
    const double aud_sec = has_audio ? (static_cast<double>(at) / static_cast<double>(aud_hz)) : vid_sec;
    const double drift_ms = (aud_sec - vid_sec) * 1000.0;

    std::error_code ec;
    if (fs::path(req.output_mp4_path).has_parent_path()) {
        fs::create_directories(fs::path(req.output_mp4_path).parent_path(), ec);
    }
    video_vae::StreamingMp4Muxer muxer;
    if (!muxer.open(
            expected_frames, expected_oh, expected_ow, static_cast<int32_t>(fps),
            has_audio ? pcm.data() : nullptr,
            has_audio ? ach : 0,
            has_audio ? std::max<int32_t>(1, ns) : 0,
            avae.schema().sample_rate,
            req.output_mp4_path,
            20,
            gpu_backend_dma_stream_0(),
            nullptr,
            err,
            video_vae::MuxPixelFormat::Yuv420pBt709)) {
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }

    const int32_t max_chunk_t = std::clamp(req.temporal_chunk_latents, 2, 7);
    video_vae::VideoVaeGpuSession sess;
    int32_t nf = 0, oh = 0, ow = 0;
    bool vok = video_vae::stage_video_vae_decoder_gpu(
                   vae, pool, sess, max_chunk_t, vae.config().tile_size, vae.config().tile_size, s, err) &&
               video_vae::decode_video_vae_latents_u8_stream_gpu(
                   sess, stitched_vid.data(), 1, vz_c, vz_t, vz_h, vz_w,
                   expected_frames, muxer, nf, oh, ow, s, err) &&
               sync_persistent_streams() &&
               muxer.wait_all_d2h(err);
    track_peak();
    video_vae::release_video_vae_decoder_gpu(sess);
    pool.release_to_idle();
    const uint64_t post_free_mib = gpu_backend_release_and_measure_delta_mib("MULTI_DECODE");
    const int64_t pf1 = gpu_backend_read_pf_count();
    const int64_t pf_delta = (pf1 > pf0) ? (pf1 - pf0) : 0;

    if (!vok) {
        muxer.abort();
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }
    if (!muxer.finish(err)) {
        res.exit_code = 1;
        if (err) res.error = *err;
        return 1;
    }
    if (pf_delta != 0) {
        res.exit_code = 1;
        res.error = "GPU page fault during multi-segment decode: PF_DELTA=" + std::to_string(pf_delta);
        if (err) *err = res.error;
        return 1;
    }

    res.exit_code = 0;
    res.total_vid_latents = vz_t;
    res.total_aud_latents = at;
    res.total_pixel_frames = nf > 0 ? nf : expected_frames;
    res.av_drift_ms = drift_ms;
    res.peak_vram_mib = peak_vram_mib;
    res.vmm_post_free_mib = post_free_mib;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    res.segments_merged = static_cast<int32_t>(req.segment_paths.size());
    res.chunks_decoded = (vz_t + max_chunk_t - 1) / max_chunk_t;

    std::fprintf(stderr,
                 "[MULTI-DECODE] segs=%d vid=[%d,%d,%d,%d] aud=[%d,%d,%d] frames=%d av_drift=%.3fms chunk_t=%d peak_vram=%llu MiB vmm_post_free=%llu MiB PF_DELTA=%lld elapsed=%.2fms -> %s\n",
                 res.segments_merged, vz_c, vz_t, vz_h, vz_w, aud_shape[0], ach, at,
                 res.total_pixel_frames, res.av_drift_ms, max_chunk_t,
                 static_cast<unsigned long long>(res.peak_vram_mib),
                 static_cast<unsigned long long>(res.vmm_post_free_mib),
                 static_cast<long long>(pf_delta), res.elapsed_ms, req.output_mp4_path.c_str());
    return 0;
}

}  // namespace r9700::app

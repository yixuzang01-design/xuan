#pragma once

#include "app/h3_multi_decode.hpp"
#include "app/h3_parity_cli_args.hpp"
#include "app/h3_stage_manager.hpp"
#include "app/h3_tier1_parity_bridge.hpp"
#include "r9700/vmm_pool.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <memory>
#include <string>

namespace r9700::app {

// Shared GPU baseline, persistent streams & VMM stage lifecycle helpers implemented in h3_full_backend.cpp.
bool gpu_backend_ensure_baseline(std::string* err);
VmmPool& gpu_backend_vmm_pool();
hipStream_t gpu_backend_compute_stream();
hipStream_t gpu_backend_dma_stream_0();
hipStream_t gpu_backend_dma_stream_1();
uint64_t gpu_backend_read_vram_bytes();
uint64_t gpu_backend_vram_base_bytes();
void gpu_backend_set_retained_vram_bytes(uint64_t bytes);
uint64_t gpu_backend_retained_vram_bytes();
int64_t gpu_backend_read_pf_count();
uint64_t gpu_backend_release_and_measure_delta_mib(const std::string& stage_code);

// Server-lifetime warm residency context owned on the single serial GPU worker thread.
// Holds pre-loaded QwenBPETokenizer, persistent Qwen3VLPromptCache (RAM LRU + disk),
// and optional --resident-dit H3Model persistent weight residency with automatic
// Stage-A cache-miss eviction.
struct ParityWarmContextOptions {
    std::string models_dir;
    std::string tokenizer_dir;
    std::string prompt_cache_dir;
    bool no_prompt_cache = false;
    bool resident_dit = false;
    bool keep_image_vae_resident = true; // v0.6.0 Wave 2 Decision #5: co-locate H3ImageVAE with H3-Image DiT (<3.0s)
};

class ParityWarmContext {
public:
    using Options = ParityWarmContextOptions;

    explicit ParityWarmContext(Options opts = {});
    ~ParityWarmContext();

    ParityWarmContext(const ParityWarmContext&) = delete;
    ParityWarmContext& operator=(const ParityWarmContext&) = delete;

    // Pure CPU tokenizer pre-warm (zero GPU calls).
    bool prewarm_tokenizer(std::string* err = nullptr);

    // Releases any resident GPU DiT weights and resets retained VRAM baseline to 0.
    void release_gpu_residency() noexcept;

    bool resident_dit_enabled() const noexcept;
    bool dit_currently_resident() const noexcept;
    uint64_t resident_dit_vram_bytes() const noexcept;
    bool prompt_cache_enabled() const noexcept;
    const std::string& prompt_cache_dir() const noexcept;
    std::string stage_status_json() const;
    std::string active_dit_model_path() const;

    struct Impl;
    Impl* impl() noexcept { return impl_.get(); }
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// Creates real R9700 GPU TwoPassBackendHooks (Stage A Qwen3-VL + Audio/Video Ref Encoders ->
// Stage B1 DiT -> Stage C 3D 2x Upscaler -> Stage B2 1088p Turbo LoRA DiT -> Stage D VAE + MP4 Mux).
TwoPassBackendHooks make_gpu_parity_backend_hooks(Tier1BridgeResult* trace_sink = nullptr);

// Executes a validated FullModeExecutionPlan on the single R9700 GPU queue.
int execute_full_h3_parity_render(
    const FullModeExecutionPlan& plan,
    Tier1BridgeResult* out_result = nullptr,
    std::string* err = nullptr,
    ParityWarmContext* warm_ctx = nullptr);

// v0.5.0 --stage-a-batch <manifest.jsonl>: resident Qwen3-VL + AssetVisionCache batch pre-encoder
// writing compact .cond.safetensors artifacts (excluding 1088p CN until director approval).
struct StageABatchSummary {
    int32_t total_items = 0;
    int32_t succeeded_items = 0;
    int32_t failed_items = 0;
    int32_t vision_cache_hits = 0;
    double total_elapsed_ms = 0.0;
    std::vector<std::string> cond_paths;
    std::vector<std::string> errors;
};

int execute_stage_a_batch_manifest(
    const std::string& manifest_jsonl_path,
    const ParityCliRequest& base_req,
    StageABatchSummary* out_summary = nullptr,
    std::string* err = nullptr,
    ParityWarmContext* warm_ctx = nullptr);

// v0.5.1 Route B multi-segment .latent v2 unified streaming GPU decode
// (VideoVAE Causal Temporal Tiling <= 17 latents/chunk + AudioVAE + StreamingMp4Muxer).
int execute_multi_segment_decode_gpu(
    const MultiDecodeRequest& req,
    MultiDecodeResult* out_result = nullptr,
    std::string* err = nullptr);

}  // namespace r9700::app

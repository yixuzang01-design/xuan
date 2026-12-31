#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace r9700::app {

// ==========================================================================
// Single-GPU 32 GiB Exclusive Stage Residency & Zero-Fragment Hotswap Protocol
// ==========================================================================

enum class ActiveStage : uint8_t {
    IDLE = 0,
    TE_QWEN3VL = 1,
    DIT_VIDEO = 2,
    DIT_IMAGE = 3,
    VAE_VIDEO = 4,
    VAE_IMAGE = 5,
};

inline const char* to_string(ActiveStage stage) noexcept {
    switch (stage) {
        case ActiveStage::IDLE:       return "IDLE";
        case ActiveStage::TE_QWEN3VL: return "TE_QWEN3VL";
        case ActiveStage::DIT_VIDEO:  return "DIT_VIDEO";
        case ActiveStage::DIT_IMAGE:  return "DIT_IMAGE";
        case ActiveStage::VAE_VIDEO:  return "VAE_VIDEO";
        case ActiveStage::VAE_IMAGE:  return "VAE_IMAGE";
    }
    return "UNKNOWN";
}

struct StageResidencyPolicy {
    // R9700 32 GiB VRAM redlines
    uint64_t target_vram_ceiling_bytes = 29ULL * 1024ULL * 1024ULL * 1024ULL; // 29.0 GiB target
    uint64_t hard_vram_ceiling_bytes   = 31675383808ULL;                       // 29.5 GiB hard cap
    uint64_t max_post_free_leak_mib    = 32ULL;                                // Align with kParityVmmPostFreeGateMiB (KFD noise tolerance)
    bool allow_dit_image_residency     = true;
    bool allow_dit_video_residency     = true;
    uint32_t cond_lru_capacity         = 32;
    // v0.6.0 Wave 2: Single standby backbone <= 20.0 GiB & true non-cache guard >= 24.0 GiB (Swap == 0 B)
    uint64_t standby_pagecache_cap_bytes  = 20ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t min_non_cache_headroom_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    double psi_evict_threshold_avg10      = 0.0;
};

struct HostMemoryGuardSnapshot {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t buffers_bytes = 0;
    uint64_t cached_bytes = 0;
    uint64_t anon_pages_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t non_cache_free_bytes = 0; // MemTotal - AnonPages - Shmem - Kernel/Slab (~true non-cache headroom)
    double psi_some_avg10 = 0.0;
    bool valid = false;
};

struct StageTransitionRecord {
    ActiveStage from_stage = ActiveStage::IDLE;
    ActiveStage to_stage = ActiveStage::IDLE;
    std::string active_model_key;
    bool resident_hit = false;
    bool released_prior = false;
    uint64_t vram_before_bytes = 0;
    uint64_t vram_after_release_bytes = 0;
    uint64_t vmm_post_free_mib = 0;
    int64_t pf_delta = 0;
    double transition_ms = 0.0;
};

// Callback hooks allowing H3StageManager to orchestrate deterministic VmmPool teardown
// in both live R9700 GPU mode and pure-CPU unit tests.
struct StageTeardownHooks {
    std::function<bool(std::string* err)> sync_device;
    std::function<void()> release_vmm_blocks;
    std::function<uint64_t()> query_vram_used_bytes;
    std::function<uint64_t()> query_vram_baseline_bytes;
    std::function<int64_t()> query_pf_count;
};

} // namespace r9700::app

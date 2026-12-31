#pragma once

#include "app/stage_hotswap_protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace r9700::app {

// Thread-safe exclusive single-GPU (32 GiB R9700) stage residency & zero-fragment
// hotswap state machine. Enforces that only one ActiveStage occupies VmmPool VRAM
// at a time, allows selective DiT residency hits across same-model requests, verifies
// vmm_post_free_mib <= policy.max_post_free_leak_mib on every teardown, and tracks
// an O(1) LRU index of cached .cond keys.
class H3StageManager {
public:
    explicit H3StageManager(
        StageResidencyPolicy policy = {},
        StageTeardownHooks hooks = {});

    H3StageManager(const H3StageManager&) = delete;
    H3StageManager& operator=(const H3StageManager&) = delete;

    void set_policy(StageResidencyPolicy policy);
    void set_hooks(StageTeardownHooks hooks);
    StageResidencyPolicy policy() const;

    // Exclusive stage transition:
    //  1) If target == current_stage_ && model_key == active_model_key_ and target
    //     permits residency (DIT_IMAGE / DIT_VIDEO per policy), returns immediately
    //     with out_rec->resident_hit = true.
    //  2) Otherwise, if current_stage_ != IDLE, executes sync_device() ->
    //     release_vmm_blocks(), measures vmm_post_free_mib = floor((after - base) / 1MiB),
    //     records pf_delta and elapsed ms, and enforces vmm_post_free_mib <= max_post_free_leak_mib.
    //  3) Enters target stage and updates active_model_key_.
    bool transition_to(
        ActiveStage target,
        const std::string& model_key,
        StageTransitionRecord* out_rec = nullptr,
        std::string* err = nullptr);

    // Convenience helper equivalent to transition_to(ActiveStage::IDLE, "", out_rec, err).
    bool release_to_idle(
        StageTransitionRecord* out_rec = nullptr,
        std::string* err = nullptr);

    // O(1) .cond LRU cache key tracking bounded by policy.cond_lru_capacity.
    void record_cond_cache_access(const std::string& key);
    bool has_cond_cache_key(const std::string& key) const;
    bool evict_cond_cache_key(const std::string& key);
    void clear_cond_cache();
    size_t cond_cache_size() const;
    std::vector<std::string> cond_cache_keys_mru() const;

    ActiveStage current_stage() const;
    std::string active_model_key() const;
    uint64_t total_transitions() const;
    uint64_t resident_hits() const;
    StageTransitionRecord last_transition() const;
    std::vector<StageTransitionRecord> history() const;
    void clear_history();

    // Serializes current residency state, LRU stats, policy, and last transition
    // for h3_server /health or /v1/status exposure.
    std::string status_json() const;

    // v0.6.0 Wave 2: True non-cache host memory guard (/proc/meminfo + PSI) for Swap == 0 B.
    static HostMemoryGuardSnapshot probe_host_memory_guard() noexcept;
    bool should_evict_standby_pagecache(const HostMemoryGuardSnapshot& snap) const noexcept;
    bool advise_standby_backbone_policy(
        const std::string& active_model_path,
        const std::string& standby_model_path,
        uint64_t standby_file_bytes,
        std::string* action_out = nullptr) const;

private:
    bool is_residency_allowed_locked(ActiveStage stage) const noexcept;
    void trim_cond_lru_locked();

    mutable std::mutex mu_;
    StageResidencyPolicy policy_{};
    StageTeardownHooks hooks_{};

    ActiveStage current_stage_ = ActiveStage::IDLE;
    std::string active_model_key_;
    uint64_t total_transitions_ = 0;
    uint64_t resident_hits_ = 0;
    StageTransitionRecord last_transition_{};
    std::vector<StageTransitionRecord> history_;

    std::list<std::string> cond_lru_order_;
    std::unordered_map<std::string, std::list<std::string>::iterator> cond_lru_index_;
};

} // namespace r9700::app

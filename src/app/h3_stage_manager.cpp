#include "app/h3_stage_manager.hpp"

#include <chrono>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <utility>

namespace r9700::app {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;

uint64_t ceil_bytes_to_mib(uint64_t after_bytes, uint64_t base_bytes) noexcept {
    if (after_bytes <= base_bytes) {
        return 0;
    }
    const uint64_t diff = after_bytes - base_bytes;
    return (diff / kOneMiB) + ((diff % kOneMiB) != 0 ? 1ULL : 0ULL);
}

std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

double elapsed_ms_since(Clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

} // namespace

H3StageManager::H3StageManager(
    StageResidencyPolicy policy,
    StageTeardownHooks hooks)
    : policy_(std::move(policy))
    , hooks_(std::move(hooks))
{
}

void H3StageManager::set_policy(StageResidencyPolicy policy) {
    std::lock_guard<std::mutex> lk(mu_);
    policy_ = std::move(policy);
    trim_cond_lru_locked();
}

void H3StageManager::set_hooks(StageTeardownHooks hooks) {
    std::lock_guard<std::mutex> lk(mu_);
    hooks_ = std::move(hooks);
}

StageResidencyPolicy H3StageManager::policy() const {
    std::lock_guard<std::mutex> lk(mu_);
    return policy_;
}

bool H3StageManager::is_residency_allowed_locked(ActiveStage stage) const noexcept {
    switch (stage) {
        case ActiveStage::DIT_IMAGE:
            return policy_.allow_dit_image_residency;
        case ActiveStage::DIT_VIDEO:
            return policy_.allow_dit_video_residency;
        default:
            return false;
    }
}

void H3StageManager::trim_cond_lru_locked() {
    const size_t cap = static_cast<size_t>(policy_.cond_lru_capacity);
    while (cond_lru_order_.size() > cap) {
        const std::string& victim = cond_lru_order_.back();
        cond_lru_index_.erase(victim);
        cond_lru_order_.pop_back();
    }
}

bool H3StageManager::transition_to(
    ActiveStage target,
    const std::string& model_key,
    StageTransitionRecord* out_rec,
    std::string* err)
{
    std::lock_guard<std::mutex> lk(mu_);
    const auto t0 = Clock::now();

    StageTransitionRecord rec{};
    rec.from_stage = current_stage_;
    rec.to_stage = target;

    // 1. Check same-stage resident hit (only permitted for DIT_IMAGE / DIT_VIDEO).
    if (target == current_stage_ &&
        model_key == active_model_key_ &&
        is_residency_allowed_locked(target))
    {
        const uint64_t used = hooks_.query_vram_used_bytes ? hooks_.query_vram_used_bytes() : 0;
        rec.active_model_key = active_model_key_;
        rec.resident_hit = true;
        rec.released_prior = false;
        rec.vram_before_bytes = used;
        rec.vram_after_release_bytes = used;
        rec.vmm_post_free_mib = 0;
        rec.pf_delta = 0;
        rec.transition_ms = elapsed_ms_since(t0);

        ++total_transitions_;
        ++resident_hits_;
        last_transition_ = rec;
        history_.push_back(rec);
        if (out_rec) {
            *out_rec = rec;
        }
        return true;
    }

    // 2. Exclusive teardown of any active prior stage before entering target.
    if (current_stage_ != ActiveStage::IDLE) {
        rec.vram_before_bytes = hooks_.query_vram_used_bytes ? hooks_.query_vram_used_bytes() : 0;
        const int64_t pf_before = hooks_.query_pf_count ? hooks_.query_pf_count() : 0;

        if (hooks_.sync_device) {
            std::string sync_err;
            if (!hooks_.sync_device(&sync_err)) {
                rec.transition_ms = elapsed_ms_since(t0);
                rec.active_model_key = active_model_key_;
                last_transition_ = rec;
                history_.push_back(rec);
                if (out_rec) {
                    *out_rec = rec;
                }
                if (err) {
                    *err = "H3StageManager: sync_device failed while releasing stage " +
                           std::string(to_string(current_stage_)) +
                           (sync_err.empty() ? std::string{} : (": " + sync_err));
                }
                return false;
            }
        }

        if (hooks_.release_vmm_blocks) {
            hooks_.release_vmm_blocks();
        }

        const uint64_t vram_after = hooks_.query_vram_used_bytes ? hooks_.query_vram_used_bytes() : 0;
        const uint64_t vram_base = hooks_.query_vram_baseline_bytes ? hooks_.query_vram_baseline_bytes() : 0;
        const int64_t pf_after = hooks_.query_pf_count ? hooks_.query_pf_count() : pf_before;

        rec.released_prior = true;
        rec.vram_after_release_bytes = vram_after;
        rec.vmm_post_free_mib = ceil_bytes_to_mib(vram_after, vram_base);
        rec.pf_delta = pf_after - pf_before;

        // Prior stage blocks have been released; clear residency before leak gate.
        current_stage_ = ActiveStage::IDLE;
        active_model_key_.clear();

        if (rec.vmm_post_free_mib > policy_.max_post_free_leak_mib) {
            rec.transition_ms = elapsed_ms_since(t0);
            last_transition_ = rec;
            history_.push_back(rec);
            if (out_rec) {
                *out_rec = rec;
            }
            if (err) {
                std::ostringstream oss;
                oss << "H3StageManager: VRAM teardown leak gate failed ("
                    << to_string(rec.from_stage) << " -> " << to_string(target)
                    << "): vmm_post_free_mib=" << rec.vmm_post_free_mib
                    << " > max_post_free_leak_mib=" << policy_.max_post_free_leak_mib
                    << " (after=" << vram_after << "B, base=" << vram_base << "B)";
                *err = oss.str();
            }
            return false;
        }

        if (rec.pf_delta != 0) {
            rec.transition_ms = elapsed_ms_since(t0);
            last_transition_ = rec;
            history_.push_back(rec);
            if (out_rec) {
                *out_rec = rec;
            }
            if (err) {
                std::ostringstream oss;
                oss << "H3StageManager: GPU page fault gate failed ("
                    << to_string(rec.from_stage) << " -> " << to_string(target)
                    << "): pf_delta=" << rec.pf_delta << " != 0";
                *err = oss.str();
            }
            return false;
        }

        if (policy_.hard_vram_ceiling_bytes > 0 && vram_after > policy_.hard_vram_ceiling_bytes) {
            rec.transition_ms = elapsed_ms_since(t0);
            last_transition_ = rec;
            history_.push_back(rec);
            if (out_rec) {
                *out_rec = rec;
            }
            if (err) {
                std::ostringstream oss;
                oss << "H3StageManager: post-release VRAM " << vram_after
                    << "B exceeds hard_vram_ceiling_bytes " << policy_.hard_vram_ceiling_bytes << "B";
                *err = oss.str();
            }
            return false;
        }
    } else {
        const uint64_t used = hooks_.query_vram_used_bytes ? hooks_.query_vram_used_bytes() : 0;
        rec.vram_before_bytes = used;
        rec.vram_after_release_bytes = used;
        rec.vmm_post_free_mib = 0;
        rec.pf_delta = 0;
    }

    // 3. Enter target stage.
    current_stage_ = target;
    active_model_key_ = (target == ActiveStage::IDLE) ? std::string{} : model_key;
    rec.active_model_key = active_model_key_;
    rec.transition_ms = elapsed_ms_since(t0);

    ++total_transitions_;
    last_transition_ = rec;
    history_.push_back(rec);
    if (out_rec) {
        *out_rec = rec;
    }
    return true;
}

bool H3StageManager::release_to_idle(
    StageTransitionRecord* out_rec,
    std::string* err)
{
    return transition_to(ActiveStage::IDLE, "", out_rec, err);
}

void H3StageManager::record_cond_cache_access(const std::string& key) {
    std::lock_guard<std::mutex> lk(mu_);
    if (key.empty() || policy_.cond_lru_capacity == 0) {
        return;
    }
    auto it = cond_lru_index_.find(key);
    if (it != cond_lru_index_.end()) {
        cond_lru_order_.splice(cond_lru_order_.begin(), cond_lru_order_, it->second);
        return;
    }
    cond_lru_order_.push_front(key);
    cond_lru_index_.emplace(cond_lru_order_.front(), cond_lru_order_.begin());
    trim_cond_lru_locked();
}

bool H3StageManager::has_cond_cache_key(const std::string& key) const {
    std::lock_guard<std::mutex> lk(mu_);
    return cond_lru_index_.find(key) != cond_lru_index_.end();
}

bool H3StageManager::evict_cond_cache_key(const std::string& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = cond_lru_index_.find(key);
    if (it == cond_lru_index_.end()) {
        return false;
    }
    cond_lru_order_.erase(it->second);
    cond_lru_index_.erase(it);
    return true;
}

void H3StageManager::clear_cond_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    cond_lru_order_.clear();
    cond_lru_index_.clear();
}

size_t H3StageManager::cond_cache_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cond_lru_order_.size();
}

std::vector<std::string> H3StageManager::cond_cache_keys_mru() const {
    std::lock_guard<std::mutex> lk(mu_);
    return std::vector<std::string>(cond_lru_order_.begin(), cond_lru_order_.end());
}

ActiveStage H3StageManager::current_stage() const {
    std::lock_guard<std::mutex> lk(mu_);
    return current_stage_;
}

std::string H3StageManager::active_model_key() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_model_key_;
}

uint64_t H3StageManager::total_transitions() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_transitions_;
}

uint64_t H3StageManager::resident_hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return resident_hits_;
}

StageTransitionRecord H3StageManager::last_transition() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_transition_;
}

std::vector<StageTransitionRecord> H3StageManager::history() const {
    std::lock_guard<std::mutex> lk(mu_);
    return history_;
}

void H3StageManager::clear_history() {
    std::lock_guard<std::mutex> lk(mu_);
    history_.clear();
}

std::string H3StageManager::status_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"active_stage\":\"" << to_string(current_stage_) << "\","
        << "\"active_model_key\":\"" << escape_json_str(active_model_key_) << "\","
        << "\"total_transitions\":" << total_transitions_ << ","
        << "\"resident_hits\":" << resident_hits_ << ","
        << "\"cond_lru_size\":" << cond_lru_order_.size() << ","
        << "\"cond_lru_capacity\":" << policy_.cond_lru_capacity << ","
        << "\"cond_lru_keys\":[";
    bool first = true;
    for (const auto& k : cond_lru_order_) {
        if (!first) oss << ",";
        first = false;
        oss << "\"" << escape_json_str(k) << "\"";
    }
    oss << "],"
        << "\"policy\":{"
        << "\"target_vram_ceiling_bytes\":" << policy_.target_vram_ceiling_bytes << ","
        << "\"hard_vram_ceiling_bytes\":" << policy_.hard_vram_ceiling_bytes << ","
        << "\"max_post_free_leak_mib\":" << policy_.max_post_free_leak_mib << ","
        << "\"allow_dit_image_residency\":" << (policy_.allow_dit_image_residency ? "true" : "false") << ","
        << "\"allow_dit_video_residency\":" << (policy_.allow_dit_video_residency ? "true" : "false") << ","
        << "\"cond_lru_capacity\":" << policy_.cond_lru_capacity
        << "},"
        << "\"last_transition\":{"
        << "\"from_stage\":\"" << to_string(last_transition_.from_stage) << "\","
        << "\"to_stage\":\"" << to_string(last_transition_.to_stage) << "\","
        << "\"active_model_key\":\"" << escape_json_str(last_transition_.active_model_key) << "\","
        << "\"resident_hit\":" << (last_transition_.resident_hit ? "true" : "false") << ","
        << "\"released_prior\":" << (last_transition_.released_prior ? "true" : "false") << ","
        << "\"vram_before_bytes\":" << last_transition_.vram_before_bytes << ","
        << "\"vram_after_release_bytes\":" << last_transition_.vram_after_release_bytes << ","
        << "\"vmm_post_free_mib\":" << last_transition_.vmm_post_free_mib << ","
        << "\"pf_delta\":" << last_transition_.pf_delta << ","
        << "\"transition_ms\":" << last_transition_.transition_ms
        << "}}";
    return oss.str();
}

} // namespace r9700::app

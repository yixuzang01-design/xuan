#include "r9700/graph_lru_pool.hpp"

#include <utility>

namespace r9700 {

GraphExecLruPool::GraphExecLruPool(size_t max_entries, bool allow_capture)
    : max_entries_(max_entries), allow_capture_(allow_capture) {}

GraphExecLruPool::~GraphExecLruPool() {
    clear();
}

void GraphExecLruPool::set_allow_capture(bool allow) noexcept {
    allow_capture_ = allow;
    if (!allow_capture_) {
        clear();
    }
}

void GraphExecLruPool::set_capacity(size_t max_entries) {
    max_entries_ = max_entries;
    evict_to_capacity();
}

GraphRunner* GraphExecLruPool::find(const GraphPoolKey& key) {
    if (!allow_capture_ || max_entries_ == 0) {
        ++misses_;
        return nullptr;
    }
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return nullptr;
    }
    entries_.splice(entries_.begin(), entries_, it->second);
    ++hits_;
    return &it->second->runner;
}

GraphRunner* GraphExecLruPool::emplace(const GraphPoolKey& key, GraphRunner&& runner) {
    if (!allow_capture_ || max_entries_ == 0) {
        return nullptr;
    }
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->runner = std::move(runner);
        entries_.splice(entries_.begin(), entries_, it->second);
        return &it->second->runner;
    }
    entries_.push_front(Entry{key, std::move(runner)});
    index_[key] = entries_.begin();
    evict_to_capacity();
    return &entries_.front().runner;
}

bool GraphExecLruPool::erase(const GraphPoolKey& key) {
    auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    entries_.erase(it->second);
    index_.erase(it);
    ++invalidations_;
    return true;
}

size_t GraphExecLruPool::invalidate_mismatching_epoch(uint64_t current_epoch) {
    size_t removed = 0;
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->key.arena_epoch_digest != current_epoch) {
            index_.erase(it->key);
            it = entries_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    invalidations_ += removed;
    return removed;
}

size_t GraphExecLruPool::invalidate_matching_epoch(uint64_t stale_epoch) {
    size_t removed = 0;
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->key.arena_epoch_digest == stale_epoch) {
            index_.erase(it->key);
            it = entries_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    invalidations_ += removed;
    return removed;
}

void GraphExecLruPool::clear() noexcept {
    if (!entries_.empty()) {
        invalidations_ += entries_.size();
    }
    index_.clear();
    entries_.clear();
}

GraphPoolStats GraphExecLruPool::stats() const noexcept {
    return GraphPoolStats{
        hits_,
        misses_,
        evictions_,
        invalidations_,
        entries_.size(),
        max_entries_,
    };
}

void GraphExecLruPool::evict_to_capacity() {
    while (entries_.size() > max_entries_) {
        auto last = std::prev(entries_.end());
        index_.erase(last->key);
        entries_.erase(last);
        ++evictions_;
    }
}

} // namespace r9700

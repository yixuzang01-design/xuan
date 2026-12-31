#pragma once

#include "r9700/arena.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>

namespace r9700 {

inline uint64_t graph_key_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

struct GraphPoolKey {
    uint64_t shape_hash = 0;          // sequence geometry / window shape / mode bits
    uint64_t arena_epoch_digest = 0;  // XOR-folded StaticArena::epoch_digest() of bound arenas (anti-UAF)
    uint32_t variant_flags = 0;       // execution variant bitmask
    uint32_t aux_id = 0;              // optional segment or sub-graph index

    bool operator==(const GraphPoolKey& o) const noexcept {
        return shape_hash == o.shape_hash &&
               arena_epoch_digest == o.arena_epoch_digest &&
               variant_flags == o.variant_flags &&
               aux_id == o.aux_id;
    }
};

struct GraphPoolKeyHash {
    size_t operator()(const GraphPoolKey& k) const noexcept {
        uint64_t h = 0xcbf29ce484222325ULL;
        h = graph_key_mix(h, k.shape_hash);
        h = graph_key_mix(h, k.arena_epoch_digest);
        h = graph_key_mix(h, (static_cast<uint64_t>(k.variant_flags) << 32) | k.aux_id);
        return static_cast<size_t>(h);
    }
};

struct GraphPoolStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    size_t live_entries = 0;
    size_t capacity = 0;
};

// Model-agnostic LRU pool of instantiated GraphRunner instances keyed by shape + arena epoch digest.
// Exposes an explicit `allow_capture` master switch so eager-only backends can bypass capture with zero branching.
class GraphExecLruPool {
public:
    explicit GraphExecLruPool(size_t max_entries = 8, bool allow_capture = true);
    ~GraphExecLruPool();

    GraphExecLruPool(const GraphExecLruPool&) = delete;
    GraphExecLruPool& operator=(const GraphExecLruPool&) = delete;
    GraphExecLruPool(GraphExecLruPool&&) noexcept = default;
    GraphExecLruPool& operator=(GraphExecLruPool&&) noexcept = default;

    void set_allow_capture(bool allow) noexcept;
    bool allow_capture() const noexcept { return allow_capture_; }

    void set_capacity(size_t max_entries);
    size_t capacity() const noexcept { return max_entries_; }
    size_t size() const noexcept { return entries_.size(); }
    bool empty() const noexcept { return entries_.empty(); }

    // Lookup entry; on hit promotes to MRU and returns pointer. Returns nullptr when capture is disallowed or on miss.
    GraphRunner* find(const GraphPoolKey& key);

    // Insert or replace an instantiated GraphRunner at MRU; evicts LRU when capacity is exceeded.
    // Returns nullptr if allow_capture is false or capacity == 0.
    GraphRunner* emplace(const GraphPoolKey& key, GraphRunner&& runner);

    // Erase a single key if present.
    bool erase(const GraphPoolKey& key);

    // Invalidate entries whose arena_epoch_digest != current_epoch (anti-UAF guard after arena realloc).
    size_t invalidate_mismatching_epoch(uint64_t current_epoch);

    // Invalidate entries whose arena_epoch_digest == stale_epoch.
    size_t invalidate_matching_epoch(uint64_t stale_epoch);

    // Destroy all cached GraphRunner instances.
    void clear() noexcept;

    GraphPoolStats stats() const noexcept;

private:
    struct Entry {
        GraphPoolKey key;
        GraphRunner runner;
    };

    using EntryList = std::list<Entry>;
    void evict_to_capacity();

    size_t max_entries_ = 8;
    bool allow_capture_ = true;
    EntryList entries_;
    std::unordered_map<GraphPoolKey, EntryList::iterator, GraphPoolKeyHash> index_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t invalidations_ = 0;
};

} // namespace r9700

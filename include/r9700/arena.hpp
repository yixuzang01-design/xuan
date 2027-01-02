#pragma once
#include "r9700/types.hpp"

namespace r9700 {

struct ArenaAllocPlan {
    bool ok = false;
    bool colored = false;
    size_t offset = 0;
    size_t coloring_pad = 0;
};

// Pure CPU helpers for StaticArena large-tensor GL2 cache coloring (>= 16 MiB).
// Assigns rotating 4 KiB phase slots within a 64 KiB stride ((color_idx & 15) * 4 KiB)
// so consecutive large tensors avoid GL2 set-conflict aliasing, with strictly <= 64 KiB
// worst-case padding per large tensor and automatic fallback when arena slack is tight.
ArenaAllocPlan arena_plan_alloc(uintptr_t base_addr,
                                size_t current_offset,
                                size_t capacity,
                                size_t bytes,
                                size_t alignment,
                                uint32_t color_idx);
size_t arena_estimate_coloring_overhead(size_t num_large_tensors);

class StaticArena {
public:
    static constexpr size_t kCacheColorThreshold = 16ULL * 1024ULL * 1024ULL; // >= 16 MiB
    static constexpr size_t kCacheColorStep      = 4ULL * 1024ULL;            // 4 KiB
    static constexpr uint32_t kCacheColorCount   = 16u;                       // 16 colors
    static constexpr size_t kCacheColorStride    = kCacheColorStep * kCacheColorCount; // 64 KiB

    StaticArena() = default;
    ~StaticArena();
    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;
    StaticArena(StaticArena&& other) noexcept;
    StaticArena& operator=(StaticArena&& other) noexcept;

    bool init(size_t capacity_bytes, bool enable_cache_coloring = false);
    bool init_external_view(void* external_base, size_t capacity_bytes, bool enable_cache_coloring = false);
    void release();
    void set_cache_coloring(bool enable) noexcept { cache_coloring_enabled_ = enable; }
    bool cache_coloring_enabled() const noexcept { return cache_coloring_enabled_; }
    bool owns_memory() const noexcept { return owns_memory_; }
    void* base_ptr() const noexcept { return base_; }
    uint64_t epoch_digest() const noexcept { return epoch_digest_; }

    void* alloc(size_t bytes, size_t alignment = 256);
    size_t mark() const;
    void reset(size_t saved_mark = 0);
    size_t used() const;
    size_t capacity() const;
    uint32_t large_alloc_color_index() const { return large_alloc_color_; }
    size_t coloring_overhead_bytes() const { return coloring_overhead_bytes_; }

    // Conservative upper bound for budget estimation (<= 64 KiB per >= 16 MiB tensor).
    static size_t estimate_coloring_overhead(size_t num_large_tensors) {
        return arena_estimate_coloring_overhead(num_large_tensors);
    }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    uint32_t large_alloc_color_ = 0;
    size_t coloring_overhead_bytes_ = 0;
    bool cache_coloring_enabled_ = false;
    bool owns_memory_ = true;
    uint64_t epoch_digest_ = 0;
};

class GraphRunner {
public:
    GraphRunner() = default;
    ~GraphRunner();
    GraphRunner(const GraphRunner&) = delete;
    GraphRunner& operator=(const GraphRunner&) = delete;
    GraphRunner(GraphRunner&& other) noexcept;
    GraphRunner& operator=(GraphRunner&& other) noexcept;

    bool begin_capture(hipStream_t stream);
    bool end_capture_and_instantiate(hipStream_t stream);
    // v0.5.0 StepMegaGraph ChildGraph primitives
    bool end_capture_graph_only(hipStream_t stream);
    bool create_empty_graph();
    bool add_child_graph(const GraphRunner& child, hipGraphNode_t* out_node = nullptr,
                         const hipGraphNode_t* deps = nullptr, size_t num_deps = 0);
    bool instantiate_from_graph();
    bool launch(hipStream_t stream) const;
    bool valid() const;
    bool has_graph() const noexcept { return graph_ != nullptr; }
    hipGraph_t graph_handle() const noexcept { return graph_; }
    void reset();

private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
};

} // namespace r9700

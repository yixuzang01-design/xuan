#include "r9700/arena.hpp"

#include <atomic>
#include <limits>

namespace r9700 {

namespace {

uint64_t next_arena_epoch_digest(const void* base, size_t capacity, bool owns) noexcept {
    static std::atomic<uint64_t> s_epoch_seq{0u};
    const uint64_t seq = s_epoch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    uint64_t h = seq * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base)) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(capacity) * 0x94d049bb133111ebULL;
    h ^= owns ? 0x1ULL : 0x2ULL;
    h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27u)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31u);
    return (h != 0u) ? h : seq;
}

} // namespace

size_t arena_estimate_coloring_overhead(size_t num_large_tensors) {
    constexpr size_t kMaxPadPerTensor = StaticArena::kCacheColorStride;
    if (num_large_tensors > std::numeric_limits<size_t>::max() / kMaxPadPerTensor) {
        return std::numeric_limits<size_t>::max();
    }
    return num_large_tensors * kMaxPadPerTensor;
}

ArenaAllocPlan arena_plan_alloc(uintptr_t base_addr,
                                size_t current_offset,
                                size_t capacity,
                                size_t bytes,
                                size_t alignment,
                                uint32_t color_idx) {
    ArenaAllocPlan plan{};
    if (alignment == 0) {
        alignment = 1;
    }
    if (current_offset > capacity || current_offset > UINTPTR_MAX - base_addr) {
        return plan;
    }

    const uintptr_t cur_addr = base_addr + static_cast<uintptr_t>(current_offset);
    const uintptr_t rem = cur_addr % static_cast<uintptr_t>(alignment);
    size_t align_pad = 0;
    if (rem != 0) {
        align_pad = alignment - static_cast<size_t>(rem);
        if (current_offset > SIZE_MAX - align_pad) {
            return plan;
        }
    }
    const size_t base_aligned = current_offset + align_pad;
    if (base_aligned > capacity || bytes > capacity - base_aligned) {
        return plan;
    }

    // Apply GL2 cache coloring for large tensors (>= 16 MiB) when caller's alignment
    // is compatible with 4 KiB coloring steps. Extra padding is strictly < 64 KiB and
    // gracefully falls back to `base_aligned` if the arena has a tight fixed budget.
    if (bytes >= StaticArena::kCacheColorThreshold &&
        alignment <= StaticArena::kCacheColorStep &&
        (StaticArena::kCacheColorStep % alignment) == 0 &&
        base_aligned <= UINTPTR_MAX - base_addr) {
        constexpr size_t kStep   = StaticArena::kCacheColorStep;   // 4 KiB
        constexpr size_t kStride = StaticArena::kCacheColorStride; // 64 KiB
        const uintptr_t addr0 = base_addr + static_cast<uintptr_t>(base_aligned);
        const size_t step_rem = static_cast<size_t>(addr0 & (kStep - 1));
        const size_t step_pad = (step_rem == 0) ? 0 : (kStep - step_rem);
        if (step_pad <= UINTPTR_MAX - addr0) {
            const uintptr_t addr_4k = addr0 + static_cast<uintptr_t>(step_pad);
            const size_t cur_slot = static_cast<size_t>(addr_4k & (kStride - 1));
            const size_t desired_slot =
                static_cast<size_t>(color_idx & (StaticArena::kCacheColorCount - 1u)) * kStep;
            const size_t color_delta = (desired_slot - cur_slot) & (kStride - 1);
            const size_t extra_pad = step_pad + color_delta; // strictly < 64 KiB
            if (extra_pad <= capacity - base_aligned &&
                bytes <= capacity - (base_aligned + extra_pad)) {
                plan.ok = true;
                plan.colored = true;
                plan.offset = base_aligned + extra_pad;
                plan.coloring_pad = extra_pad;
                return plan;
            }
        }
    }

    plan.ok = true;
    plan.colored = false;
    plan.offset = base_aligned;
    plan.coloring_pad = 0;
    return plan;
}

StaticArena::~StaticArena() {
    release();
}

StaticArena::StaticArena(StaticArena&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      offset_(other.offset_),
      large_alloc_color_(other.large_alloc_color_),
      coloring_overhead_bytes_(other.coloring_overhead_bytes_),
      cache_coloring_enabled_(other.cache_coloring_enabled_),
      owns_memory_(other.owns_memory_),
      epoch_digest_(other.epoch_digest_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.large_alloc_color_ = 0;
    other.coloring_overhead_bytes_ = 0;
    other.cache_coloring_enabled_ = false;
    other.owns_memory_ = true;
    other.epoch_digest_ = 0;
}

StaticArena& StaticArena::operator=(StaticArena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        large_alloc_color_ = other.large_alloc_color_;
        coloring_overhead_bytes_ = other.coloring_overhead_bytes_;
        cache_coloring_enabled_ = other.cache_coloring_enabled_;
        owns_memory_ = other.owns_memory_;
        epoch_digest_ = other.epoch_digest_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.large_alloc_color_ = 0;
        other.coloring_overhead_bytes_ = 0;
        other.cache_coloring_enabled_ = false;
        other.owns_memory_ = true;
        other.epoch_digest_ = 0;
    }
    return *this;
}

bool StaticArena::init(size_t capacity_bytes, bool enable_cache_coloring) {
    release();
    cache_coloring_enabled_ = enable_cache_coloring;
    owns_memory_ = true;
    if (capacity_bytes == 0) {
        epoch_digest_ = next_arena_epoch_digest(nullptr, 0u, true);
        return true;
    }
    void* ptr = nullptr;
    if (hipMalloc(&ptr, capacity_bytes) != hipSuccess) {
        return false;
    }
    base_ = static_cast<uint8_t*>(ptr);
    capacity_ = capacity_bytes;
    offset_ = 0;
    large_alloc_color_ = 0;
    coloring_overhead_bytes_ = 0;
    owns_memory_ = true;
    epoch_digest_ = next_arena_epoch_digest(base_, capacity_, true);
    return true;
}

bool StaticArena::init_external_view(void* external_base, size_t capacity_bytes, bool enable_cache_coloring) {
    release();
    if (external_base == nullptr && capacity_bytes > 0u) {
        return false;
    }
    base_ = static_cast<uint8_t*>(external_base);
    capacity_ = capacity_bytes;
    offset_ = 0;
    large_alloc_color_ = 0;
    coloring_overhead_bytes_ = 0;
    cache_coloring_enabled_ = enable_cache_coloring;
    owns_memory_ = false;
    epoch_digest_ = next_arena_epoch_digest(base_, capacity_, false);
    return true;
}

void StaticArena::release() {
    if (base_ != nullptr) {
        if (owns_memory_) {
            (void)hipFree(base_);
        }
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
    large_alloc_color_ = 0;
    coloring_overhead_bytes_ = 0;
    owns_memory_ = true;
    epoch_digest_ = next_arena_epoch_digest(nullptr, 0u, true);
}

void* StaticArena::alloc(size_t bytes, size_t alignment) {
    if (base_ == nullptr) {
        return nullptr;
    }
    if (!cache_coloring_enabled_) {
        if (alignment == 0) alignment = 1;
        if (offset_ > capacity_) {
            return nullptr;
        }
        const size_t rem = offset_ % alignment;
        size_t pad = 0;
        if (rem != 0) {
            pad = alignment - rem;
            if (offset_ > std::numeric_limits<size_t>::max() - pad) {
                return nullptr;
            }
        }
        const size_t aligned = offset_ + pad;
        if (aligned > capacity_ || bytes > capacity_ - aligned) {
            return nullptr;
        }
        void* out = base_ + aligned;
        offset_ = aligned + bytes;
        return out;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_);
    const ArenaAllocPlan plan =
        arena_plan_alloc(base_addr, offset_, capacity_, bytes, alignment, large_alloc_color_);
    if (!plan.ok) {
        return nullptr;
    }
    if (plan.colored) {
        ++large_alloc_color_;
        coloring_overhead_bytes_ += plan.coloring_pad;
    }
    void* out = base_ + plan.offset;
    offset_ = plan.offset + bytes;
    return out;
}

size_t StaticArena::mark() const {
    return offset_;
}

void StaticArena::reset(size_t saved_mark) {
    if (saved_mark <= capacity_) {
        offset_ = saved_mark;
        if (saved_mark == 0) {
            large_alloc_color_ = 0;
            coloring_overhead_bytes_ = 0;
        }
    }
}

size_t StaticArena::used() const {
    return offset_;
}

size_t StaticArena::capacity() const {
    return capacity_;
}

GraphRunner::~GraphRunner() {
    reset();
}

GraphRunner::GraphRunner(GraphRunner&& other) noexcept
    : graph_(other.graph_), exec_(other.exec_) {
    other.graph_ = nullptr;
    other.exec_ = nullptr;
}

GraphRunner& GraphRunner::operator=(GraphRunner&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = other.graph_;
        exec_ = other.exec_;
        other.graph_ = nullptr;
        other.exec_ = nullptr;
    }
    return *this;
}

bool GraphRunner::begin_capture(hipStream_t stream) {
    reset();
    return hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess;
}

bool GraphRunner::end_capture_graph_only(hipStream_t stream) {
    reset();
    if (hipStreamEndCapture(stream, &graph_) != hipSuccess || graph_ == nullptr) {
        graph_ = nullptr;
        return false;
    }
    return true;
}

bool GraphRunner::create_empty_graph() {
    reset();
    if (hipGraphCreate(&graph_, 0) != hipSuccess || graph_ == nullptr) {
        graph_ = nullptr;
        return false;
    }
    return true;
}

bool GraphRunner::add_child_graph(const GraphRunner& child,
                                  hipGraphNode_t* out_node,
                                  const hipGraphNode_t* deps,
                                  size_t num_deps) {
    if (graph_ == nullptr || child.graph_ == nullptr) {
        return false;
    }
    if (num_deps > 0 && deps == nullptr) {
        return false;
    }
    hipGraphNode_t node = nullptr;
    if (hipGraphAddChildGraphNode(&node, graph_, deps, num_deps, child.graph_) != hipSuccess) {
        return false;
    }
    if (out_node != nullptr) {
        *out_node = node;
    }
    return true;
}

bool GraphRunner::instantiate_from_graph() {
    if (graph_ == nullptr) {
        return false;
    }
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (hipGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0) != hipSuccess || exec_ == nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
        exec_ = nullptr;
        return false;
    }
    return true;
}

bool GraphRunner::end_capture_and_instantiate(hipStream_t stream) {
    if (!end_capture_graph_only(stream)) {
        return false;
    }
    return instantiate_from_graph();
}

bool GraphRunner::launch(hipStream_t stream) const {
    if (exec_ == nullptr) return false;
    return hipGraphLaunch(exec_, stream) == hipSuccess;
}

bool GraphRunner::valid() const {
    return exec_ != nullptr;
}

void GraphRunner::reset() {
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

} // namespace r9700

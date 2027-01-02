#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace r9700 {

// Pure CPU model-agnostic interval graph coloring planner for GPU activation/workspace slabs.
// Uses weighted clique-aware skyline placement with >= 16 MiB GL2 4 KiB x 16 phase coloring
// to prevent set-conflict aliasing across concurrently live large tensors (target < 50 us).
struct TensorLifetimeReq {
    uint32_t id = 0;
    size_t   bytes = 0;
    size_t   alignment = 256;
    int32_t  first_step = 0; // inclusive lifetime start
    int32_t  last_step = 0;  // inclusive lifetime end (must be >= first_step)
    bool     prefer_gl2_coloring = true;
};

struct TensorPlacement {
    uint32_t id = 0;
    size_t   offset = 0;
    size_t   bytes = 0;
    size_t   coloring_pad = 0;
    uint32_t gl2_color = 0;
};

struct LifetimePlanResult {
    bool ok = false;
    size_t total_bytes = 0;
    size_t peak_live_bytes = 0;
    size_t coloring_overhead_bytes = 0;
    double efficiency_ratio = 1.0;
    std::vector<TensorPlacement> placements;
};

LifetimePlanResult plan_tensor_lifetimes(
    const std::vector<TensorLifetimeReq>& reqs,
    uintptr_t base_addr = 0,
    size_t gl2_color_threshold = (16ULL << 20));

// Verifies zero byte overlap for any two tensors with intersecting [first_step, last_step],
// alignment compliance, and total_bytes bounds.
bool validate_lifetime_plan(
    const std::vector<TensorLifetimeReq>& reqs,
    const LifetimePlanResult& plan);

} // namespace r9700

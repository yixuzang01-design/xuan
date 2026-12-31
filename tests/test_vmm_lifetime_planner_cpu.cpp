#include "r9700/arena.hpp"
#include "r9700/lifetime_planner.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <set>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kKiB = 1ULL << 10;

bool test_lifetime_planner_basic_and_cliques() {
    // 1. Empty request list
    {
        const auto res = r9700::plan_tensor_lifetimes({});
        if (!res.ok || res.total_bytes != 0u || res.peak_live_bytes != 0u ||
            !r9700::validate_lifetime_plan({}, res)) {
            std::cerr << "[FAIL] empty plan_tensor_lifetimes failed\n";
            return false;
        }
    }

    // 2. Invalid lifetime range (last_step < first_step)
    {
        const std::vector<r9700::TensorLifetimeReq> bad = {
            {1u, 1024u, 256u, 5, 3, false}
        };
        const auto res = r9700::plan_tensor_lifetimes(bad);
        if (res.ok) {
            std::cerr << "[FAIL] plan_tensor_lifetimes must reject last_step < first_step\n";
            return false;
        }
    }

    // 3. Disjoint lifetimes reuse memory (offset 0)
    {
        std::vector<r9700::TensorLifetimeReq> reqs;
        for (uint32_t i = 0; i < 4u; ++i) {
            reqs.push_back(r9700::TensorLifetimeReq{
                i + 1u, 32u * kMiB, 256u, static_cast<int32_t>(i * 2u), static_cast<int32_t>(i * 2u + 1u), false
            });
        }
        const auto res = r9700::plan_tensor_lifetimes(reqs);
        if (!res.ok || !r9700::validate_lifetime_plan(reqs, res)) {
            std::cerr << "[FAIL] disjoint lifetimes plan invalid\n";
            return false;
        }
        if (res.peak_live_bytes != 32u * kMiB || res.total_bytes != 32u * kMiB) {
            std::cerr << "[FAIL] disjoint lifetimes failed to reuse slab: total="
                      << res.total_bytes << " peak=" << res.peak_live_bytes << "\n";
            return false;
        }
    }

    // 4. Overlapping cliques + mixed alignments
    {
        const std::vector<r9700::TensorLifetimeReq> reqs = {
            {10u, 20u * kMiB, 256u,   0, 3, true},
            {11u, 24u * kMiB, 4096u,  1, 5, true},
            {12u, 18u * kMiB, 256u,   2, 4, true},
            {13u,  8u * kMiB, 65536u, 0, 2, true}, // < 16 MiB, high alignment
            {14u, 22u * kMiB, 256u,   4, 7, true},
            {15u, 16u * kMiB, 256u,   5, 8, true},
            {16u, 12u * kMiB, 512u,   6, 9, false},
            {17u, 30u * kMiB, 256u,   8, 10, true},
            {18u,  0u,        256u,   1, 9, true},  // zero-byte tensor
        };
        const auto res = r9700::plan_tensor_lifetimes(reqs, 0x10000000ULL);
        if (!res.ok || !r9700::validate_lifetime_plan(reqs, res)) {
            std::cerr << "[FAIL] overlapping clique plan invalid\n";
            return false;
        }
        // Peak at step 2: req 10 (20M) + 11 (24M) + 12 (18M) + 13 (8M) = 70 MiB
        if (res.peak_live_bytes != 70u * kMiB) {
            std::cerr << "[FAIL] unexpected peak_live_bytes=" << res.peak_live_bytes << "\n";
            return false;
        }
        if (res.total_bytes < res.peak_live_bytes || res.efficiency_ratio <= 0.85) {
            std::cerr << "[FAIL] poor packing efficiency: total=" << res.total_bytes
                      << " peak=" << res.peak_live_bytes
                      << " ratio=" << res.efficiency_ratio << "\n";
            return false;
        }
    }

    std::cout << "[PASS] lifetime_planner basic and clique tests\n";
    return true;
}

bool test_lifetime_planner_gl2_coloring() {
    // 8 concurrently live 20 MiB tensors must receive 8 distinct GL2 colors in [0..15]
    // with coloring_pad strictly < 64 KiB each.
    std::vector<r9700::TensorLifetimeReq> reqs;
    for (uint32_t i = 0; i < 8u; ++i) {
        reqs.push_back(r9700::TensorLifetimeReq{
            100u + i, 20u * kMiB, 256u, 0, 10, true
        });
    }
    // Plus a small tensor (< 16 MiB) and an opt-out large tensor (prefer_gl2_coloring=false)
    reqs.push_back(r9700::TensorLifetimeReq{200u, 4u * kMiB, 256u, 0, 10, true});
    reqs.push_back(r9700::TensorLifetimeReq{201u, 20u * kMiB, 256u, 0, 10, false});

    const uintptr_t base_addr = 0x40000000ULL;
    const auto res = r9700::plan_tensor_lifetimes(reqs, base_addr, 16u * kMiB);
    if (!res.ok || !r9700::validate_lifetime_plan(reqs, res)) {
        std::cerr << "[FAIL] GL2 coloring plan invalid\n";
        return false;
    }

    std::set<uint32_t> colors;
    for (size_t i = 0; i < 8u; ++i) {
        const auto& pl = res.placements[i];
        if (pl.coloring_pad >= 64u * kKiB) {
            std::cerr << "[FAIL] coloring_pad exceeded 64 KiB: " << pl.coloring_pad << "\n";
            return false;
        }
        const uint32_t actual_color = static_cast<uint32_t>(((base_addr + pl.offset) >> 12u) & 15u);
        if (actual_color != pl.gl2_color) {
            std::cerr << "[FAIL] reported gl2_color mismatch: reported=" << pl.gl2_color
                      << " actual=" << actual_color << "\n";
            return false;
        }
        colors.insert(pl.gl2_color);
    }
    if (colors.size() != 8u) {
        std::cerr << "[FAIL] expected 8 distinct GL2 colors for 8 concurrent large tensors, got "
                  << colors.size() << "\n";
        return false;
    }
    if (res.placements[8].coloring_pad != 0u || res.placements[9].coloring_pad != 0u) {
        std::cerr << "[FAIL] small or opt-out tensor should have coloring_pad == 0\n";
        return false;
    }

    std::cout << "[PASS] lifetime_planner GL2 phase coloring (8 distinct 4KiB*16 slots, overhead="
              << res.coloring_overhead_bytes << " B)\n";
    return true;
}

bool test_lifetime_planner_validation_negatives() {
    const std::vector<r9700::TensorLifetimeReq> reqs = {
        {1u, 4096u, 256u, 0, 4, false},
        {2u, 4096u, 256u, 3, 7, false},
        {3u, 4096u, 256u, 5, 9, false},
    };
    const auto good = r9700::plan_tensor_lifetimes(reqs);
    if (!r9700::validate_lifetime_plan(reqs, good)) {
        std::cerr << "[FAIL] valid plan rejected\n";
        return false;
    }

    // Negative 1: ok == false
    {
        auto bad = good;
        bad.ok = false;
        if (r9700::validate_lifetime_plan(reqs, bad)) {
            std::cerr << "[FAIL] validate accepted ok==false\n";
            return false;
        }
    }
    // Negative 2: byte overlap between live tensors 1 [0,4] and 2 [3,7]
    {
        auto bad = good;
        bad.placements[0].offset = 0u;
        bad.placements[1].offset = 2048u;
        if (r9700::validate_lifetime_plan(reqs, bad)) {
            std::cerr << "[FAIL] validate accepted overlapping live tensors\n";
            return false;
        }
    }
    // Negative 3: misaligned offset
    {
        auto bad = good;
        bad.placements[0].offset = 128u;
        bad.placements[1].offset = 8192u;
        bad.total_bytes = 16384u;
        if (r9700::validate_lifetime_plan(reqs, bad)) {
            std::cerr << "[FAIL] validate accepted misaligned offset\n";
            return false;
        }
    }
    // Negative 4: out of bounds
    {
        auto bad = good;
        bad.total_bytes = bad.placements[1].offset + bad.placements[1].bytes - 1u;
        if (r9700::validate_lifetime_plan(reqs, bad)) {
            std::cerr << "[FAIL] validate accepted out-of-bounds placement\n";
            return false;
        }
    }
    // Positive: non-overlapping steps (1 [0,4] and 3 [5,9]) sharing offset 0
    {
        auto shared = good;
        shared.placements[0].offset = 0u;
        shared.placements[1].offset = 4096u;
        shared.placements[2].offset = 0u;
        shared.total_bytes = 8192u;
        if (!r9700::validate_lifetime_plan(reqs, shared)) {
            std::cerr << "[FAIL] validate rejected valid non-overlapping reuse\n";
            return false;
        }
    }

    std::cout << "[PASS] validate_lifetime_plan positive & negative checks\n";
    return true;
}

bool test_lifetime_planner_latency_64() {
    std::vector<r9700::TensorLifetimeReq> reqs;
    reqs.reserve(64u);
    for (uint32_t i = 0; i < 64u; ++i) {
        const size_t sz = ((i % 4u) == 0u) ? ((16u + (i % 5u) * 4u) * kMiB) : ((2u + (i % 7u)) * kMiB);
        const int32_t s = static_cast<int32_t>(i * 2u);
        const int32_t e = s + static_cast<int32_t>(3u + (i % 6u));
        reqs.push_back(r9700::TensorLifetimeReq{i, sz, 256u, s, e, true});
    }

    // Warmup
    r9700::LifetimePlanResult last = r9700::plan_tensor_lifetimes(reqs, 0x80000000ULL);
    if (!last.ok || !r9700::validate_lifetime_plan(reqs, last)) {
        std::cerr << "[FAIL] 64-tensor benchmark plan invalid\n";
        return false;
    }

    constexpr int kIters = 200;
    std::vector<double> us_samples;
    us_samples.reserve(kIters);
    for (int it = 0; it < kIters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        last = r9700::plan_tensor_lifetimes(reqs, 0x80000000ULL);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_samples.push_back(us);
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double median_us = us_samples[kIters / 2];
    const double p90_us = us_samples[(kIters * 9) / 10];
    std::cout << "[INFO] plan_tensor_lifetimes(64 tensors): median=" << median_us
              << " us, p90=" << p90_us << " us, eff=" << last.efficiency_ratio << "\n";
    if (median_us >= 50.0) {
        std::cerr << "[FAIL] plan_tensor_lifetimes(64) exceeded 50 us budget: "
                  << median_us << " us\n";
        return false;
    }
    std::cout << "[PASS] lifetime_planner latency < 50 us\n";
    return true;
}

bool test_vmm_hybrid_64m_2m_and_idle() {
    constexpr size_t kGran = r9700::VmmPool::kDefaultGranularity;          // 2 MiB
    constexpr size_t kHuge = r9700::VmmPool::kVirtualReserveAlignment;     // 64 MiB

    // Zero bytes
    {
        const auto z = r9700::vmm_plan_hybrid_64m_2m(0u, kGran, kHuge);
        if (z.huge_64m_count != 0u || z.tail_2m_count != 0u ||
            z.total_mapped_bytes != 0u || z.reserved_bytes != 0u) {
            std::cerr << "[FAIL] vmm_plan_hybrid_64m_2m(0) must be all zero\n";
            return false;
        }
    }

    // Overflow guard
    {
        const auto ov = r9700::vmm_plan_hybrid_64m_2m(std::numeric_limits<size_t>::max() - 16u, kGran, kHuge);
        if (ov.total_mapped_bytes != 0u || ov.huge_64m_count != 0u || ov.tail_2m_count != 0u) {
            std::cerr << "[FAIL] vmm_plan_hybrid_64m_2m must return zero plan on overflow\n";
            return false;
        }
    }

    // Representative 124f / 243f / 362f activation + boundary slab sizes
    const std::vector<size_t> sizes = {
        1u,
        kGran,
        kHuge,
        kHuge + 1u,
        kHuge + 3u * kGran - 17u,
        // 124f / 243f / 362f scaled workspace footprints (non-64M-multiple)
        124ULL * 10ULL * kMiB + 123456ULL,
        243ULL * 10ULL * kMiB + 987654ULL,
        362ULL * 10ULL * kMiB + 1777777ULL,
    };

    for (size_t req : sizes) {
        const auto p = r9700::vmm_plan_hybrid_64m_2m(req, kGran, kHuge);
        const size_t sum_bytes = p.huge_64m_count * kHuge + p.tail_2m_count * kGran;
        if (sum_bytes != p.total_mapped_bytes || p.total_mapped_bytes < req) {
            std::cerr << "[FAIL] hybrid plan size mismatch for req=" << req << "\n";
            return false;
        }
        const size_t waste = p.total_mapped_bytes - req;
        if (waste >= kGran) {
            std::cerr << "[FAIL] hybrid plan tail waste >= 2 MiB: waste=" << waste << "\n";
            return false;
        }
        if (p.tail_2m_count >= (kHuge / kGran)) {
            std::cerr << "[FAIL] tail_2m_count must be < 32, got " << p.tail_2m_count << "\n";
            return false;
        }
        if (p.reserved_bytes < p.total_mapped_bytes || (p.reserved_bytes % kHuge) != 0u) {
            std::cerr << "[FAIL] reserved_bytes invalid: " << p.reserved_bytes << "\n";
            return false;
        }
    }

    // Pure CPU zero-init / idle safety for VmmPool v2 APIs
    {
        r9700::VmmPool pool;
        if (pool.backend_kind() != r9700::VmmBackendKind::Uninitialized ||
            pool.mapped_total_bytes() != 0u || pool.warm_slab_bytes() != 0u) {
            std::cerr << "[FAIL] default VmmPool state unexpected\n";
            return false;
        }
        pool.set_reserved_static_bytes(256u * kMiB);
        if (pool.reserved_static_bytes() != 256u * kMiB) {
            std::cerr << "[FAIL] reserved_static_bytes mismatch\n";
            return false;
        }
        for (auto ap : {r9700::VmmAperture::Persistent, r9700::VmmAperture::Transient, r9700::VmmAperture::Handoff}) {
            if (pool.aperture_base(ap) != nullptr ||
                pool.aperture_mapped_bytes(ap) != 0u ||
                pool.aperture_requested_bytes(ap) != 0u) {
                std::cerr << "[FAIL] default VmmPool aperture state non-zero\n";
                return false;
            }
        }
        pool.release_stage(r9700::VmmReleasePolicy::KeepSlabsWarm);
        pool.release_aperture(r9700::VmmAperture::Transient, r9700::VmmReleasePolicy::KeepSlabsWarm);
        pool.release_to_idle();
    }

    std::cout << "[PASS] vmm_plan_hybrid_64m_2m (124f/243f/362f < 2 MiB waste) & VmmPool idle checks\n";
    return true;
}

bool test_static_arena_external_view() {
    alignas(4096) std::vector<uint8_t> backing(40u * kMiB, 0u);
    r9700::StaticArena arena;
    if (arena.epoch_digest() != 0u || !arena.owns_memory()) {
        std::cerr << "[FAIL] default StaticArena state unexpected\n";
        return false;
    }
    if (arena.init_external_view(nullptr, 1024u, false)) {
        std::cerr << "[FAIL] init_external_view must reject nullptr with non-zero capacity\n";
        return false;
    }

    if (!arena.init_external_view(backing.data(), backing.size(), true)) {
        std::cerr << "[FAIL] init_external_view failed\n";
        return false;
    }
    const uint64_t ep1 = arena.epoch_digest();
    if (ep1 == 0u || arena.owns_memory() || arena.base_ptr() != backing.data() ||
        arena.capacity() != backing.size()) {
        std::cerr << "[FAIL] init_external_view metadata mismatch\n";
        return false;
    }

    void* p0 = arena.alloc(16u * kMiB, 256u);
    void* p1 = arena.alloc(16u * kMiB, 256u);
    if (!p0 || !p1 || p1 <= p0 || arena.large_alloc_color_index() != 2u) {
        std::cerr << "[FAIL] external view colored allocations failed\n";
        return false;
    }

    // Move constructor preserves owns_memory_ == false and epoch_digest_
    r9700::StaticArena moved_ctor(std::move(arena));
    if (moved_ctor.owns_memory() || moved_ctor.epoch_digest() != ep1 ||
        moved_ctor.base_ptr() != backing.data() || arena.base_ptr() != nullptr) {
        std::cerr << "[FAIL] StaticArena move ctor failed to preserve external view state\n";
        return false;
    }

    // Move assignment preserves owns_memory_ == false and epoch_digest_
    r9700::StaticArena moved_assign;
    moved_assign = std::move(moved_ctor);
    if (moved_assign.owns_memory() || moved_assign.epoch_digest() != ep1 ||
        moved_assign.base_ptr() != backing.data()) {
        std::cerr << "[FAIL] StaticArena move assign failed to preserve external view state\n";
        return false;
    }

    // release() must NOT hipFree external memory and must rotate epoch_digest_
    moved_assign.release();
    const uint64_t ep2 = moved_assign.epoch_digest();
    if (ep2 == 0u || ep2 == ep1 || moved_assign.base_ptr() != nullptr) {
        std::cerr << "[FAIL] StaticArena release failed to update epoch_digest\n";
        return false;
    }

    if (!moved_assign.init_external_view(backing.data(), backing.size(), false)) {
        std::cerr << "[FAIL] second init_external_view failed\n";
        return false;
    }
    const uint64_t ep3 = moved_assign.epoch_digest();
    if (ep3 == 0u || ep3 == ep1 || ep3 == ep2) {
        std::cerr << "[FAIL] epoch_digest must be unique across re-init\n";
        return false;
    }

    std::cout << "[PASS] StaticArena::init_external_view, move semantics, and epoch_digest checks\n";
    return true;
}

bool test_pinned_slab_pool_cap_and_reuse() {
    r9700::PinnedSlabPool pool;
    if (pool.max_budget_bytes() != r9700::PinnedSlabPool::kMaxPoolBytes ||
        r9700::PinnedSlabPool::kMaxPoolBytes != (512ULL << 20)) {
        std::cerr << "[FAIL] PinnedSlabPool default cap must be 512 MiB\n";
        return false;
    }
    if (pool.set_max_budget_bytes((512ULL << 20) + 4096ULL)) {
        std::cerr << "[FAIL] PinnedSlabPool must reject budget > 512 MiB\n";
        return false;
    }

    // Cap pool at 8 MiB for deterministic CPU-only cap/eviction/reuse testing
    if (!pool.set_max_budget_bytes(8u * kMiB) || pool.max_budget_bytes() != 8u * kMiB) {
        std::cerr << "[FAIL] set_max_budget_bytes(8 MiB) failed\n";
        return false;
    }

    auto l1 = pool.acquire(4u * kMiB);
    auto l2 = pool.acquire(4u * kMiB);
    if (!l1 || !l2 || pool.total_allocated_bytes() != 8u * kMiB ||
        pool.in_use_bytes() != 8u * kMiB) {
        std::cerr << "[FAIL] PinnedSlabPool initial 2x4 MiB acquire failed\n";
        return false;
    }

    // Over budget must fail gracefully (return empty lease)
    auto over = pool.acquire(1u * kMiB);
    if (over || pool.total_allocated_bytes() > 8u * kMiB) {
        std::cerr << "[FAIL] PinnedSlabPool violated hard budget cap\n";
        return false;
    }

    // Returning l1 allows immediate exact-pointer reuse
    void* p1 = l1.ptr;
    l1.reset();
    if (pool.in_use_bytes() != 4u * kMiB || pool.total_allocated_bytes() != 8u * kMiB) {
        std::cerr << "[FAIL] PinnedSlabPool return_slab accounting mismatch\n";
        return false;
    }
    auto l1_reuse = pool.acquire(4u * kMiB);
    if (!l1_reuse || l1_reuse.ptr != p1 || pool.total_allocated_bytes() != 8u * kMiB) {
        std::cerr << "[FAIL] PinnedSlabPool failed to reuse idle slab\n";
        return false;
    }

    // Evict idle slabs when requesting a different size within budget
    l1_reuse.reset();
    l2.reset();
    auto l_big = pool.acquire(6u * kMiB);
    if (!l_big || pool.total_allocated_bytes() > 8u * kMiB || pool.in_use_bytes() != 6u * kMiB) {
        std::cerr << "[FAIL] PinnedSlabPool failed to evict idle slabs for 6 MiB request\n";
        return false;
    }

    // release_all() discards idle immediately and active upon return
    pool.release_all();
    l_big.reset();
    if (pool.total_allocated_bytes() != 0u || pool.in_use_bytes() != 0u) {
        std::cerr << "[FAIL] PinnedSlabPool release_all leaked bytes: alloc="
                  << pool.total_allocated_bytes() << " in_use=" << pool.in_use_bytes() << "\n";
        return false;
    }

    // Multi-threaded stress test
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 64; ++i) {
                const size_t sz = static_cast<size_t>(((i % 3) + 1) * 512) * kKiB;
                auto lease = pool.acquire(sz);
                if (pool.total_allocated_bytes() > pool.max_budget_bytes()) {
                    ok.store(false);
                }
                if (lease) {
                    static_cast<uint8_t*>(lease.ptr)[0] = static_cast<uint8_t>(i & 0xff);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    pool.release_all();
    if (!ok.load() || pool.in_use_bytes() != 0u || pool.total_allocated_bytes() != 0u) {
        std::cerr << "[FAIL] PinnedSlabPool multithreaded stress check failed\n";
        return false;
    }

    // Check process-wide singleton respects <= 512 MiB cap
    auto& global_pool = r9700::PinnedSlabPool::instance();
    if (global_pool.max_budget_bytes() > r9700::PinnedSlabPool::kMaxPoolBytes) {
        std::cerr << "[FAIL] global PinnedSlabPool exceeds 512 MiB\n";
        return false;
    }

    std::cout << "[PASS] PinnedSlabPool cap (<= 512 MiB), reuse, eviction, release_all, and thread-safety\n";
    return true;
}

} // namespace

int main() {
    if (!test_lifetime_planner_basic_and_cliques()) return 1;
    if (!test_lifetime_planner_gl2_coloring()) return 1;
    if (!test_lifetime_planner_validation_negatives()) return 1;
    if (!test_lifetime_planner_latency_64()) return 1;
    if (!test_vmm_hybrid_64m_2m_and_idle()) return 1;
    if (!test_static_arena_external_view()) return 1;
    if (!test_pinned_slab_pool_cap_and_reuse()) return 1;
    std::cout << "[PASS] test_vmm_lifetime_planner_cpu all checks green.\n";
    return 0;
}

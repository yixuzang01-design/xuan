#include "r9700/lifetime_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace r9700 {

namespace {

constexpr size_t kGl2ColorStep = 4096ULL;          // 4 KiB phase step
constexpr uint32_t kGl2ColorCount = 16u;           // 16 rotating phase slots

inline bool align_up_checked(size_t value, size_t alignment, size_t& out) noexcept {
    if (alignment <= 1u) {
        out = value;
        return true;
    }
    const size_t rem = value % alignment;
    if (rem == 0u) {
        out = value;
        return true;
    }
    const size_t pad = alignment - rem;
    if (value > std::numeric_limits<size_t>::max() - pad) {
        return false;
    }
    out = value + pad;
    return true;
}

inline uint32_t addr_gl2_color(uintptr_t base_addr, size_t offset) noexcept {
    const uintptr_t addr = base_addr + static_cast<uintptr_t>(offset);
    return static_cast<uint32_t>((addr >> 12u) & (kGl2ColorCount - 1u));
}

struct StepEvent {
    int32_t step = 0;
    uint8_t kind = 0; // 0 = start (inclusive), 1 = end (inclusive)
    uint32_t idx = 0;
};

struct StepPeak {
    int32_t step = 0;
    size_t live_bytes = 0;
};

struct PlacedInfo {
    size_t start = 0;
    size_t end = 0;
    int32_t first_step = 0;
    int32_t last_step = 0;
    uint32_t gl2_color = 0;
    bool colored = false;
};

LifetimePlanResult run_skyline_order(
    const std::vector<TensorLifetimeReq>& reqs,
    const std::vector<uint32_t>& order,
    size_t peak_live_bytes,
    uintptr_t base_addr,
    size_t gl2_color_threshold)
{
    const size_t n = reqs.size();
    LifetimePlanResult res{};
    res.placements.resize(n);
    res.peak_live_bytes = peak_live_bytes;

    std::vector<PlacedInfo> placed;
    placed.reserve(n);
    std::vector<std::pair<size_t, size_t>> occ;
    occ.reserve(n);

    uint32_t next_color = 0u;
    size_t total_bytes = 0u;
    size_t coloring_overhead = 0u;

    for (uint32_t idx : order) {
        const TensorLifetimeReq& req = reqs[idx];
        TensorPlacement& pl = res.placements[idx];
        pl.id = req.id;
        pl.bytes = req.bytes;
        pl.offset = 0u;
        pl.coloring_pad = 0u;
        pl.gl2_color = 0u;

        if (req.bytes == 0u) {
            pl.gl2_color = addr_gl2_color(base_addr, 0u);
            continue;
        }

        const size_t align = (req.alignment == 0u) ? 1u : req.alignment;
        const bool want_color =
            req.prefer_gl2_coloring &&
            gl2_color_threshold > 0u &&
            req.bytes >= gl2_color_threshold &&
            align <= kGl2ColorStep &&
            (kGl2ColorStep % align) == 0u;

        occ.clear();
        uint32_t used_colors_mask = 0u;
        for (const PlacedInfo& p : placed) {
            if (p.first_step <= req.last_step && req.first_step <= p.last_step) {
                occ.emplace_back(p.start, p.end);
                if (p.colored) {
                    used_colors_mask |= (1u << (p.gl2_color & (kGl2ColorCount - 1u)));
                }
            }
        }

        if (occ.size() > 1u) {
            if (occ.size() <= 16u) {
                for (size_t i = 1u; i < occ.size(); ++i) {
                    const auto key = occ[i];
                    size_t j = i;
                    while (j > 0u && occ[j - 1u].first > key.first) {
                        occ[j] = occ[j - 1u];
                        --j;
                    }
                    occ[j] = key;
                }
            } else {
                std::sort(occ.begin(), occ.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
        }

        uint32_t desired_color = next_color & (kGl2ColorCount - 1u);
        if (want_color && used_colors_mask != ((1u << kGl2ColorCount) - 1u)) {
            for (uint32_t d = 0u; d < kGl2ColorCount; ++d) {
                const uint32_t cand = (desired_color + d) & (kGl2ColorCount - 1u);
                if (((used_colors_mask >> cand) & 1u) == 0u) {
                    desired_color = cand;
                    break;
                }
            }
        }

        size_t chosen_offset = 0u;
        size_t chosen_pad = 0u;
        uint32_t chosen_color = 0u;
        bool chosen_colored = false;
        bool found = false;

        size_t cursor = 0u;
        const size_t num_occ = occ.size();
        for (size_t g = 0u; g <= num_occ; ++g) {
            const size_t gap_end = (g < num_occ) ? occ[g].first : std::numeric_limits<size_t>::max();
            if (cursor < gap_end) {
                size_t base_aligned = 0u;
                if (align_up_checked(cursor, align, base_aligned) &&
                    base_aligned <= gap_end &&
                    req.bytes <= gap_end - base_aligned) {
                    if (want_color) {
                        size_t off_4k = 0u;
                        if (align_up_checked(base_aligned, kGl2ColorStep, off_4k)) {
                            const uint32_t cur_color = addr_gl2_color(base_addr, off_4k);
                            const uint32_t delta = (desired_color - cur_color) & (kGl2ColorCount - 1u);
                            const size_t delta_bytes = static_cast<size_t>(delta) * kGl2ColorStep;
                            if (off_4k <= gap_end - req.bytes &&
                                delta_bytes <= (gap_end - req.bytes) - off_4k) {
                                chosen_offset = off_4k + delta_bytes;
                                chosen_pad = chosen_offset - base_aligned;
                                chosen_color = desired_color;
                                chosen_colored = true;
                                found = true;
                                break;
                            }
                            // Interior gap is too tight for desired_color; try any unused color that fits.
                            if (g < num_occ && off_4k <= gap_end - req.bytes) {
                                const size_t slack = (gap_end - req.bytes) - off_4k;
                                const uint32_t max_delta = static_cast<uint32_t>(
                                    std::min<size_t>(slack / kGl2ColorStep, kGl2ColorCount - 1u));
                                bool alt_found = false;
                                for (uint32_t d = 0u; d <= max_delta; ++d) {
                                    const uint32_t cand = (cur_color + d) & (kGl2ColorCount - 1u);
                                    if (((used_colors_mask >> cand) & 1u) == 0u) {
                                        chosen_offset = off_4k + static_cast<size_t>(d) * kGl2ColorStep;
                                        chosen_pad = chosen_offset - base_aligned;
                                        chosen_color = cand;
                                        chosen_colored = true;
                                        alt_found = true;
                                        break;
                                    }
                                }
                                if (alt_found) {
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                    chosen_offset = base_aligned;
                    chosen_pad = 0u;
                    chosen_color = addr_gl2_color(base_addr, base_aligned);
                    chosen_colored = false;
                    found = true;
                    break;
                }
            }
            if (g < num_occ && occ[g].second > cursor) {
                cursor = occ[g].second;
            }
        }

        if (!found || req.bytes > std::numeric_limits<size_t>::max() - chosen_offset) {
            return LifetimePlanResult{};
        }

        const size_t end_off = chosen_offset + req.bytes;
        pl.offset = chosen_offset;
        pl.coloring_pad = chosen_pad;
        pl.gl2_color = chosen_color;
        if (chosen_colored) {
            next_color = (chosen_color + 1u) & (kGl2ColorCount - 1u);
            coloring_overhead += chosen_pad;
        }
        if (end_off > total_bytes) {
            total_bytes = end_off;
        }
        placed.push_back(PlacedInfo{
            chosen_offset,
            end_off,
            req.first_step,
            req.last_step,
            chosen_color,
            chosen_colored});
    }

    res.ok = true;
    res.total_bytes = total_bytes;
    res.coloring_overhead_bytes = coloring_overhead;
    res.efficiency_ratio = (total_bytes == 0u)
        ? 1.0
        : (static_cast<double>(peak_live_bytes) / static_cast<double>(total_bytes));
    return res;
}

} // namespace

LifetimePlanResult plan_tensor_lifetimes(
    const std::vector<TensorLifetimeReq>& reqs,
    uintptr_t base_addr,
    size_t gl2_color_threshold)
{
    LifetimePlanResult res{};
    if (reqs.empty()) {
        res.ok = true;
        res.efficiency_ratio = 1.0;
        return res;
    }

    const size_t n = reqs.size();
    std::vector<StepEvent> events;
    events.reserve(n * 2u);

    for (size_t i = 0u; i < n; ++i) {
        const TensorLifetimeReq& r = reqs[i];
        if (r.last_step < r.first_step) {
            return res;
        }
        if (r.bytes > 0u) {
            events.push_back(StepEvent{r.first_step, 0u, static_cast<uint32_t>(i)});
            events.push_back(StepEvent{r.last_step, 1u, static_cast<uint32_t>(i)});
        }
    }

    std::sort(events.begin(), events.end(), [](const StepEvent& a, const StepEvent& b) {
        if (a.step != b.step) return a.step < b.step;
        return a.kind < b.kind;
    });

    size_t cur_live = 0u;
    size_t peak_live = 0u;
    std::vector<StepPeak> start_peaks;
    start_peaks.reserve(n);

    for (size_t i = 0u; i < events.size(); ) {
        const int32_t step = events[i].step;
        bool saw_start = false;
        while (i < events.size() && events[i].step == step && events[i].kind == 0u) {
            const size_t b = reqs[events[i].idx].bytes;
            if (b > std::numeric_limits<size_t>::max() - cur_live) {
                return res;
            }
            cur_live += b;
            saw_start = true;
            ++i;
        }
        if (saw_start) {
            if (cur_live > peak_live) {
                peak_live = cur_live;
            }
            start_peaks.push_back(StepPeak{step, cur_live});
        }
        while (i < events.size() && events[i].step == step && events[i].kind == 1u) {
            const size_t b = reqs[events[i].idx].bytes;
            cur_live -= b;
            ++i;
        }
    }

    // Compute exact max live clique weight intersecting each tensor's [first_step, last_step].
    std::vector<size_t> clique_weight(n, 0u);
    for (size_t i = 0u; i < n; ++i) {
        const TensorLifetimeReq& r = reqs[i];
        if (r.bytes == 0u) {
            continue;
        }
        auto it = std::lower_bound(
            start_peaks.begin(), start_peaks.end(), r.first_step,
            [](const StepPeak& sp, int32_t s) { return sp.step < s; });
        size_t max_w = r.bytes;
        while (it != start_peaks.end() && it->step <= r.last_step) {
            if (it->live_bytes > max_w) {
                max_w = it->live_bytes;
            }
            ++it;
        }
        clique_weight[i] = max_w;
    }

    std::vector<uint32_t> order_size(n);
    for (size_t i = 0u; i < n; ++i) {
        order_size[i] = static_cast<uint32_t>(i);
    }
    std::sort(order_size.begin(), order_size.end(), [&](uint32_t a, uint32_t b) {
        if (reqs[a].bytes != reqs[b].bytes) return reqs[a].bytes > reqs[b].bytes;
        if (clique_weight[a] != clique_weight[b]) return clique_weight[a] > clique_weight[b];
        const int64_t span_a = static_cast<int64_t>(reqs[a].last_step) - static_cast<int64_t>(reqs[a].first_step);
        const int64_t span_b = static_cast<int64_t>(reqs[b].last_step) - static_cast<int64_t>(reqs[b].first_step);
        if (span_a != span_b) return span_a > span_b;
        return a < b;
    });

    LifetimePlanResult best =
        run_skyline_order(reqs, order_size, peak_live, base_addr, gl2_color_threshold);

    // For typical stage graphs (<= 256 tensors), also evaluate clique-first ordering and keep the tighter plan.
    if (n <= 256u && best.ok && best.total_bytes > peak_live) {
        std::vector<uint32_t> order_clique = order_size;
        std::sort(order_clique.begin(), order_clique.end(), [&](uint32_t a, uint32_t b) {
            if (clique_weight[a] != clique_weight[b]) return clique_weight[a] > clique_weight[b];
            if (reqs[a].bytes != reqs[b].bytes) return reqs[a].bytes > reqs[b].bytes;
            const int64_t span_a = static_cast<int64_t>(reqs[a].last_step) - static_cast<int64_t>(reqs[a].first_step);
            const int64_t span_b = static_cast<int64_t>(reqs[b].last_step) - static_cast<int64_t>(reqs[b].first_step);
            if (span_a != span_b) return span_a > span_b;
            return a < b;
        });
        if (order_clique != order_size) {
            LifetimePlanResult alt =
                run_skyline_order(reqs, order_clique, peak_live, base_addr, gl2_color_threshold);
            if (alt.ok && alt.total_bytes < best.total_bytes) {
                best = std::move(alt);
            }
        }
    }

    return best;
}

bool validate_lifetime_plan(
    const std::vector<TensorLifetimeReq>& reqs,
    const LifetimePlanResult& plan)
{
    if (!plan.ok || reqs.size() != plan.placements.size()) {
        return false;
    }

    const size_t n = reqs.size();
    for (size_t i = 0u; i < n; ++i) {
        const TensorLifetimeReq& r = reqs[i];
        const TensorPlacement& p = plan.placements[i];
        if (r.last_step < r.first_step) {
            return false;
        }
        if (p.id != r.id || p.bytes != r.bytes) {
            return false;
        }
        const size_t align = (r.alignment == 0u) ? 1u : r.alignment;
        if ((p.offset % align) != 0u) {
            return false;
        }
        if (p.bytes > plan.total_bytes || p.offset > plan.total_bytes - p.bytes) {
            return false;
        }
    }

    for (size_t i = 0u; i < n; ++i) {
        const TensorLifetimeReq& ri = reqs[i];
        const TensorPlacement& pi = plan.placements[i];
        if (pi.bytes == 0u) {
            continue;
        }
        const size_t end_i = pi.offset + pi.bytes;
        for (size_t j = i + 1u; j < n; ++j) {
            const TensorLifetimeReq& rj = reqs[j];
            const TensorPlacement& pj = plan.placements[j];
            if (pj.bytes == 0u) {
                continue;
            }
            if (ri.first_step <= rj.last_step && rj.first_step <= ri.last_step) {
                const size_t end_j = pj.offset + pj.bytes;
                if (pi.offset < end_j && pj.offset < end_i) {
                    return false;
                }
            }
        }
    }

    return true;
}

} // namespace r9700

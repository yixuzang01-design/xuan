#include "models/h3/h3_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace r9700::models::h3 {

namespace {

// 16-point Gauss-Legendre nodes and weights on [-1, 1] (symmetric positive half; exact for degree <= 31).
constexpr std::array<double, 8> kGL16Nodes = {
    0.095012509837637440185,
    0.281603550779258913230,
    0.458016777657227386342,
    0.617876244402643748447,
    0.755404408355003033895,
    0.865631202387831743880,
    0.944575023073232576078,
    0.989400934991649932596
};

constexpr std::array<double, 8> kGL16Weights = {
    0.189450610455068496285,
    0.182603415044923588867,
    0.169156519395002538189,
    0.149595988816576732081,
    0.124628971255533872052,
    0.095158511682492784810,
    0.062253523938647892863,
    0.027152459411754094852
};

// Composite 8-panel x 16-point Gauss-Legendre quadrature of
//   I_j = integral_{b_start}^{b_end} L_j(b) * sigma_s'(b) db
// where L_j(b) is the Lagrange basis polynomial over nodes[0..order-1] (order in {1, 2, 3}).
// Achieves full IEEE-754 FP64 precision (~1e-16) for all s > 0 and b in [0, 1].
void integrate_lagrange_dsigma(
    double b_start,
    double b_end,
    double shift,
    const double* nodes,
    int32_t order,
    double* out_weights) {
    for (int32_t j = 0; j < order; ++j) {
        out_weights[j] = 0.0;
    }
    if (order <= 0 || b_start == b_end) {
        return;
    }
    if (order == 1) {
        // Exact analytical integral of 1 * sigma_s'(b) db = sigma_s(b_end) - sigma_s(b_start).
        out_weights[0] = sigma_from_base_clock(b_end, shift) - sigma_from_base_clock(b_start, shift);
        return;
    }

    double inv_denom[3] = {1.0, 1.0, 1.0};
    for (int32_t j = 0; j < order; ++j) {
        double d = 1.0;
        for (int32_t i = 0; i < order; ++i) {
            if (i != j) {
                d *= (nodes[j] - nodes[i]);
            }
        }
        inv_denom[j] = 1.0 / d;
    }

    constexpr int32_t kPanels = 8;
    const double panel_h = (b_end - b_start) / static_cast<double>(kPanels);
    const double half_h = 0.5 * panel_h;

    for (int32_t p = 0; p < kPanels; ++p) {
        const double p_left = b_start + static_cast<double>(p) * panel_h;
        const double mid = p_left + half_h;
        for (int32_t q = 0; q < 8; ++q) {
            const double dx = half_h * kGL16Nodes[static_cast<size_t>(q)];
            const double w_base = half_h * kGL16Weights[static_cast<size_t>(q)];
            const double pts[2] = {mid - dx, mid + dx};
            for (int32_t side = 0; side < 2; ++side) {
                const double b = pts[side];
                const double jac = w_base * dsigma_db(b, shift);
                if (order == 2) {
                    out_weights[0] += jac * (b - nodes[1]) * inv_denom[0];
                    out_weights[1] += jac * (b - nodes[0]) * inv_denom[1];
                } else {
                    // order == 3
                    const double d0 = b - nodes[0];
                    const double d1 = b - nodes[1];
                    const double d2 = b - nodes[2];
                    out_weights[0] += jac * (d1 * d2) * inv_denom[0];
                    out_weights[1] += jac * (d0 * d2) * inv_denom[1];
                    out_weights[2] += jac * (d0 * d1) * inv_denom[2];
                }
            }
        }
    }
}

std::vector<float> simple_scheduler_from_table(const std::vector<float>& table, int32_t steps) {
    if (steps <= 0 || table.empty()) {
        return {};
    }
    std::vector<float> sigs;
    sigs.reserve(static_cast<size_t>(steps) + 1);
    const double ss = static_cast<double>(table.size()) / static_cast<double>(steps);
    const int32_t n = static_cast<int32_t>(table.size());
    for (int32_t x = 0; x < steps; ++x) {
        const int32_t offset_from_end = 1 + static_cast<int32_t>(static_cast<double>(x) * ss);
        int32_t idx = n - offset_from_end;
        idx = std::clamp(idx, 0, n - 1);
        sigs.push_back(table[static_cast<size_t>(idx)]);
    }
    sigs.push_back(0.0f);
    return sigs;
}

int32_t find_timestep_index(const std::vector<float>& unique_t, float val) {
    auto it = std::lower_bound(unique_t.begin(), unique_t.end(), val);
    if (it != unique_t.end() && *it == val) {
        return static_cast<int32_t>(it - unique_t.begin());
    }
    // Fallback nearest match if minor FP rounding ever occurs
    int32_t best = -1;
    float best_diff = 1e30f;
    for (size_t i = 0; i < unique_t.size(); ++i) {
        const float d = std::fabs(unique_t[i] - val);
        if (d < best_diff) {
            best_diff = d;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

// Apply ControlNet knot pinning to a strictly decreasing base-clock grid [b_0 -> ... -> 0.0].
// v0.5.0 fix: never snap the final interior knot (k == steps - 1) onto bp, which for end=0.85
// (bp=0.15) would force 3/3 steps to run ControlNet (sigma_end <= sv) and trigger a history reset
// dropping the final step to 1st-order Euler. Instead, ensure grid[steps - 1] stays strictly below
// bp without marking pinned[steps - 1].
void apply_knot_pins_to_grid(
    std::vector<double>& grid,
    const std::vector<float>& knot_pin_b_values,
    std::vector<bool>& pinned) {
    const int32_t steps = static_cast<int32_t>(grid.size()) - 1;
    pinned.assign(grid.size(), false);
    if (knot_pin_b_values.empty() || steps < 2) {
        return;
    }
    const double b0 = grid.front();
    std::vector<double> valid_pins;
    valid_pins.reserve(knot_pin_b_values.size());
    for (float bp : knot_pin_b_values) {
        if (std::isfinite(bp) && static_cast<double>(bp) > 1e-9 && static_cast<double>(bp) < b0 - 1e-9) {
            valid_pins.push_back(static_cast<double>(bp));
        }
    }
    // Sort descending and deduplicate near-identical pin requests.
    std::sort(valid_pins.begin(), valid_pins.end(), std::greater<double>());
    valid_pins.erase(
        std::unique(valid_pins.begin(), valid_pins.end(),
                    [](double a, double b) { return std::fabs(a - b) <= 1e-9; }),
        valid_pins.end());

    for (double bp : valid_pins) {
        int32_t best_k = -1;
        double best_dist = std::numeric_limits<double>::infinity();
        for (int32_t k = 1; k < steps; ++k) {
            if (pinned[static_cast<size_t>(k)]) {
                if (std::fabs(grid[static_cast<size_t>(k)] - bp) <= 1e-9) {
                    best_k = k;
                    break;
                }
                continue;
            }
            // Preserve strict monotonicity against adjacent grid points.
            if (bp < grid[static_cast<size_t>(k - 1)] - 1e-9 &&
                bp > grid[static_cast<size_t>(k + 1)] + 1e-9) {
                const double d = std::fabs(grid[static_cast<size_t>(k)] - bp);
                if (d < best_dist) {
                    best_dist = d;
                    best_k = k;
                }
            }
        }
        if (best_k == steps - 1) {
            // Terminal interior knot guardrail (fixes end=0.85 degradation):
            // Keep pinned[steps - 1] = false so the final step never resets to 1st-order Euler,
            // and if grid[steps - 1] >= bp, nudge it strictly below bp so the final step exits CN.
            if (grid[static_cast<size_t>(best_k)] >= bp - 1e-6) {
                const double nudged = bp * (1.0 - 1e-3);
                if (nudged > grid[static_cast<size_t>(best_k + 1)] + 1e-9 &&
                    nudged < grid[static_cast<size_t>(best_k - 1)] - 1e-9) {
                    grid[static_cast<size_t>(best_k)] = nudged;
                }
            }
        } else if (best_k >= 1 && best_k < steps - 1) {
            grid[static_cast<size_t>(best_k)] = bp;
            pinned[static_cast<size_t>(best_k)] = true;
        }
    }
}

// Shift-invariant semi-log SNR step: delta_lambda = ln(((1 - b_next) * b_curr) / (b_next * (1 - b_curr))).
// Endpoints at b == 1.0 or b == 0.0 are softly regularized for finite log-SNR arithmetic.
double compute_shift_invariant_delta_lambda(double b_curr, double b_next) {
    constexpr double kEps = 1e-4;
    const double bc = std::clamp(b_curr, kEps, 1.0 - kEps);
    const double bn = std::clamp(b_next, kEps, 1.0 - kEps);
    if (bc <= bn) {
        return 0.0;
    }
    const double ratio = ((1.0 - bn) * bc) / (bn * (1.0 - bc));
    return (ratio > 1.0) ? std::log(ratio) : 0.0;
}

// A-stable UniC-2 (bh2) implicit corrector weight theta(h) = 1/(1 - exp(-h)) - 1/h in [0.5, 1.0).
// Approaches exact 2nd-order trapezoidal 0.5 as h -> 0+ and L-stable 1.0 as h -> +inf.
double unic2_theta_bh2(double h) {
    if (!(h > 1e-6)) {
        return 0.5;
    }
    if (h > 40.0) {
        return 1.0 - 1.0 / h;
    }
    const double emh = std::exp(-h);
    const double denom = 1.0 - emh;
    const double theta = (denom > 1e-15) ? (1.0 / denom - 1.0 / h) : 0.5;
    return std::clamp(theta, 0.5, 1.0);
}

// UniC-3-lambda normalized 2nd-order curvature integral weight
// mu2(h) = (2 * (exp(h) - 1) - h * (exp(h) + 1)) / (h^2 * (exp(h) - 1)) in [-0.25, 0.0].
// Approaches exact Simpson weight -1/6 as h -> 0+ and decays smoothly as -1/h for large h.
double unic3_mu2_lambda(double h) {
    if (!(h > 1e-4)) {
        const double h2 = h * h;
        return -1.0 / 6.0 + h2 / 360.0;
    }
    if (h > 40.0) {
        return -1.0 / h;
    }
    const double eh = std::exp(h);
    const double exm1 = std::expm1(h);
    const double denom = h * h * exm1;
    if (!(denom > 1e-18)) {
        return -1.0 / 6.0;
    }
    const double mu2 = (2.0 * exm1 - h * (eh + 1.0)) / denom;
    return std::clamp(mu2, -0.25, 0.0);
}

// UniP-2 (bh2) predictor numerator psi(h) = 1 - h / (exp(h) - 1) in (0, 1).
// Satisfies psi(h) = h/2 - h^2/12 + O(h^4) for small h (exact 2nd-order midpoint) and bounded < 1 for large h.
double unip2_psi_bh2(double h) {
    if (!(h > 1e-6)) {
        return 0.5 * std::max(h, 0.0);
    }
    if (h > 40.0) {
        return 1.0;
    }
    const double exm1 = std::expm1(h);
    const double psi = (exm1 > 1e-15) ? (1.0 - h / exm1) : (0.5 * h);
    return std::clamp(psi, 0.0, 1.0);
}

// Shift-invariant regularized final-step midpoint log-SNR increment
// tilde_h_m = delta_lambda(b_curr, 0.5 * b_curr) = ln((2 - b_curr) / (1 - b_curr)).
// Preserves delta_lambda_v == delta_lambda_a on the final closure step while eliminating Mobius overshoot.
double compute_final_midpoint_tilde_h(double b_curr, double /*shift*/) {
    constexpr double kEps = 1e-4;
    const double bc = std::clamp(b_curr, kEps, 1.0 - kEps);
    return std::log((2.0 - bc) / (1.0 - bc));
}

} // namespace

H3BufferOps H3BufferOps::host_f32() {
    H3BufferOps ops;
    ops.lincomb = [](float* dst, const float* x, float a, const float* y, float b, size_t n) {
        if (n == 0) return;
        if (y == nullptr || b == 0.0f) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = a * x[i];
            }
        } else if (a == 1.0f) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = x[i] + b * y[i];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = a * x[i] + b * y[i];
            }
        }
    };
    ops.copy = [](float* dst, const float* src, size_t n) {
        if (n == 0 || dst == src) return;
        std::memcpy(dst, src, n * sizeof(float));
    };
    return ops;
}

float time_snr_shift_f32(float alpha, float t) {
    if (alpha == 1.0f) {
        return t;
    }
    return (alpha * t) / (1.0f + (alpha - 1.0f) * t);
}

std::vector<float> build_discrete_flow_table_1000(float shift_v) {
    constexpr int32_t kTimesteps = 1000;
    constexpr float kMultiplier = 1000.0f;
    std::vector<float> table(kTimesteps);
    for (int32_t k = 1; k <= kTimesteps; ++k) {
        const float frac = static_cast<float>(k) / static_cast<float>(kTimesteps);
        const float ts = frac * kMultiplier;
        const float t = ts / kMultiplier;
        table[static_cast<size_t>(k - 1)] = time_snr_shift_f32(shift_v, t);
    }
    return table;
}

double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    // Matches ComfyUI/comfy/ldm/minimax/model.py::time_shift_sigma
    const double denom_from = from_shift + sigma * (1.0 - from_shift);
    if (denom_from == 0.0) {
        return 0.0;
    }
    const double base = sigma / denom_from;
    const double denom_to = 1.0 + (to_shift - 1.0) * base;
    if (denom_to == 0.0) {
        return 0.0;
    }
    return (to_shift * base) / denom_to;
}

double sigma_from_base_clock(double b, double shift) {
    if (b <= 0.0) return 0.0;
    if (b >= 1.0) return 1.0;
    if (shift == 1.0) return b;
    const double denom = 1.0 + (shift - 1.0) * b;
    if (denom <= 0.0) return 0.0;
    return (shift * b) / denom;
}

double base_clock_from_sigma(double sigma, double shift) {
    if (sigma <= 0.0) return 0.0;
    if (sigma >= 1.0) return 1.0;
    if (shift == 1.0) return sigma;
    const double denom = shift + (1.0 - shift) * sigma;
    if (denom <= 0.0) return 0.0;
    return sigma / denom;
}

double dsigma_db(double b, double shift) {
    const double bc = std::clamp(b, 0.0, 1.0);
    const double denom = 1.0 + (shift - 1.0) * bc;
    if (denom <= 0.0) return 0.0;
    return shift / (denom * denom);
}

std::vector<float> build_simple_sigmas(int32_t steps, float denoise, float shift_v, float gamma) {
    if (steps <= 0 || !std::isfinite(denoise) || denoise <= 0.0f || !std::isfinite(shift_v) || shift_v <= 0.0f ||
        !std::isfinite(gamma) || gamma <= 0.0f) {
        return {};
    }
    const bool is_linear_gamma = (std::fabs(gamma - 1.0f) <= 1e-6f);
    if (denoise > 0.9999f && is_linear_gamma) {
        // Exact 1000-entry FP32 ComfyUI ModelSamplingDiscreteFlow + SimpleScheduler lookup.
        const std::vector<float> table = build_discrete_flow_table_1000(shift_v);
        return simple_scheduler_from_table(table, steps);
    }

    // Track A fix: analytic starting base clock b_0 = denoise with power warp b_k = b_0 * (1 - k / steps)^gamma.
    // Eliminates int(steps / denoise) truncation bias for partial denoise (e.g. 3-step Pass-2) while
    // remaining 0-ULP bit-identical to ComfyUI for exact dyadic cases such as steps=4, denoise=0.5, gamma=1.0.
    const double b0 = static_cast<double>(std::clamp(denoise, 0.0f, 1.0f));
    const double g = static_cast<double>(gamma);
    std::vector<float> sigs(static_cast<size_t>(steps) + 1u, 0.0f);
    for (int32_t k = 0; k < steps; ++k) {
        const double u = 1.0 - static_cast<double>(k) / static_cast<double>(steps);
        const double bk = is_linear_gamma ? (b0 * u) : (b0 * std::pow(u, g));
        sigs[static_cast<size_t>(k)] = time_snr_shift_f32(shift_v, static_cast<float>(bk));
    }
    sigs[static_cast<size_t>(steps)] = 0.0f;
    return sigs;
}

std::vector<double> build_base_clock_grid(
    int32_t steps,
    float denoise,
    float gamma,
    const std::vector<float>& knot_pin_b_values,
    std::vector<bool>* out_is_pinned) {
    if (out_is_pinned) {
        out_is_pinned->clear();
    }
    if (steps <= 0 || !std::isfinite(denoise) || denoise <= 0.0f || !std::isfinite(gamma) || gamma <= 0.0f) {
        return {};
    }
    const double b0 = static_cast<double>(std::clamp(denoise, 0.0f, 1.0f));
    const double g = static_cast<double>(gamma);
    const bool is_linear_gamma = (std::fabs(gamma - 1.0f) <= 1e-6f);

    std::vector<double> grid(static_cast<size_t>(steps) + 1u, 0.0);
    std::vector<bool> pinned(static_cast<size_t>(steps) + 1u, false);
    for (int32_t k = 0; k < steps; ++k) {
        const double u = 1.0 - static_cast<double>(k) / static_cast<double>(steps);
        grid[static_cast<size_t>(k)] = is_linear_gamma ? (b0 * u) : (b0 * std::pow(u, g));
    }
    grid[static_cast<size_t>(steps)] = 0.0;

    apply_knot_pins_to_grid(grid, knot_pin_b_values, pinned);

    if (out_is_pinned) {
        *out_is_pinned = std::move(pinned);
    }
    return grid;
}

std::vector<double> build_pass2_curvature_grid(
    int32_t steps,
    float denoise,
    const std::vector<float>& knot_pin_b_values,
    std::vector<bool>* out_is_pinned) {
    if (out_is_pinned) {
        out_is_pinned->clear();
    }
    if (steps <= 0 || !std::isfinite(denoise) || denoise <= 0.0f) {
        return {};
    }
    const double b0 = static_cast<double>(std::clamp(denoise, 0.0f, 1.0f));
    std::vector<double> grid;
    if (std::fabs(b0 - 0.50) <= 1e-4 && steps == 3) {
        grid = {0.5000, 0.1321, 0.0367, 0.0};
    } else if (std::fabs(b0 - 0.50) <= 1e-4 && steps == 2) {
        grid = {0.5000, 0.0740, 0.0};
    } else {
        // Curvature-optimal power-law grid concentrating nodes in the high-curvature low-b regime.
        constexpr double kCurvaturePower = 2.5;
        grid.assign(static_cast<size_t>(steps) + 1u, 0.0);
        for (int32_t k = 0; k < steps; ++k) {
            const double u = 1.0 - static_cast<double>(k) / static_cast<double>(steps);
            grid[static_cast<size_t>(k)] = b0 * std::pow(u, kCurvaturePower);
        }
        grid[static_cast<size_t>(steps)] = 0.0;
    }

    std::vector<bool> pinned;
    apply_knot_pins_to_grid(grid, knot_pin_b_values, pinned);
    if (out_is_pinned) {
        *out_is_pinned = std::move(pinned);
    }
    return grid;
}

std::vector<double> build_dual_clock_curvature_grid_v2(
    int32_t steps,
    float denoise,
    float shift_v,
    float shift_a,
    const std::vector<float>& knot_pin_b_values,
    std::vector<bool>* out_is_pinned) {
    if (out_is_pinned) {
        out_is_pinned->clear();
    }
    if (steps <= 0 || !std::isfinite(denoise) || denoise <= 0.0f ||
        !std::isfinite(shift_v) || shift_v <= 0.0f ||
        !std::isfinite(shift_a) || shift_a <= 0.0f) {
        return {};
    }
    const double b0 = static_cast<double>(std::clamp(denoise, 0.0f, 1.0f));
    const double sv = static_cast<double>(shift_v);
    const double sa = static_cast<double>(shift_a);

    // Closed-form cumulative integral of the dual-modality Jacobian curvature density
    // rho_dc(b) = w_v * (sigma_v'(b) + c_k * |sigma_v''(b)| / max(s_v, 1))
    //           + w_a * (sigma_a'(b) + c_k * |sigma_a''(b)| / max(s_a, 1)) + eps
    // Since sigma_m''(b) has constant sign on [0, 1], integral_0^b |sigma_m''(u)| du = |s_m - sigma_m'(b)|.
    constexpr double kWeightV = 0.75;
    constexpr double kWeightA = 0.25;
    constexpr double kCurvBlend = 0.15;
    constexpr double kEps = 1e-6;

    auto curvature_cdf = [&](double b) -> double {
        if (b <= 0.0) return 0.0;
        const double bc = std::clamp(b, 0.0, 1.0);
        const double cur_v = std::fabs(sv - dsigma_db(bc, sv)) / std::max(sv, 1.0);
        const double cur_a = std::fabs(sa - dsigma_db(bc, sa)) / std::max(sa, 1.0);
        return kWeightV * (sigma_from_base_clock(bc, sv) + kCurvBlend * cur_v) +
               kWeightA * (sigma_from_base_clock(bc, sa) + kCurvBlend * cur_a) +
               kEps * bc;
    };

    const double total_mass = curvature_cdf(b0);
    std::vector<double> grid(static_cast<size_t>(steps) + 1u, 0.0);
    grid[0] = b0;
    grid[static_cast<size_t>(steps)] = 0.0;

    for (int32_t k = 1; k < steps; ++k) {
        const double target = total_mass * (1.0 - static_cast<double>(k) / static_cast<double>(steps));
        double lo = 0.0;
        double hi = b0;
        for (int iter = 0; iter < 64; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (curvature_cdf(mid) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        grid[static_cast<size_t>(k)] = 0.5 * (lo + hi);
    }

    // Enforce strict monotonicity defensively in case of extreme parameter ratios.
    for (int32_t k = 1; k < steps; ++k) {
        if (!(grid[static_cast<size_t>(k)] < grid[static_cast<size_t>(k - 1)])) {
            grid[static_cast<size_t>(k)] = std::nextafter(grid[static_cast<size_t>(k - 1)], 0.0);
        }
        if (!(grid[static_cast<size_t>(k)] > 0.0)) {
            grid[static_cast<size_t>(k)] = 1e-12 * static_cast<double>(steps - k);
        }
    }

    std::vector<bool> pinned;
    apply_knot_pins_to_grid(grid, knot_pin_b_values, pinned);
    if (out_is_pinned) {
        *out_is_pinned = std::move(pinned);
    }
    return grid;
}

bool build_abm32_coeffs_from_base_clock(
    const std::vector<double>& base_clock_b,
    float shift_v,
    float shift_a,
    bool lock_audio,
    const std::vector<bool>& restart_flags,
    H3Abm32Schedule& out_sched,
    int32_t max_order,
    int32_t final_kp,
    std::string* err) {
    out_sched = H3Abm32Schedule{};
    if (base_clock_b.size() < 2u) {
        if (err) *err = "build_abm32_coeffs_from_base_clock: base_clock_b must have at least 2 entries";
        return false;
    }
    if (!std::isfinite(shift_v) || shift_v <= 0.0f || !std::isfinite(shift_a) || shift_a <= 0.0f) {
        if (err) *err = "build_abm32_coeffs_from_base_clock: shift_v and shift_a must be finite and > 0";
        return false;
    }
    for (size_t i = 0; i < base_clock_b.size(); ++i) {
        if (!std::isfinite(base_clock_b[i]) || base_clock_b[i] < 0.0 || base_clock_b[i] > 1.0) {
            if (err) *err = "build_abm32_coeffs_from_base_clock: base_clock_b entries must be in [0, 1]";
            return false;
        }
        if (i > 0 && !(base_clock_b[i] < base_clock_b[i - 1])) {
            if (err) *err = "build_abm32_coeffs_from_base_clock: base_clock_b must be strictly decreasing";
            return false;
        }
    }

    const int32_t num_steps = static_cast<int32_t>(base_clock_b.size() - 1u);
    const int32_t eff_max_order = std::clamp(max_order, 1, 3);
    // Red-team guardrail #1: NEVER drop final_kp to 1 (Euler) at sigma_N = 0 when max_order >= 2.
    const int32_t eff_final_kp = (eff_max_order >= 2) ? std::clamp(final_kp, 2, eff_max_order) : 1;

    out_sched.base_clock_b = base_clock_b;
    out_sched.sigmas_v.resize(base_clock_b.size(), 0.0f);
    out_sched.sigmas_a.resize(base_clock_b.size(), 0.0f);
    for (size_t i = 0; i < base_clock_b.size(); ++i) {
        const double b = base_clock_b[i];
        out_sched.sigmas_v[i] = (b <= 0.0) ? 0.0f : time_snr_shift_f32(shift_v, static_cast<float>(b));
        out_sched.sigmas_a[i] = (lock_audio || b <= 0.0)
            ? 0.0f
            : static_cast<float>(sigma_from_base_clock(b, static_cast<double>(shift_a)));
    }

    auto build_modality_coeffs = [&](double shift_m, bool disabled) -> std::vector<StepAbmCoeffs> {
        std::vector<StepAbmCoeffs> coeffs(static_cast<size_t>(num_steps));
        if (disabled) {
            for (int32_t n = 0; n < num_steps; ++n) {
                coeffs[static_cast<size_t>(n)].reset_history = (n == 0);
                coeffs[static_cast<size_t>(n)].k_p = 1;
                coeffs[static_cast<size_t>(n)].k_c = 0;
            }
            return coeffs;
        }

        int32_t hist_len = 0;
        double prev_p[3] = {0.0, 0.0, 0.0};

        for (int32_t n = 0; n < num_steps; ++n) {
            const bool is_restart = (n == 0) ||
                (static_cast<size_t>(n) < restart_flags.size() && restart_flags[static_cast<size_t>(n)]);
            if (is_restart) {
                hist_len = 0;
                prev_p[0] = prev_p[1] = prev_p[2] = 0.0;
            }

            const double bn = base_clock_b[static_cast<size_t>(n)];
            const double b_next = base_clock_b[static_cast<size_t>(n + 1)];
            const double dt_exact = sigma_from_base_clock(b_next, shift_m) - sigma_from_base_clock(bn, shift_m);

            StepAbmCoeffs sc{};
            sc.dt_euler = static_cast<float>(dt_exact);
            sc.reset_history = is_restart;

            if (eff_max_order == 1 || hist_len == 0) {
                // First step or restart step: 1st-order Euler predictor, no backward corrector.
                sc.k_c = 0;
                sc.k_p = 1;
                sc.c0 = static_cast<float>(dt_exact);
                sc.c1 = 0.0f;
                sc.c2 = 0.0f;
                prev_p[0] = dt_exact;
                prev_p[1] = 0.0;
                prev_p[2] = 0.0;
                hist_len = 1;
            } else {
                const double b_prev1 = base_clock_b[static_cast<size_t>(n - 1)];
                const double b_prev2 = (hist_len >= 2) ? base_clock_b[static_cast<size_t>(n - 2)] : b_prev1;
                const double nodes[3] = {bn, b_prev1, b_prev2};

                // Corrector over [b_{n-1}, b_n]: AM2 when hist_len == 1 (or max_order == 2), AM3 when hist_len >= 2.
                const int32_t kc = std::min(eff_max_order, hist_len + 1);
                double alpha[3] = {0.0, 0.0, 0.0};
                integrate_lagrange_dsigma(b_prev1, bn, shift_m, nodes, kc, alpha);

                // Predictor over [b_n, b_{n+1}]:
                // - Interior steps use AB2 (k_p = 2) -> ABM32-PEC.
                // - Final step (n == num_steps - 1) enforces k_p >= 2 (eff_final_kp) to prevent 4x terminal error.
                const int32_t target_kp = (n == num_steps - 1) ? eff_final_kp : 2;
                const int32_t kp = std::min(target_kp, hist_len + 1);
                double p[3] = {0.0, 0.0, 0.0};
                integrate_lagrange_dsigma(bn, b_next, shift_m, nodes, kp, p);

                // Folded PEC update: x_tilde^{(n+1)} = x_tilde^{(n)} + (x^{(n)} - x_tilde^{(n)}) + (x_tilde^{(n+1)} - x^{(n)})
                const double c0 = alpha[0] + p[0];
                const double c1 = (alpha[1] - prev_p[0]) + p[1];
                const double c2 = (alpha[2] - prev_p[1]) + p[2];

                sc.k_c = kc;
                sc.k_p = kp;
                sc.c0 = static_cast<float>(c0);
                sc.c1 = static_cast<float>(c1);
                sc.c2 = static_cast<float>(c2);

                prev_p[0] = p[0];
                prev_p[1] = p[1];
                prev_p[2] = 0.0;
                hist_len = std::min(hist_len + 1, 2);
            }

            coeffs[static_cast<size_t>(n)] = sc;
        }
        return coeffs;
    };

    const std::vector<StepAbmCoeffs> video_coeffs = build_modality_coeffs(static_cast<double>(shift_v), false);
    const std::vector<StepAbmCoeffs> audio_coeffs = build_modality_coeffs(static_cast<double>(shift_a), lock_audio);

    out_sched.steps.resize(static_cast<size_t>(num_steps));
    for (int32_t n = 0; n < num_steps; ++n) {
        H3Abm32StepPlan plan{};
        plan.step = n;
        plan.b = base_clock_b[static_cast<size_t>(n)];
        plan.b_next = base_clock_b[static_cast<size_t>(n + 1)];
        plan.sigma_v = out_sched.sigmas_v[static_cast<size_t>(n)];
        plan.sigma_v_next = out_sched.sigmas_v[static_cast<size_t>(n + 1)];
        plan.sigma_a = out_sched.sigmas_a[static_cast<size_t>(n)];
        plan.sigma_a_next = out_sched.sigmas_a[static_cast<size_t>(n + 1)];
        plan.is_pinned_knot = (static_cast<size_t>(n) < restart_flags.size() && restart_flags[static_cast<size_t>(n)]);
        plan.video = video_coeffs[static_cast<size_t>(n)];
        plan.audio = audio_coeffs[static_cast<size_t>(n)];
        out_sched.steps[static_cast<size_t>(n)] = plan;
    }
    return true;
}

bool build_abm32_schedule(
    const H3Abm32ScheduleConfig& cfg,
    H3Abm32Schedule& out_sched,
    std::string* err) {
    if (cfg.steps <= 0) {
        if (err) *err = "build_abm32_schedule: steps must be >= 1";
        return false;
    }
    std::vector<bool> pinned;
    const std::vector<double> grid = build_base_clock_grid(
        cfg.steps, cfg.denoise, cfg.gamma, cfg.knot_pin_b_values, &pinned);
    if (grid.size() < 2u) {
        if (err) *err = "build_abm32_schedule: invalid denoise or gamma";
        return false;
    }
    std::vector<bool> restart_flags(static_cast<size_t>(cfg.steps), false);
    for (int32_t k = 1; k + 1 < cfg.steps; ++k) {
        if (pinned[static_cast<size_t>(k)]) {
            restart_flags[static_cast<size_t>(k)] = true;
        }
    }
    return build_abm32_coeffs_from_base_clock(
        grid,
        cfg.shift_v,
        cfg.shift_a,
        cfg.lock_audio,
        restart_flags,
        out_sched,
        cfg.max_order,
        cfg.final_kp,
        err);
}

void abm32_step_host_ex(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepAbmCoeffs& coeffs,
    const float* mask_t,
    bool update_history) {
    if (numel == 0 || x == nullptr || v_curr == nullptr) {
        return;
    }
    const float c0 = coeffs.c0;
    const float c1 = coeffs.c1;
    const float c2 = coeffs.c2;
    const float dt_euler = coeffs.dt_euler;
    const bool reset = coeffs.reset_history;

    for (size_t i = 0; i < numel; ++i) {
        const float vc = v_curr[i];
        const float vp1 = (!reset && v_prev1 != nullptr) ? v_prev1[i] : 0.0f;
        const float vp2 = (!reset && v_prev2 != nullptr) ? v_prev2[i] : 0.0f;

        // Red-team guardrail #2: soft-masked pixels (mask_t[i] > 0) fall back to 1st-order Euler.
        const bool force_euler = (mask_t != nullptr && mask_t[i] > 0.0f);
        if (force_euler || reset) {
            x[i] += dt_euler * vc;
        } else {
            x[i] += c0 * vc + c1 * vp1 + c2 * vp2;
        }

        if (update_history) {
            if (v_prev2 != nullptr) {
                v_prev2[i] = reset ? 0.0f : vp1;
            }
            if (v_prev1 != nullptr) {
                v_prev1[i] = vc;
            }
        }
    }
}

void abm32_step_host(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepAbmCoeffs& coeffs,
    const float* mask_t) {
    abm32_step_host_ex(x, v_curr, v_prev1, v_prev2, numel, coeffs, mask_t, true);
}

bool build_unipc_schedule(
    const H3UniPcScheduleConfig& cfg,
    H3UniPcSchedule& out_sched,
    std::string* err) {
    out_sched = H3UniPcSchedule{};
    if (cfg.steps <= 0) {
        if (err) *err = "build_unipc_schedule: steps must be >= 1";
        return false;
    }
    if (!std::isfinite(cfg.denoise) || cfg.denoise <= 0.0f || cfg.denoise > 1.0f) {
        if (err) *err = "build_unipc_schedule: denoise must be in (0, 1]";
        return false;
    }
    if (!std::isfinite(cfg.shift_v) || cfg.shift_v <= 0.0f || !std::isfinite(cfg.shift_a) || cfg.shift_a <= 0.0f) {
        if (err) *err = "build_unipc_schedule: shift_v and shift_a must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.gamma) || cfg.gamma <= 0.0f) {
        if (err) *err = "build_unipc_schedule: gamma must be finite and > 0";
        return false;
    }

    std::vector<bool> pinned;
    const std::vector<double> grid = cfg.use_curvature_grid_v2
        ? build_dual_clock_curvature_grid_v2(
              cfg.steps, cfg.denoise, cfg.shift_v, cfg.shift_a, cfg.knot_pin_b_values, &pinned)
        : (cfg.use_pass2_curvature_grid
               ? build_pass2_curvature_grid(cfg.steps, cfg.denoise, cfg.knot_pin_b_values, &pinned)
               : build_base_clock_grid(cfg.steps, cfg.denoise, cfg.gamma, cfg.knot_pin_b_values, &pinned));
    if (grid.size() < 2u) {
        if (err) *err = "build_unipc_schedule: failed to construct base-clock grid";
        return false;
    }

    const int32_t num_steps = static_cast<int32_t>(grid.size() - 1u);
    const bool use_3m = cfg.enable_unipc_3m && (cfg.max_order >= 3);
    const int32_t eff_max_order = use_3m ? 3 : std::clamp(cfg.max_order, 1, 2);
    const double max_step_ratio_3m =
        (std::isfinite(cfg.max_step_ratio_3m) && cfg.max_step_ratio_3m > 0.0f)
            ? static_cast<double>(cfg.max_step_ratio_3m)
            : 1.6;
    const double c2_clamp_ratio_3m =
        (std::isfinite(cfg.c2_euler_clamp_ratio) && cfg.c2_euler_clamp_ratio >= 0.0f)
            ? static_cast<double>(cfg.c2_euler_clamp_ratio)
            : 0.20;

    std::vector<bool> restart_flags(static_cast<size_t>(num_steps), false);
    for (int32_t k = 1; k + 1 < num_steps; ++k) {
        if (static_cast<size_t>(k) < pinned.size() && pinned[static_cast<size_t>(k)]) {
            restart_flags[static_cast<size_t>(k)] = true;
        }
    }

    out_sched.base_clock_b = grid;
    out_sched.sigmas_v.resize(grid.size(), 0.0f);
    out_sched.sigmas_a.resize(grid.size(), 0.0f);
    for (size_t i = 0; i < grid.size(); ++i) {
        const double b = grid[i];
        out_sched.sigmas_v[i] = (b <= 0.0) ? 0.0f : time_snr_shift_f32(cfg.shift_v, static_cast<float>(b));
        out_sched.sigmas_a[i] = (cfg.lock_audio || b <= 0.0)
            ? 0.0f
            : static_cast<float>(sigma_from_base_clock(b, static_cast<double>(cfg.shift_a)));
    }

    auto build_modality = [&](double shift_m, bool disabled) -> std::vector<StepUniPcCoeffs> {
        std::vector<StepUniPcCoeffs> coeffs(static_cast<size_t>(num_steps));
        if (disabled) {
            for (int32_t n = 0; n < num_steps; ++n) {
                coeffs[static_cast<size_t>(n)].reset_history = (n == 0);
                coeffs[static_cast<size_t>(n)].is_final_closure = (n == num_steps - 1);
                coeffs[static_cast<size_t>(n)].order = 1;
            }
            return coeffs;
        }

        int32_t hist_len = 0;
        double prev_dt = 0.0;
        double prev_h = 0.0;
        double prev2_h = 0.0;
        double prev_p0 = 0.0;
        double prev_p1 = 0.0;

        for (int32_t n = 0; n < num_steps; ++n) {
            // Guardrail 1: ControlNet control_end pinned knot forces order-1 restart.
            const bool is_restart = (n == 0) || restart_flags[static_cast<size_t>(n)];
            if (is_restart) {
                hist_len = 0;
                prev_dt = 0.0;
                prev_h = 0.0;
                prev2_h = 0.0;
                prev_p0 = 0.0;
                prev_p1 = 0.0;
            }

            const double bn = grid[static_cast<size_t>(n)];
            const double b_next = grid[static_cast<size_t>(n + 1)];
            // Guardrail 4: final step sigma_next == 0 uses shift-invariant regularized midpoint closure.
            const bool is_final = (n == num_steps - 1) || (b_next <= 1e-12);
            const double dt_exact = sigma_from_base_clock(b_next, shift_m) - sigma_from_base_clock(bn, shift_m);
            const double h_step = is_final
                ? compute_final_midpoint_tilde_h(bn, shift_m)
                : compute_shift_invariant_delta_lambda(bn, b_next);

            StepUniPcCoeffs sc{};
            sc.dt_euler = static_cast<float>(dt_exact);
            sc.delta_lambda = static_cast<float>(h_step);
            sc.reset_history = is_restart;
            sc.is_final_closure = is_final;

            if (eff_max_order == 1 || hist_len == 0) {
                sc.order = 1;
                sc.c0 = static_cast<float>(dt_exact);
                sc.c1 = 0.0f;
                sc.c2 = 0.0f;
                prev2_h = 0.0;
                prev_dt = dt_exact;
                prev_h = h_step;
                prev_p0 = dt_exact;
                prev_p1 = 0.0;
                hist_len = 1;
            } else if (!use_3m) {
                // Bit-identical UniPC-bh2+ path when enable_unipc_3m == false || max_order < 3.
                // 1) Free-NFE A-stable UniC-2 corrector on previous interval [b_{n-1}, b_n].
                const double theta = unic2_theta_bh2(prev_h);
                const double alpha0 = theta * prev_dt;
                const double alpha1 = (1.0 - theta) * prev_dt;

                // 2) UniP-2 (bh2) predictor on [b_n, b_{n+1}], or regularized tilde_lambda_m midpoint closure on final step.
                const double psi = unip2_psi_bh2(h_step);
                double omega = (prev_h > 1e-9) ? (psi / prev_h) : 0.0;
                omega = is_final ? std::clamp(omega, 0.0, 0.5) : std::clamp(omega, 0.0, 1.0);
                const double p0 = dt_exact * (1.0 + omega);
                const double p1 = -dt_exact * omega;

                // 3) Folded PEC update: x_tilde^{(n+1)} = x_tilde^{(n)} + (x^{(n)} - x_tilde^{(n)}) + (x_tilde^{(n+1)} - x^{(n)})
                const double c0 = alpha0 + p0;
                const double c1 = (alpha1 - prev_p0) + p1;
                const double c2 = -prev_p1;

                sc.order = 2;
                sc.c0 = static_cast<float>(c0);
                sc.c1 = static_cast<float>(c1);
                sc.c2 = static_cast<float>(c2);

                prev2_h = prev_h;
                prev_dt = dt_exact;
                prev_h = h_step;
                prev_p0 = p0;
                prev_p1 = p1;
                hist_len = std::min(hist_len + 1, 2);
            } else {
                // v0.6.0 Dual-Clock UniPC-3M: zero-extra-VRAM folded 3-point implicit UniC-3-lambda.
                const double theta = unic2_theta_bh2(prev_h);
                const double alpha0_bh2 = theta * prev_dt;
                const double alpha1_bh2 = (1.0 - theta) * prev_dt;

                const double psi = unip2_psi_bh2(h_step);
                double omega = (prev_h > 1e-9) ? (psi / prev_h) : 0.0;
                omega = is_final ? std::clamp(omega, 0.0, 0.5) : std::clamp(omega, 0.0, 1.0);
                const double p0 = dt_exact * (1.0 + omega);
                const double p1 = -dt_exact * omega;

                // Guardrail 2: r_n = h_n / h_{n-1} > max_step_ratio_3m falls back to bh2 (c2 = 0, order = 2).
                const double step_ratio = (prev_h > 1e-9)
                    ? (h_step / prev_h)
                    : std::numeric_limits<double>::infinity();
                const bool ratio_ok = (step_ratio <= max_step_ratio_3m);
                const double lin_w = (prev_h > 1e-9 && prev2_h > 1e-9)
                    ? std::clamp(prev2_h / prev_h, 0.0, 1.5)
                    : 0.0;

                double c0 = 0.0;
                double c1 = 0.0;
                double c2 = 0.0;
                int32_t step_order = 2;

                if (hist_len >= 2 && prev2_h > 1e-9 && ratio_ok) {
                    // 3-point implicit UniC-3-lambda correction on [b_{n-1}, b_n] using (v_n, v_{n-1}, v_{n-2}).
                    // Preserves alpha0 + alpha1 + alpha2 == prev_dt identically.
                    const double mu2 = unic3_mu2_lambda(prev_h);
                    const double h_span = prev_h + prev2_h;
                    const double k3 = prev_dt * mu2 * (prev_h * prev_h) / h_span;
                    const double alpha0 = alpha0_bh2 + k3 / prev_h;
                    const double alpha1 = alpha1_bh2 - k3 * (1.0 / prev_h + 1.0 / prev2_h);
                    const double alpha2 = k3 / prev2_h;

                    c0 = alpha0 + p0;
                    c1 = (alpha1 - prev_p0) + p1;
                    c2 = alpha2 - prev_p1;
                    step_order = 3;

                    // Guardrail 3: hard clamp |c2| <= c2_clamp_ratio_3m * |dt_exact|
                    // while preserving c0 + c1 + c2 == dt_exact (and linear-v exactness).
                    const double c2_lim = c2_clamp_ratio_3m * std::fabs(dt_exact) * (1.0 - 1e-6);
                    if (std::fabs(c2) > c2_lim) {
                        const double c2_clamped = std::clamp(c2, -c2_lim, c2_lim);
                        const double delta = c2 - c2_clamped;
                        c0 -= lin_w * delta;
                        c1 += (1.0 + lin_w) * delta;
                        c2 = c2_clamped;
                    }
                } else {
                    // Either hist_len == 1 (startup 2nd-order) or r_n > max_step_ratio_3m (auto bh2 fallback).
                    c0 = alpha0_bh2 + p0;
                    c1 = (alpha1_bh2 - prev_p0) + p1;
                    c2 = -prev_p1;
                    step_order = 2;
                    if (!ratio_ok) {
                        // Explicitly zero c2 on ratio-triggered bh2 fallback, preserving c0 + c1 == dt_exact.
                        const double delta = c2;
                        c0 -= lin_w * delta;
                        c1 += (1.0 + lin_w) * delta;
                        c2 = 0.0;
                    } else {
                        const double c2_lim = c2_clamp_ratio_3m * std::fabs(dt_exact) * (1.0 - 1e-6);
                        if (std::fabs(c2) > c2_lim) {
                            const double c2_clamped = std::clamp(c2, -c2_lim, c2_lim);
                            const double delta = c2 - c2_clamped;
                            c0 -= lin_w * delta;
                            c1 += (1.0 + lin_w) * delta;
                            c2 = c2_clamped;
                        }
                    }
                }

                sc.order = step_order;
                sc.c0 = static_cast<float>(c0);
                sc.c1 = static_cast<float>(c1);
                sc.c2 = static_cast<float>(c2);

                prev2_h = prev_h;
                prev_dt = dt_exact;
                prev_h = h_step;
                prev_p0 = p0;
                prev_p1 = p1;
                hist_len = std::min(hist_len + 1, 3);
            }
            coeffs[static_cast<size_t>(n)] = sc;
        }
        return coeffs;
    };

    const std::vector<StepUniPcCoeffs> video_coeffs = build_modality(static_cast<double>(cfg.shift_v), false);
    const std::vector<StepUniPcCoeffs> audio_coeffs = build_modality(static_cast<double>(cfg.shift_a), cfg.lock_audio);

    out_sched.steps.resize(static_cast<size_t>(num_steps));
    for (int32_t n = 0; n < num_steps; ++n) {
        H3UniPcStepPlan plan{};
        plan.step = n;
        plan.b = grid[static_cast<size_t>(n)];
        plan.b_next = grid[static_cast<size_t>(n + 1)];
        plan.sigma_v = out_sched.sigmas_v[static_cast<size_t>(n)];
        plan.sigma_v_next = out_sched.sigmas_v[static_cast<size_t>(n + 1)];
        plan.sigma_a = out_sched.sigmas_a[static_cast<size_t>(n)];
        plan.sigma_a_next = out_sched.sigmas_a[static_cast<size_t>(n + 1)];
        plan.is_pinned_knot = restart_flags[static_cast<size_t>(n)];
        plan.video = video_coeffs[static_cast<size_t>(n)];
        plan.audio = audio_coeffs[static_cast<size_t>(n)];
        out_sched.steps[static_cast<size_t>(n)] = plan;
    }
    return true;
}

StepUniPcCoeffs reintegrate_unipc_true_nodes(
    double b_curr,
    double b_next,
    double b_prev_true,
    double b_prev2_true,
    float shift,
    int32_t avail_history,
    bool is_final_step) {
    StepUniPcCoeffs sc{};
    const double s = static_cast<double>(shift);
    const double dt_exact = sigma_from_base_clock(b_next, s) - sigma_from_base_clock(b_curr, s);
    const bool final_leg = is_final_step || (b_next <= 1e-12);
    const double h_step = final_leg
        ? compute_final_midpoint_tilde_h(b_curr, s)
        : compute_shift_invariant_delta_lambda(b_curr, b_next);

    sc.dt_euler = static_cast<float>(dt_exact);
    sc.delta_lambda = static_cast<float>(h_step);
    sc.is_final_closure = final_leg;

    if (avail_history <= 0 || !(b_prev_true > b_curr + 1e-12) || !std::isfinite(s) || s <= 0.0) {
        sc.reset_history = (avail_history <= 0);
        sc.order = 1;
        sc.c0 = static_cast<float>(dt_exact);
        sc.c1 = 0.0f;
        sc.c2 = 0.0f;
        return sc;
    }

    // Compute true shift-invariant log-SNR spacing from the last genuinely evaluated node b_prev_true.
    const double h_prev_true = compute_shift_invariant_delta_lambda(b_prev_true, b_curr);
    if (!(h_prev_true > 1e-9)) {
        sc.reset_history = false;
        sc.order = 1;
        sc.c0 = static_cast<float>(dt_exact);
        sc.c1 = 0.0f;
        sc.c2 = 0.0f;
        return sc;
    }

    const double psi = unip2_psi_bh2(h_step);
    double omega = psi / h_prev_true;
    omega = final_leg ? std::clamp(omega, 0.0, 0.5) : std::clamp(omega, 0.0, 1.0);

    // Optional 3-node true-node curvature refinement on interior steps when 2 true history nodes exist
    // (still preserving exact c0 + c1 + c2 == dt_euler and bounded non-overshooting weights).
    if (!final_leg && avail_history >= 2 && b_prev2_true > b_prev_true + 1e-12) {
        const double h_prev2_true = compute_shift_invariant_delta_lambda(b_prev2_true, b_prev_true);
        if (h_prev2_true > 1e-9) {
            const double h_span = h_prev_true + h_prev2_true;
            const double c2_raw = dt_exact * (0.25 * psi * (h_step / h_span)) * (h_prev_true / h_prev2_true);
            const double c2_lim = 0.15 * std::fabs(dt_exact);
            const double c2 = std::clamp(c2_raw, -c2_lim, c2_lim);
            const double p0 = dt_exact * (1.0 + omega) + c2 * (h_prev2_true / h_span);
            const double p1 = -dt_exact * omega - c2 * (1.0 + h_prev2_true / h_span);
            sc.order = 2;
            sc.reset_history = false;
            sc.c0 = static_cast<float>(p0);
            sc.c1 = static_cast<float>(p1);
            sc.c2 = static_cast<float>(c2);
            return sc;
        }
    }

    sc.order = 2;
    sc.reset_history = false;
    sc.c0 = static_cast<float>(dt_exact * (1.0 + omega));
    sc.c1 = static_cast<float>(-dt_exact * omega);
    sc.c2 = 0.0f;
    return sc;
}

void unipc_step_host(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepUniPcCoeffs& coeffs,
    const float* mask_t,
    bool update_history) {
    if (numel == 0 || x == nullptr || v_curr == nullptr) {
        return;
    }
    const float c0 = coeffs.c0;
    const float c1 = coeffs.c1;
    const float c2 = coeffs.c2;
    const float dt_euler = coeffs.dt_euler;
    const bool reset = coeffs.reset_history;
    const bool first_order = (coeffs.order <= 1);

    for (size_t i = 0; i < numel; ++i) {
        const float vc = v_curr[i];
        const float vp1 = (!reset && v_prev1 != nullptr) ? v_prev1[i] : 0.0f;
        const float vp2 = (!reset && v_prev2 != nullptr) ? v_prev2[i] : 0.0f;

        const bool force_euler = (mask_t != nullptr && mask_t[i] > 0.0f);
        if (force_euler || reset || first_order) {
            x[i] += dt_euler * vc;
        } else {
            x[i] += c0 * vc + c1 * vp1 + c2 * vp2;
        }

        if (update_history) {
            if (v_prev2 != nullptr) {
                v_prev2[i] = reset ? 0.0f : vp1;
            }
            if (v_prev1 != nullptr) {
                v_prev1[i] = vc;
            }
        }
    }
}

H3TimestepSchedule collect_unique_timesteps(
    const std::vector<float>& sigmas_v,
    float shift_v,
    float shift_a,
    bool lock_audio,
    bool has_visual_cond,
    bool has_audio_cond) {
    H3TimestepSchedule sched;
    sched.sigmas_v = sigmas_v;
    sched.sigmas_a.resize(sigmas_v.size(), 0.0f);
    for (size_t i = 0; i < sigmas_v.size(); ++i) {
        const double sv = static_cast<double>(sigmas_v[i]);
        sched.sigmas_a[i] = (sv <= 0.0)
            ? 0.0f
            : static_cast<float>(time_shift_sigma(sv, static_cast<double>(shift_v), static_cast<double>(shift_a)));
    }

    if (sigmas_v.size() < 2) {
        if (has_visual_cond) sched.unique_t.push_back(VISUAL_COND_TIMESTEP);
        if (has_audio_cond || lock_audio) sched.unique_t.push_back(AUDIO_COND_TIMESTEP);
        std::sort(sched.unique_t.begin(), sched.unique_t.end());
        sched.unique_t.erase(std::unique(sched.unique_t.begin(), sched.unique_t.end()), sched.unique_t.end());
        return sched;
    }

    const int32_t num_steps = static_cast<int32_t>(sigmas_v.size() - 1);
    sched.step_maps.resize(static_cast<size_t>(num_steps));
    sched.unique_t.reserve(static_cast<size_t>(num_steps) * 2 + 4);

    if (has_visual_cond) {
        sched.unique_t.push_back(VISUAL_COND_TIMESTEP);
    }
    if (has_audio_cond || lock_audio) {
        sched.unique_t.push_back(AUDIO_COND_TIMESTEP);
    }

    for (int32_t s = 0; s < num_steps; ++s) {
        auto& m = sched.step_maps[static_cast<size_t>(s)];
        m.step = s;
        m.sigma_v = sigmas_v[static_cast<size_t>(s)];
        m.sigma_v_next = sigmas_v[static_cast<size_t>(s + 1)];
        m.sigma_a = sched.sigmas_a[static_cast<size_t>(s)];
        m.sigma_a_next = sched.sigmas_a[static_cast<size_t>(s + 1)];

        // Matches MiniMaxH3Model._forward: sigma_v = (timestep / 1000.0).float().clamp(min=1e-6)
        const float sv_clamped = std::max(m.sigma_v, MIN_SIGMA_CLAMP);
        const float sa_clamped = static_cast<float>(
            time_shift_sigma(static_cast<double>(sv_clamped),
                             static_cast<double>(shift_v),
                             static_cast<double>(shift_a)));

        m.t_v = 1.0f - sv_clamped;
        m.t_a = lock_audio ? AUDIO_COND_TIMESTEP : (1.0f - sa_clamped);
        m.t_vcond = std::max(m.t_v, VISUAL_COND_TIMESTEP);
        m.t_acond = std::max(m.t_a, AUDIO_COND_TIMESTEP);

        sched.unique_t.push_back(m.t_v);
        sched.unique_t.push_back(m.t_a);
        if (has_visual_cond) {
            sched.unique_t.push_back(m.t_vcond);
        }
        if (has_audio_cond) {
            sched.unique_t.push_back(m.t_acond);
        }
    }

    std::sort(sched.unique_t.begin(), sched.unique_t.end());
    sched.unique_t.erase(std::unique(sched.unique_t.begin(), sched.unique_t.end()), sched.unique_t.end());

    for (auto& m : sched.step_maps) {
        m.idx_v = find_timestep_index(sched.unique_t, m.t_v);
        m.idx_a = find_timestep_index(sched.unique_t, m.t_a);
        m.idx_vcond = has_visual_cond ? find_timestep_index(sched.unique_t, m.t_vcond) : -1;
        m.idx_acond = (has_audio_cond || lock_audio) ? find_timestep_index(sched.unique_t, m.t_acond) : -1;
    }

    return sched;
}

void euler_step_av(
    float* video_x,
    const float* v_pred_video,
    size_t video_numel,
    float sigma_v,
    float sigma_v_next,
    float* audio_x,
    const float* v_pred_audio,
    size_t audio_numel,
    float sigma_a,
    float sigma_a_next,
    bool lock_audio) {
    const float dt_v = sigma_v_next - sigma_v;
    for (size_t i = 0; i < video_numel; ++i) {
        video_x[i] += dt_v * v_pred_video[i];
    }
    if (!lock_audio && audio_x != nullptr && v_pred_audio != nullptr) {
        const float dt_a = sigma_a_next - sigma_a;
        for (size_t i = 0; i < audio_numel; ++i) {
            audio_x[i] += dt_a * v_pred_audio[i];
        }
    }
}

bool H3Sampler::sample(
    const H3SampleConfig& cfg,
    const std::vector<float>& explicit_sigmas_v,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    float* v_pred_video_scratch,
    size_t video_numel,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    float* v_pred_audio_scratch,
    size_t audio_numel,
    const StepVelocityFn& step_fn,
    std::string* err,
    bool has_visual_cond,
    bool has_audio_cond,
    const H3BufferOps& ops) {
    if (!step_fn) {
        if (err) *err = "H3Sampler::sample: step_fn callback is empty";
        return false;
    }
    if (!ops.lincomb || !ops.copy) {
        if (err) *err = "H3Sampler::sample: invalid H3BufferOps";
        return false;
    }
    if (video_numel > 0 && (video_noise == nullptr || video_out == nullptr || v_pred_video_scratch == nullptr)) {
        if (err) *err = "H3Sampler::sample: null video buffer pointer";
        return false;
    }
    if (audio_numel > 0 && (audio_out == nullptr || (!cfg.lock_audio && (audio_noise == nullptr || v_pred_audio_scratch == nullptr)))) {
        if (err) *err = "H3Sampler::sample: null audio buffer pointer";
        return false;
    }
    if (cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample: lock_audio=true requires non-null audio_init";
        return false;
    }

    const std::vector<float> sigmas_v = explicit_sigmas_v.empty()
        ? build_simple_sigmas(cfg.steps, cfg.denoise, cfg.shift_v)
        : explicit_sigmas_v;

    if (sigmas_v.size() < 2) {
        if (err) *err = "H3Sampler::sample: sigma schedule must have at least 2 entries";
        return false;
    }

    const bool need_init_mix = (cfg.denoise < 0.9999f) || (sigmas_v[0] < 0.9999f);
    if (need_init_mix && video_numel > 0 && video_init == nullptr) {
        if (err) *err = "H3Sampler::sample: denoise < 1.0 requires non-null video_init";
        return false;
    }
    if (need_init_mix && !cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample: denoise < 1.0 requires non-null audio_init";
        return false;
    }

    const H3TimestepSchedule sched = collect_unique_timesteps(
        sigmas_v, cfg.shift_v, cfg.shift_a, cfg.lock_audio, has_visual_cond, has_audio_cond);
    const int32_t total_steps = static_cast<int32_t>(sched.step_maps.size());

    // Initialize x_0 in native video & audio latent spaces (matches CONST.noise_scaling + ModelSamplingAV).
    const float sv0 = sched.sigmas_v[0];
    if (video_init != nullptr && (1.0f - sv0) != 0.0f) {
        ops.lincomb(video_out, video_noise, sv0, video_init, 1.0f - sv0, video_numel);
    } else {
        ops.lincomb(video_out, video_noise, sv0, nullptr, 0.0f, video_numel);
    }

    if (cfg.lock_audio) {
        ops.copy(audio_out, audio_init, audio_numel);
    } else {
        const float sa0 = sched.sigmas_a[0];
        if (audio_init != nullptr && (1.0f - sa0) != 0.0f) {
            ops.lincomb(audio_out, audio_noise, sa0, audio_init, 1.0f - sa0, audio_numel);
        } else {
            ops.lincomb(audio_out, audio_noise, sa0, nullptr, 0.0f, audio_numel);
        }
    }

    for (int32_t s = 0; s < total_steps; ++s) {
        H3StepContext ctx;
        ctx.step = s;
        ctx.total_steps = total_steps;
        ctx.use_spark = (s >= cfg.dense_steps);
        ctx.spark_topk = cfg.spark_topk;
        ctx.lock_audio = cfg.lock_audio;
        ctx.reuse_kv = cfg.reuse_kv;
        ctx.tmap = sched.step_maps[static_cast<size_t>(s)];

        if (!step_fn(ctx, video_out, audio_out, v_pred_video_scratch, v_pred_audio_scratch, err)) {
            return false;
        }

        const float dt_v = ctx.tmap.sigma_v_next - ctx.tmap.sigma_v;
        ops.lincomb(video_out, video_out, 1.0f, v_pred_video_scratch, dt_v, video_numel);

        if (!cfg.lock_audio && audio_numel > 0) {
            const float dt_a = ctx.tmap.sigma_a_next - ctx.tmap.sigma_a;
            ops.lincomb(audio_out, audio_out, 1.0f, v_pred_audio_scratch, dt_a, audio_numel);
        }
    }

    return true;
}

bool H3Sampler::sample_host(
    const H3SampleConfig& cfg,
    const std::vector<float>& explicit_sigmas_v,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    size_t video_numel,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    size_t audio_numel,
    const StepVelocityFn& step_fn,
    std::string* err,
    bool has_visual_cond,
    bool has_audio_cond) {
    std::vector<float> v_pred_video(std::max<size_t>(video_numel, 1), 0.0f);
    std::vector<float> v_pred_audio(std::max<size_t>(audio_numel, 1), 0.0f);
    return sample(
        cfg,
        explicit_sigmas_v,
        video_noise,
        video_init,
        video_out,
        v_pred_video.data(),
        video_numel,
        audio_noise,
        audio_init,
        audio_out,
        v_pred_audio.data(),
        audio_numel,
        step_fn,
        err,
        has_visual_cond,
        has_audio_cond,
        H3BufferOps::host_f32());
}

bool H3Sampler::sample_abm32_host(
    const H3SampleConfig& cfg,
    const H3Abm32ScheduleConfig& abm_cfg,
    const H3Abm32Schedule* explicit_abm_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    size_t video_numel,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    size_t audio_numel,
    const StepVelocityFn& step_fn,
    std::string* err,
    bool has_visual_cond,
    bool has_audio_cond,
    const float* video_mask_t,
    const float* audio_mask_t) {
    if (!step_fn) {
        if (err) *err = "H3Sampler::sample_abm32_host: step_fn callback is empty";
        return false;
    }
    if (video_numel > 0 && (video_noise == nullptr || video_out == nullptr)) {
        if (err) *err = "H3Sampler::sample_abm32_host: null video buffer pointer";
        return false;
    }
    if (audio_numel > 0 && (audio_out == nullptr || (!cfg.lock_audio && audio_noise == nullptr))) {
        if (err) *err = "H3Sampler::sample_abm32_host: null audio buffer pointer";
        return false;
    }
    if (cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample_abm32_host: lock_audio=true requires non-null audio_init";
        return false;
    }

    H3Abm32Schedule built_sched;
    const H3Abm32Schedule* abm_sched = explicit_abm_sched;
    if (abm_sched == nullptr) {
        H3Abm32ScheduleConfig eff_abm = abm_cfg;
        if (eff_abm.steps <= 0) eff_abm.steps = cfg.steps;
        eff_abm.lock_audio = cfg.lock_audio;
        if (!build_abm32_schedule(eff_abm, built_sched, err)) {
            return false;
        }
        abm_sched = &built_sched;
    }

    if (abm_sched->sigmas_v.size() < 2u || abm_sched->steps.size() + 1u != abm_sched->sigmas_v.size()) {
        if (err) *err = "H3Sampler::sample_abm32_host: invalid ABM32 schedule";
        return false;
    }

    const float sv0 = abm_sched->sigmas_v[0];
    const bool need_init_mix = (abm_cfg.denoise < 0.9999f) || (sv0 < 0.9999f);
    if (need_init_mix && video_numel > 0 && video_init == nullptr) {
        if (err) *err = "H3Sampler::sample_abm32_host: denoise < 1.0 requires non-null video_init";
        return false;
    }
    if (need_init_mix && !cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample_abm32_host: denoise < 1.0 requires non-null audio_init";
        return false;
    }

    const H3TimestepSchedule tsched = collect_unique_timesteps(
        abm_sched->sigmas_v, cfg.shift_v, cfg.shift_a, cfg.lock_audio, has_visual_cond, has_audio_cond);
    const int32_t total_steps = static_cast<int32_t>(abm_sched->steps.size());

    const H3BufferOps ops = H3BufferOps::host_f32();
    if (video_numel > 0) {
        if (video_init != nullptr && (1.0f - sv0) != 0.0f) {
            ops.lincomb(video_out, video_noise, sv0, video_init, 1.0f - sv0, video_numel);
        } else {
            ops.lincomb(video_out, video_noise, sv0, nullptr, 0.0f, video_numel);
        }
    }
    if (audio_numel > 0) {
        if (cfg.lock_audio) {
            ops.copy(audio_out, audio_init, audio_numel);
        } else {
            const float sa0 = abm_sched->sigmas_a[0];
            if (audio_init != nullptr && (1.0f - sa0) != 0.0f) {
                ops.lincomb(audio_out, audio_noise, sa0, audio_init, 1.0f - sa0, audio_numel);
            } else {
                ops.lincomb(audio_out, audio_noise, sa0, nullptr, 0.0f, audio_numel);
            }
        }
    }

    std::vector<float> v_pred_video(std::max<size_t>(video_numel, 1u), 0.0f);
    std::vector<float> v_pred_audio(std::max<size_t>(audio_numel, 1u), 0.0f);
    std::vector<float> v_hist1_video(std::max<size_t>(video_numel, 1u), 0.0f);
    std::vector<float> v_hist2_video(std::max<size_t>(video_numel, 1u), 0.0f);
    std::vector<float> v_hist1_audio(std::max<size_t>(audio_numel, 1u), 0.0f);
    std::vector<float> v_hist2_audio(std::max<size_t>(audio_numel, 1u), 0.0f);

    for (int32_t s = 0; s < total_steps; ++s) {
        H3StepContext ctx;
        ctx.step = s;
        ctx.total_steps = total_steps;
        ctx.use_spark = (s >= cfg.dense_steps);
        ctx.spark_topk = cfg.spark_topk;
        ctx.lock_audio = cfg.lock_audio;
        ctx.reuse_kv = cfg.reuse_kv;
        ctx.tmap = tsched.step_maps[static_cast<size_t>(s)];

        if (!step_fn(ctx, video_out, audio_out, v_pred_video.data(), v_pred_audio.data(), err)) {
            return false;
        }

        const H3Abm32StepPlan& plan = abm_sched->steps[static_cast<size_t>(s)];
        if (video_numel > 0) {
            abm32_step_host(
                video_out,
                v_pred_video.data(),
                v_hist1_video.data(),
                v_hist2_video.data(),
                video_numel,
                plan.video,
                video_mask_t);
        }
        if (!cfg.lock_audio && audio_numel > 0) {
            abm32_step_host(
                audio_out,
                v_pred_audio.data(),
                v_hist1_audio.data(),
                v_hist2_audio.data(),
                audio_numel,
                plan.audio,
                audio_mask_t);
        }
    }
    return true;
}

} // namespace r9700::models::h3

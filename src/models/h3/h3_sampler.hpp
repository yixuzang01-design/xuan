#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::models::h3 {

inline constexpr float VISUAL_COND_TIMESTEP = 0.999f;
inline constexpr float AUDIO_COND_TIMESTEP = 1.0f;
inline constexpr float MIN_SIGMA_CLAMP = 1e-6f;

struct H3SampleConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;      // First dense_steps run Dense attention; remaining run Spark
    float spark_topk = 0.20f;
    bool lock_audio = false;      // true: audio stays at audio_init, only acts as t_a=1.0 condition
    bool reuse_kv = false;        // Experimental approximate static-prefix KV reuse (off by default; not lossless in bidirectional DiT; forced false when cfg_scale > 1.0f)
};

// Per-step timestep & AdaLN table index mapping (each index is in [0, unique_t.size()) or -1 if unused).
// Note: in H3DiTBlock, mod_row = idx * 3 + modality_tag (0=text, 1=audio, 2=video).
struct H3StepTimestepMap {
    int32_t step = 0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    float t_v = 0.0f;
    float t_a = 0.0f;
    float t_vcond = VISUAL_COND_TIMESTEP;
    float t_acond = AUDIO_COND_TIMESTEP;
    int32_t idx_v = -1;
    int32_t idx_a = -1;
    int32_t idx_vcond = -1;
    int32_t idx_acond = -1;
};

struct H3TimestepSchedule {
    std::vector<float> sigmas_v;              // [steps + 1], ending in 0.0f
    std::vector<float> sigmas_a;              // [steps + 1], mapped via time_shift_sigma
    std::vector<float> unique_t;              // Sorted ascending unique timesteps for H3AdalnPrecomputer
    std::vector<H3StepTimestepMap> step_maps; // [steps]
};

// Step context passed to StepVelocityFn during H3Sampler::sample.
struct H3StepContext {
    int32_t step = 0;
    int32_t total_steps = 0;
    bool use_spark = false;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool reuse_kv = false;        // Experimental approximate KV reuse flag (off by default; forced false when cfg_scale > 1.0f)
    H3StepTimestepMap tmap{};
};

// Callback predicting native-stream velocities (v_pred_video, v_pred_audio) matching ComfyUI _forward (-out).
// Buffers video_x / audio_x / v_pred_video / v_pred_audio may reside on host or device as agreed by caller,
// provided custom buffer ops (or default host F32 ops) match.
using StepVelocityFn = std::function<bool(
    const H3StepContext& ctx,
    const float* video_x,
    const float* audio_x,
    float* v_pred_video,
    float* v_pred_audio,
    std::string* err)>;

// Optional custom vector math hooks so H3Sampler can drive either CPU F32 buffers or GPU device buffers
// without touching HIP runtime directly.
struct H3BufferOps {
    // dst[i] = a * x[i] + b * y[i]  (if y == nullptr or b == 0, dst[i] = a * x[i])
    std::function<void(float* dst, const float* x, float a, const float* y, float b, size_t n)> lincomb;
    // dst[i] = src[i]
    std::function<void(float* dst, const float* src, size_t n)> copy;

    static H3BufferOps host_f32();
};

// Exact ComfyUI time_snr_shift in FP32 matching ModelSamplingDiscreteFlow.sigma().
float time_snr_shift_f32(float alpha, float t);

// Build the exact 1000-entry FP32 DiscreteFlow sigma table matching ComfyUI ModelSamplingDiscreteFlow.
// Exposed as single source of truth so H3DualPassScheduler and H3Sampler stay 0-ULP bit-identical.
std::vector<float> build_discrete_flow_table_1000(float shift_v = 12.0f);

// Closed-form flow shift conversion matching ComfyUI/comfy/ldm/minimax/model.py::time_shift_sigma.
double time_shift_sigma(double sigma, double from_shift, double to_shift);

// Base-clock <-> modality sigma transforms for shared base clock b in [0, 1] and shift s > 0:
//   sigma_m(b) = (s * b) / (1 + (s - 1) * b)
//   sigma_m'(b) = s / (1 + (s - 1) * b)^2
double sigma_from_base_clock(double b, double shift);
double base_clock_from_sigma(double sigma, double shift);
double dsigma_db(double b, double shift);

// Exact ComfyUI ModelSamplingDiscreteFlow(shift=shift_v, timesteps=1000) + SimpleScheduler.
// Track A fixes:
// - Full denoise (denoise > 0.9999f && gamma == 1.0f): exact 1000-entry FP32 table lookup (0-ULP ComfyUI parity).
// - Partial denoise or gamma != 1.0f: analytic starting base clock b_0 = denoise with power schedule
//   b_k = b_0 * (1 - k / steps)^gamma (eliminates int(steps / denoise) truncation offset; default gamma=1.0
//   preserves bit-exact 4-step denoise=0.50 ComfyUI parity; Pass-2 --fast-master supports gamma=1.25).
std::vector<float> build_simple_sigmas(
    int32_t steps,
    float denoise = 1.0f,
    float shift_v = 12.0f,
    float gamma = 1.0f);

// Build strictly decreasing shared base-clock grid b in [b_0 -> 0] with optional ControlNet Knot-Pinning.
// Each finite value in knot_pin_b_values inside (0, b_0) (e.g. b_end = 1.0f - end = 0.60f for end=0.40)
// snaps the nearest available interior grid knot while preserving strict monotonicity.
std::vector<double> build_base_clock_grid(
    int32_t steps,
    float denoise = 1.0f,
    float gamma = 1.0f,
    const std::vector<float>& knot_pin_b_values = {},
    std::vector<bool>* out_is_pinned = nullptr);

// Per-step Dual-Clock b-Exact ABM32-PEC scalar velocity weights for GPU fused step kernel & CPU reference.
// State update for unmasked pixels:  x^{(n+1)} = x^{(n)} + c0 * v^{(n)} + c1 * v^{(n-1)} + c2 * v^{(n-2)}
// Red-team guardrail #2: soft-masked pixels (m_t > 0) MUST fall back to x += dt_euler * v^{(n)}.
struct StepAbmCoeffs {
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float dt_euler = 0.0f;
    bool reset_history = false;
    int32_t k_p = 1;
    int32_t k_c = 0;
};

struct H3Abm32ScheduleConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    float gamma = 1.0f;                    // Base-clock power warp (1.0 = linear; 1.25 for Pass-2 --fast-master)
    bool lock_audio = false;
    std::vector<float> knot_pin_b_values;  // Optional ControlNet boundary knots b_end = 1 - end to pin & restart
    int32_t max_order = 3;                 // 3 = ABM32-PEC (AM3 corrector + AB2 predictor), 2 = ABM22, 1 = Euler
    int32_t final_kp = 2;                  // Red-team guardrail #1: clamped to >= 2 at sigma_N=0 when max_order>=2 and history allows
};

struct H3Abm32StepPlan {
    int32_t step = 0;
    double b = 0.0;
    double b_next = 0.0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    bool is_pinned_knot = false;
    StepAbmCoeffs video{};
    StepAbmCoeffs audio{};
};

struct H3Abm32Schedule {
    std::vector<double> base_clock_b;      // [steps + 1], strictly decreasing from b_0 to 0.0
    std::vector<float> sigmas_v;           // [steps + 1], ending in 0.0f
    std::vector<float> sigmas_a;           // [steps + 1], ending in 0.0f
    std::vector<H3Abm32StepPlan> steps;    // [steps]
};

// Build Dual-Clock b-Exact ABM32-PEC schedule and exact quadrature weights (c0, c1, c2, dt_euler, reset_history).
bool build_abm32_schedule(
    const H3Abm32ScheduleConfig& cfg,
    H3Abm32Schedule& out_sched,
    std::string* err = nullptr);

// Build Dual-Clock b-Exact ABM32-PEC coefficients from an explicit decreasing base-clock grid and optional restart flags.
bool build_abm32_coeffs_from_base_clock(
    const std::vector<double>& base_clock_b,
    float shift_v,
    float shift_a,
    bool lock_audio,
    const std::vector<bool>& restart_flags,
    H3Abm32Schedule& out_sched,
    int32_t max_order = 3,
    int32_t final_kp = 2,
    std::string* err = nullptr);

// Single-modality CPU reference fused ABM32-PEC step with optional m_t > 0 Euler fallback guardrail.
void abm32_step_host(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepAbmCoeffs& coeffs,
    const float* mask_t = nullptr);

// v0.5.0 overload supporting DC-FBCache update_history=false without shifting history ring.
void abm32_step_host_ex(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepAbmCoeffs& coeffs,
    const float* mask_t,
    bool update_history);

// ========================[ v0.5.0 Dual-Clock UniPC-bh2+ & v0.6.0 UniPC-3M / Curvature-Grid 2.0 ]========================
enum class H3SolverKind : uint8_t {
    Euler = 0,
    Abm32 = 1,
    UniPcBh2 = 2,
    UniPc3M = 3,
};

// Pass-2 curvature-optimal base-clock grids (v0.5.0 advisory §3.1):
// - denoise=0.50, steps=3 -> [0.5000, 0.1321, 0.0367, 0.0] (Track A+ master)
// - denoise=0.50, steps=2 -> [0.5000, 0.0740, 0.0] (Draft preview)
// - Generalized analytic curvature-optimal warp for other denoise/steps values.
std::vector<double> build_pass2_curvature_grid(
    int32_t steps,
    float denoise = 0.50f,
    const std::vector<float>& knot_pin_b_values = {},
    std::vector<bool>* out_is_pinned = nullptr);

// v0.6.0 Curvature-Grid 2.0: equidistributes base-clock knots by dual-modality Jacobian curvature
// density rho_dc(b) so final |delta_sigma_v| is compressed ~5x (0.480 -> ~0.095 at 12 steps).
// Preserves strict monotonicity and safe ControlNet knot-pinning (never collapses final knot for end=0.85).
std::vector<double> build_dual_clock_curvature_grid_v2(
    int32_t steps,
    float denoise = 1.0f,
    float shift_v = 12.0f,
    float shift_a = 3.0f,
    const std::vector<float>& knot_pin_b_values = {},
    std::vector<bool>* out_is_pinned = nullptr);

// Per-step Dual-Clock UniPC-bh2+ / UniPC-3M coefficients (shift-invariant semi-log SNR step delta_lambda_v == delta_lambda_a).
// Update rule on unmasked pixels: x^{(n+1)} = x^{(n)} + c0 * v^{(n)} + c1 * v^{(n-1)} + c2 * v^{(n-2)}
// with optional A-stable UniC-2/UniC-3-lambda interior correction and regularized final-step midpoint closure.
struct StepUniPcCoeffs {
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float dt_euler = 0.0f;
    float delta_lambda = 0.0f;
    bool reset_history = false;
    bool is_final_closure = false;
    int32_t order = 1; // 1 = Euler/startup, 2 = UniPC-bh2+, 3 = UniPC-3M
};

struct H3UniPcScheduleConfig {
    int32_t steps = 14;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    float gamma = 1.0f;
    bool lock_audio = false;
    bool use_pass2_curvature_grid = false;
    bool use_curvature_grid_v2 = false;      // v0.6.0 Curvature-Grid 2.0 (dual-modality Jacobian density)
    bool enable_unipc_3m = false;            // v0.6.0 3-point implicit UniC-3-lambda when max_order >= 3
    float max_step_ratio_3m = 1.6f;          // Auto-fallback to bh2 when r_n = h_n / h_{n-1} > 1.6
    float c2_euler_clamp_ratio = 0.20f;      // Hard clamp |c2| <= 0.20 * |dt_euler|
    std::vector<float> knot_pin_b_values;
    int32_t max_order = 2; // 2 = UniPC-bh2+, 3 = UniPC-3M
    float tvd_beta = 0.0f; // 0.0 = off (100% lossless); >0 = 24-ch isotropic voxel soft TVD gate
};

struct H3UniPcStepPlan {
    int32_t step = 0;
    double b = 0.0;
    double b_next = 0.0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    bool is_pinned_knot = false;
    StepUniPcCoeffs video{};
    StepUniPcCoeffs audio{};
};

struct H3UniPcSchedule {
    std::vector<double> base_clock_b;
    std::vector<float> sigmas_v;
    std::vector<float> sigmas_a;
    std::vector<H3UniPcStepPlan> steps;
};

bool build_unipc_schedule(
    const H3UniPcScheduleConfig& cfg,
    H3UniPcSchedule& out_sched,
    std::string* err = nullptr);

// True-node reintegration when DC-FBCache skips a step (update_history=false): recomputes exact
// quadrature coefficients from the last actually evaluated true-velocity base-clock nodes.
StepUniPcCoeffs reintegrate_unipc_true_nodes(
    double b_curr,
    double b_next,
    double b_prev_true,
    double b_prev2_true,
    float shift,
    int32_t avail_history,
    bool is_final_step);

void unipc_step_host(
    float* x,
    const float* v_curr,
    float* v_prev1,
    float* v_prev2,
    size_t numel,
    const StepUniPcCoeffs& coeffs,
    const float* mask_t = nullptr,
    bool update_history = true);

// Collect sorted unique timesteps across all steps and build per-step (idx_v, idx_a, idx_vcond, idx_acond).
H3TimestepSchedule collect_unique_timesteps(
    const std::vector<float>& sigmas_v,
    float shift_v = 12.0f,
    float shift_a = 3.0f,
    bool lock_audio = false,
    bool has_visual_cond = true,
    bool has_audio_cond = true);

// Single Dual-Clock Euler update on host F32 buffers ( algebraically identical to ModelSamplingAV carry step ).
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
    bool lock_audio = false);

class H3Sampler {
public:
    // Run full Dual-Clock Euler sampling loop.
    // - If explicit_sigmas_v is non-empty, uses it directly (must have size >= 2); otherwise calls build_simple_sigmas.
    // - video_init may be nullptr when cfg.denoise >= 0.9999f.
    // - audio_init may be nullptr when cfg.denoise >= 0.9999f && !cfg.lock_audio.
    static bool sample(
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
        std::string* err = nullptr,
        bool has_visual_cond = true,
        bool has_audio_cond = true,
        const H3BufferOps& ops = H3BufferOps::host_f32());

    // Convenience overload allocating internal host scratch buffers for v_pred.
    static bool sample_host(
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
        std::string* err = nullptr,
        bool has_visual_cond = true,
        bool has_audio_cond = true);

    // CPU reference Dual-Clock b-Exact ABM32-PEC sampling loop (optional; default sample() remains Euler).
    // - If explicit_abm_sched != nullptr, uses it directly; otherwise builds from abm_cfg.
    // - Optional video_mask_t / audio_mask_t enforce 1st-order Euler on pixels with mask_t[i] > 0.0f.
    static bool sample_abm32_host(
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
        std::string* err = nullptr,
        bool has_visual_cond = true,
        bool has_audio_cond = true,
        const float* video_mask_t = nullptr,
        const float* audio_mask_t = nullptr);
};

} // namespace r9700::models::h3

#include "models/h3/h3_image_pipeline.hpp"

#include "models/h3/h3_full_modes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

std::string strip_key_prefix(std::string_view k) {
    static constexpr std::string_view kPrefixes[] = {
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "model.",
    };
    for (std::string_view p : kPrefixes) {
        if (k.size() > p.size() && k.substr(0, p.size()) == p) {
            return std::string(k.substr(p.size()));
        }
    }
    return std::string(k);
}

bool parse_indexed_prefix(
    std::string_view key,
    std::string_view prefix,
    int32_t& out_index,
    std::string_view* out_rest = nullptr) {
    if (key.size() <= prefix.size() || key.substr(0, prefix.size()) != prefix) {
        return false;
    }
    size_t i = prefix.size();
    if (i >= key.size() || !std::isdigit(static_cast<unsigned char>(key[i]))) {
        return false;
    }
    int64_t val = 0;
    while (i < key.size() && std::isdigit(static_cast<unsigned char>(key[i]))) {
        val = val * 10 + static_cast<int64_t>(key[i] - '0');
        if (val > std::numeric_limits<int32_t>::max()) {
            return false;
        }
        ++i;
    }
    if (i >= key.size() || key[i] != '.') {
        return false;
    }
    out_index = static_cast<int32_t>(val);
    if (out_rest != nullptr) {
        *out_rest = key.substr(i + 1);
    }
    return true;
}

bool extract_json_number_local(const std::string& json, std::string_view key, double& out) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size()) return false;
    char* endp = nullptr;
    const double v = std::strtod(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool extract_json_bool_local(const std::string& json, std::string_view key, bool& out) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (json.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (json.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool extract_json_float_array(const std::string& json, std::string_view key, std::vector<float>& out) {
    out.clear();
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + needle.size());
    if (pos == std::string::npos) return false;
    const size_t end = json.find(']', pos + 1);
    if (end == std::string::npos) return false;

    size_t p = pos + 1;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(json[p])) || json[p] == ',')) {
            ++p;
        }
        if (p >= end) break;
        char* ep = nullptr;
        const double v = std::strtod(json.c_str() + p, &ep);
        if (ep == json.c_str() + p || !std::isfinite(v)) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<float>(v));
        p = static_cast<size_t>(ep - json.c_str());
    }
    return !out.empty();
}

bool validate_sigma_grid(std::span<const float> grid, std::string* err) {
    if (grid.size() < 2) {
        set_err(err, "PDD sigma grid must contain at least 2 entries");
        return false;
    }
    for (size_t i = 0; i < grid.size(); ++i) {
        if (!std::isfinite(grid[i]) || grid[i] < 0.0f || grid[i] > 1.0f + 1e-5f) {
            set_err(err, "PDD sigma grid entry out of [0, 1] or non-finite");
            return false;
        }
        if (i > 0 && grid[i] >= grid[i - 1]) {
            set_err(err, "PDD sigma grid must be strictly decreasing");
            return false;
        }
    }
    if (grid.back() != 0.0f) {
        set_err(err, "PDD sigma grid must end with 0.0f");
        return false;
    }
    return true;
}

int32_t nearest_grid_index(std::span<const float> grid, float sigma) {
    int32_t best = 0;
    double best_diff = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < grid.size(); ++k) {
        const double d = std::fabs(static_cast<double>(grid[k]) - static_cast<double>(sigma));
        if (d < best_diff) {
            best_diff = d;
            best = static_cast<int32_t>(k);
        }
    }
    return best;
}

std::vector<float> resample_pdd_grid(std::span<const float> base_grid, int32_t steps) {
    const int32_t pdd_n = static_cast<int32_t>(base_grid.size()) - 1;
    if (steps == pdd_n) {
        return std::vector<float>(base_grid.begin(), base_grid.end());
    }
    std::vector<float> out(static_cast<size_t>(steps) + 1U, 0.0f);
    for (int32_t s = 0; s < steps; ++s) {
        const double frac = (static_cast<double>(s) / static_cast<double>(steps)) * static_cast<double>(pdd_n);
        const int32_t idx = std::clamp(static_cast<int32_t>(std::floor(frac)), 0, pdd_n - 1);
        const double alpha = std::clamp(frac - static_cast<double>(idx), 0.0, 1.0);
        const double v0 = static_cast<double>(base_grid[static_cast<size_t>(idx)]);
        const double v1 = static_cast<double>(base_grid[static_cast<size_t>(idx + 1)]);
        out[static_cast<size_t>(s)] = static_cast<float>(v0 + (v1 - v0) * alpha);
    }
    out.back() = 0.0f;
    return out;
}

} // namespace

// ============================================================================
// 1. H3-Image Checkpoint Probing
// ============================================================================

bool probe_h3_image_checkpoint_from_mmap(
    const SafetensorsMmap& st,
    std::string_view source_path,
    H3ImageCheckpointInfo& out_info,
    std::string* err) {
    out_info = H3ImageCheckpointInfo{};
    out_info.path = std::string(source_path);

    if (!validate_lossless_quant_safetensors(st, source_path, err)) {
        return false;
    }

    const auto keys = st.keys();
    out_info.num_tensors = static_cast<int32_t>(keys.size());
    if (out_info.num_tensors <= 0) {
        set_err(err, "Empty safetensors checkpoint");
        return false;
    }

    int32_t max_block = -1;
    int32_t max_refiner = -1;
    int32_t attn_inner = 0;

    for (const auto& raw_key : keys) {
        const auto& e = st.at(raw_key);
        if (e.dtype == DType::I8) {
            out_info.is_int8_quantized = true;
        }

        const std::string k = strip_key_prefix(raw_key);
        if (k.find("audio") != std::string::npos) {
            out_info.has_audio_branch = true;
        }

        if (k == "adaln_t_table" && e.shape.size() == 2) {
            out_info.adaln_is_pruned = true;
            out_info.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
        }

        int32_t idx = -1;
        std::string_view rest;
        if (parse_indexed_prefix(k, "blocks.", idx, &rest)) {
            max_block = std::max(max_block, idx);
            if (idx == 0) {
                if (rest == "norm1.weight" && e.shape.size() == 1) {
                    out_info.hidden_size = static_cast<int32_t>(e.shape[0]);
                } else if ((rest == "mlp.fc2.weight" || rest == "ffn.fc2.weight") && e.shape.size() == 2) {
                    if (out_info.hidden_size == 0) out_info.hidden_size = static_cast<int32_t>(e.shape[0]);
                    out_info.ffn_size = static_cast<int32_t>(e.shape[1]);
                } else if (rest == "attn.out_proj.weight" && e.shape.size() == 2) {
                    if (out_info.hidden_size == 0) out_info.hidden_size = static_cast<int32_t>(e.shape[0]);
                    attn_inner = static_cast<int32_t>(e.shape[1]);
                } else if (rest == "attn.qkv_proj.weight" && e.shape.size() == 2) {
                    if (attn_inner == 0) attn_inner = static_cast<int32_t>(e.shape[0] / 3);
                    if (out_info.hidden_size == 0) out_info.hidden_size = static_cast<int32_t>(e.shape[1]);
                } else if ((rest == "attn.q_norm.weight" || rest == "attn.norm_q.weight") && e.shape.size() == 1) {
                    out_info.head_dim = static_cast<int32_t>(e.shape[0]);
                } else if ((rest == "adaln_proj.linear.weight" || rest == "adaln_proj.weight") && e.shape.size() == 2) {
                    out_info.adaln_out_features = static_cast<int32_t>(e.shape[0]);
                    out_info.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
                    if (out_info.adaln_in_dim > 0 && out_info.adaln_in_dim <= 64) {
                        out_info.adaln_is_pruned = true;
                    }
                } else if (rest.find(".comfy_quant") != std::string_view::npos && e.dtype == DType::U8) {
                    const std::string js = st.read_utf8_tensor(raw_key);
                    bool cr = false;
                    if ((extract_json_bool_local(js, "convrot", cr) && cr) ||
                        js.find("convrot") != std::string::npos) {
                        out_info.is_convrot = true;
                    }
                    double gs = 0.0;
                    if (out_info.convrot_groupsize == 0 &&
                        (extract_json_number_local(js, "convrot_groupsize", gs) ||
                         extract_json_number_local(js, "group_size", gs))) {
                        out_info.convrot_groupsize = static_cast<int32_t>(gs);
                    }
                }
            }
        } else if (parse_indexed_prefix(k, "token_refiner.blocks.", idx)) {
            max_refiner = std::max(max_refiner, idx);
        } else if ((k == "condition_proj.weight" || k == "text_proj.weight") && e.shape.size() == 2) {
            out_info.text_dim = static_cast<int32_t>(e.shape[1]);
        } else if ((k == "video_patch_proj.weight" || k == "patch_embed.proj.weight") && e.shape.size() >= 2) {
            if (e.shape.size() == 5) {
                out_info.latent_channels = static_cast<int32_t>(e.shape[1]);
                out_info.patch_h = static_cast<int32_t>(e.shape[3]);
                out_info.patch_w = static_cast<int32_t>(e.shape[4]);
                out_info.video_patch_dim = out_info.latent_channels *
                                           static_cast<int32_t>(e.shape[2]) *
                                           out_info.patch_h * out_info.patch_w;
            } else {
                out_info.video_patch_dim = static_cast<int32_t>(e.shape[1]);
                if (out_info.patch_h > 0 && out_info.patch_w > 0 &&
                    out_info.video_patch_dim % (out_info.patch_h * out_info.patch_w) == 0) {
                    out_info.latent_channels = out_info.video_patch_dim / (out_info.patch_h * out_info.patch_w);
                }
            }
            if (out_info.hidden_size == 0) {
                out_info.hidden_size = static_cast<int32_t>(e.shape[0]);
            }
        } else if (k == "final_layer.video_out.weight" && e.shape.size() == 2) {
            out_info.video_out_rows = static_cast<int32_t>(e.shape[0]);
            if (out_info.hidden_size == 0) {
                out_info.hidden_size = static_cast<int32_t>(e.shape[1]);
            }
        } else if ((k == "final_layer.adaln_proj.linear.weight" || k == "final_layer.adaln_proj.weight") &&
                   e.shape.size() == 2) {
            out_info.final_adaln_out_features = static_cast<int32_t>(e.shape[0]);
        } else if (k == "rope.inv_freq" && !e.shape.empty()) {
            out_info.rot_dim = static_cast<int32_t>(e.shape[0]) * 6;
        }
    }

    out_info.num_layers = (max_block >= 0) ? (max_block + 1) : 0;
    out_info.token_refiner_layers = (max_refiner >= 0) ? (max_refiner + 1) : 0;
    if (out_info.head_dim > 0 && attn_inner > 0 && (attn_inner % out_info.head_dim == 0)) {
        out_info.num_heads = attn_inner / out_info.head_dim;
    }

    if (out_info.num_layers <= 0 || out_info.hidden_size <= 0 || out_info.video_patch_dim <= 0) {
        set_err(err, "Checkpoint is missing mandatory H3-Image DiT tensors (blocks / video_patch_proj)");
        return false;
    }

    if (out_info.video_out_rows > 0) {
        if (out_info.video_out_rows % out_info.video_patch_dim != 0) {
            set_err(err, "final_layer.video_out.weight rows is not divisible by video_patch_dim");
            return false;
        }
        out_info.pdd_head_count = out_info.video_out_rows / out_info.video_patch_dim;
    }

    // Parse __metadata__['config'] for pdd_steps and pdd_sigmas.
    const auto& meta = st.metadata();
    auto it = meta.find("config");
    bool has_meta_pdd_steps = false;
    if (it != meta.end()) {
        double v = 0.0;
        if (extract_json_number_local(it->second, "pdd_steps", v)) {
            const int32_t ps = static_cast<int32_t>(std::llround(v));
            if (ps <= 0) {
                set_err(err, "Invalid metadata pdd_steps <= 0");
                return false;
            }
            out_info.pdd_steps = ps;
            has_meta_pdd_steps = true;
        }
        std::vector<float> sigs;
        if (extract_json_float_array(it->second, "pdd_sigmas", sigs)) {
            if (!validate_sigma_grid(sigs, err)) {
                return false;
            }
            out_info.pdd_sigmas = std::move(sigs);
        }
    }

    if (!has_meta_pdd_steps && out_info.pdd_head_count > 0) {
        out_info.pdd_steps = out_info.pdd_head_count;
    }
    if (out_info.pdd_head_count > 0 && out_info.pdd_steps != out_info.pdd_head_count) {
        set_err(err,
                "Mismatch between metadata pdd_steps (" + std::to_string(out_info.pdd_steps) +
                    ") and final_layer.video_out PDD head count (" + std::to_string(out_info.pdd_head_count) + ")");
        return false;
    }
    if (!out_info.pdd_sigmas.empty() &&
        static_cast<int32_t>(out_info.pdd_sigmas.size()) != out_info.pdd_steps + 1) {
        set_err(err,
                "Metadata pdd_sigmas length (" + std::to_string(out_info.pdd_sigmas.size()) +
                    ") does not match pdd_steps + 1 (" + std::to_string(out_info.pdd_steps + 1) + ")");
        return false;
    }

    return true;
}

bool probe_h3_image_checkpoint(
    const std::string& safetensors_path,
    H3ImageCheckpointInfo& out_info,
    std::string* err) {
    out_info = H3ImageCheckpointInfo{};
    std::string tok;
    if (contains_forbidden_quant_token(safetensors_path, &tok)) {
        set_err(err, "forbidden sub-8bit quant token '" + tok + "' in checkpoint path");
        return false;
    }
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) {
        return false;
    }
    return probe_h3_image_checkpoint_from_mmap(st, safetensors_path, out_info, err);
}

// ============================================================================
// 2. 6-Step PDD Image Schedule
// ============================================================================

float compute_h3_image_dynamic_shift(
    const H3PddScheduleConfig& cfg,
    int32_t target_w,
    int32_t target_h,
    int32_t* out_token_count) {
    const int32_t th = (target_h > 0) ? ((target_h + 31) / 32) : 0;
    const int32_t tw = (target_w > 0) ? ((target_w + 31) / 32) : 0;
    const int32_t n_tok = th * tw;
    if (out_token_count != nullptr) {
        *out_token_count = n_tok;
    }
    const double n0 = static_cast<double>(cfg.ref_tokens_min);
    const double n1 = static_cast<double>(cfg.ref_tokens_max);
    double alpha = 0.0;
    if (n1 > n0) {
        alpha = std::clamp((static_cast<double>(n_tok) - n0) / (n1 - n0), 0.0, 1.0);
    } else {
        alpha = (static_cast<double>(n_tok) >= n1) ? 1.0 : 0.0;
    }
    const double mu = static_cast<double>(cfg.mu_base) +
                      (static_cast<double>(cfg.mu_max) - static_cast<double>(cfg.mu_base)) * alpha;
    return static_cast<float>(mu);
}

bool build_h3_pdd_image_schedule(
    const H3PddScheduleConfig& cfg,
    int32_t target_w,
    int32_t target_h,
    H3PddSchedule& out_sched,
    std::string* err) {
    out_sched = H3PddSchedule{};
    if (target_w <= 0 || target_h <= 0) {
        set_err(err, "target_w and target_h must be > 0");
        return false;
    }
    if (cfg.steps <= 0) {
        set_err(err, "schedule steps must be > 0");
        return false;
    }
    if (!std::isfinite(cfg.denoise) || cfg.denoise <= 0.0f || cfg.denoise > 1.0f) {
        set_err(err, "denoise must be finite and in (0, 1]");
        return false;
    }
    if (!std::isfinite(cfg.mu_base) || !std::isfinite(cfg.mu_max) ||
        cfg.mu_base <= 0.0f || cfg.mu_max <= 0.0f) {
        set_err(err, "mu_base and mu_max must be finite and > 0");
        return false;
    }

    out_sched.mode = cfg.mode;
    out_sched.full_steps = cfg.steps;
    out_sched.denoise = cfg.denoise;
    out_sched.target_w = target_w;
    out_sched.target_h = target_h;

    int32_t n_tok = 0;
    const float mu = compute_h3_image_dynamic_shift(cfg, target_w, target_h, &n_tok);
    out_sched.token_count = n_tok;

    // Select base PDD sigma grid (checkpoint override or canonical 6-step default).
    if (!cfg.checkpoint_pdd_sigmas.empty()) {
        if (!validate_sigma_grid(cfg.checkpoint_pdd_sigmas, err)) {
            return false;
        }
        out_sched.base_pdd_grid = cfg.checkpoint_pdd_sigmas;
    } else {
        out_sched.base_pdd_grid.assign(kH3ImageDefaultPddSigmas.begin(), kH3ImageDefaultPddSigmas.end());
    }
    const int32_t pdd_n = static_cast<int32_t>(out_sched.base_pdd_grid.size()) - 1;

    // Reference grid used to map executed (sigma, sigma_next) to PDD head bank intervals.
    std::vector<float> head_ref_grid = out_sched.base_pdd_grid;

    if (cfg.mode == H3ScheduleMode::PDD_IMAGE_6STEP) {
        out_sched.full_sigmas = resample_pdd_grid(out_sched.base_pdd_grid, cfg.steps);
        if (cfg.enable_dynamic_shift) {
            out_sched.dynamic_shift_applied = true;
            out_sched.applied_shift = mu;
            for (float& s : out_sched.full_sigmas) {
                if (s > 0.0f && s < 1.0f) {
                    s = time_snr_shift_f32(mu, s);
                }
            }
            for (float& s : head_ref_grid) {
                if (s > 0.0f && s < 1.0f) {
                    s = time_snr_shift_f32(mu, s);
                }
            }
        } else {
            out_sched.dynamic_shift_applied = false;
            out_sched.applied_shift = 1.0f;
        }
    } else {
        // DiscreteFlow mode: reuse build_simple_sigmas with dynamic or base shift.
        const float flow_shift = cfg.enable_dynamic_shift ? mu : cfg.mu_base;
        out_sched.dynamic_shift_applied = cfg.enable_dynamic_shift;
        out_sched.applied_shift = flow_shift;
        out_sched.full_sigmas = build_simple_sigmas(cfg.steps, 1.0f, flow_shift, 1.0f);
    }

    if (!validate_sigma_grid(out_sched.full_sigmas, err)) {
        return false;
    }

    // Apply partial denoise truncation: keep the tail [start_step_index .. full_steps].
    int32_t start_idx = 0;
    if (cfg.denoise < 1.0f - 1e-6f) {
        const int32_t active = std::clamp(
            static_cast<int32_t>(std::llround(static_cast<double>(cfg.steps) * static_cast<double>(cfg.denoise))),
            1,
            cfg.steps);
        start_idx = cfg.steps - active;
    }
    out_sched.start_step_index = start_idx;
    out_sched.active_steps = cfg.steps - start_idx;
    out_sched.sigmas.assign(
        out_sched.full_sigmas.begin() + static_cast<ptrdiff_t>(start_idx),
        out_sched.full_sigmas.end());
    out_sched.t_start = out_sched.sigmas.front();

    out_sched.steps.clear();
    out_sched.steps.reserve(static_cast<size_t>(out_sched.active_steps));
    for (int32_t i = 0; i < out_sched.active_steps; ++i) {
        const float s0 = out_sched.sigmas[static_cast<size_t>(i)];
        const float s1 = out_sched.sigmas[static_cast<size_t>(i + 1)];

        int32_t h_start = 0;
        int32_t h_stop = 1;
        if (pdd_n > 1) {
            h_start = nearest_grid_index(head_ref_grid, s0);
            h_stop = nearest_grid_index(head_ref_grid, s1);
            h_start = std::clamp(h_start, 0, pdd_n - 1);
            h_stop = std::clamp(std::max(h_stop, h_start + 1), h_start + 1, pdd_n);
        }

        H3PddStepEntry entry{};
        entry.step = i;
        entry.full_step_index = start_idx + i;
        entry.sigma = s0;
        entry.sigma_next = s1;
        entry.dt = s0 - s1;
        entry.t_model = 1.0f - std::max(s0, MIN_SIGMA_CLAMP);
        entry.pdd_head_start = h_start;
        entry.pdd_head_stop = h_stop;
        out_sched.steps.push_back(entry);
    }

    // Generate H3TimestepSchedule directly reusable by H3Model / H3AdalnPrecomputer (audio disabled).
    out_sched.timestep_schedule = collect_unique_timesteps(
        out_sched.sigmas,
        /*shift_v=*/1.0f,
        /*shift_a=*/1.0f,
        /*lock_audio=*/true,
        /*has_visual_cond=*/true,
        /*has_audio_cond=*/false);

    return true;
}

// ============================================================================
// 3. PDD Head Bank Effective Weight & Bias Composition
// ============================================================================

bool compute_pdd_step_head_weights_f32(
    const float* full_weight,
    const float* full_bias,
    int32_t pdd_steps,
    int32_t video_patch_dim,
    int32_t hidden_size,
    std::span<const float> grid,
    int32_t start_idx,
    int32_t stop_idx,
    float* out_w,
    float* out_b,
    std::string* err) {
    if (full_weight == nullptr || out_w == nullptr) {
        set_err(err, "full_weight and out_w must be non-null");
        return false;
    }
    if (out_b != nullptr && full_bias == nullptr) {
        set_err(err, "full_bias must be non-null when out_b is requested");
        return false;
    }
    if (pdd_steps <= 0 || video_patch_dim <= 0 || hidden_size <= 0) {
        set_err(err, "pdd_steps, video_patch_dim, and hidden_size must be > 0");
        return false;
    }
    if (static_cast<int32_t>(grid.size()) != pdd_steps + 1) {
        set_err(err, "grid size must equal pdd_steps + 1");
        return false;
    }
    if (start_idx < 0 || stop_idx <= start_idx || stop_idx > pdd_steps) {
        set_err(err, "Invalid PDD head interval [start_idx, stop_idx)");
        return false;
    }

    const int32_t span = stop_idx - start_idx;
    std::vector<float> weights(static_cast<size_t>(span), 0.0f);
    double dt_sum = 0.0;
    for (int32_t j = 0; j < span; ++j) {
        const double dt = static_cast<double>(grid[static_cast<size_t>(start_idx + j)]) -
                          static_cast<double>(grid[static_cast<size_t>(start_idx + j + 1)]);
        if (!std::isfinite(dt) || dt <= 0.0) {
            set_err(err, "PDD grid interval dt must be finite and strictly positive");
            return false;
        }
        weights[static_cast<size_t>(j)] = static_cast<float>(dt);
        dt_sum += dt;
    }
    if (!std::isfinite(dt_sum) || dt_sum <= 0.0) {
        set_err(err, "Sum of PDD interval dt must be > 0");
        return false;
    }
    if (span == 1) {
        weights[0] = 1.0f;
    } else {
        for (int32_t j = 0; j < span; ++j) {
            weights[static_cast<size_t>(j)] = static_cast<float>(
                static_cast<double>(weights[static_cast<size_t>(j)]) / dt_sum);
        }
    }

    const size_t head_w_elems = static_cast<size_t>(video_patch_dim) * static_cast<size_t>(hidden_size);
    const size_t head_b_elems = static_cast<size_t>(video_patch_dim);
    const int32_t first = std::max(start_idx, 1);

    const float* base_w = full_weight;
    if (first >= stop_idx) {
        // Step 0 only (start_idx == 0, stop_idx == 1): exact base head rows[0].
        std::memcpy(out_w, base_w, head_w_elems * sizeof(float));
        if (out_b != nullptr) {
            std::memcpy(out_b, full_bias, head_b_elems * sizeof(float));
        }
        return true;
    }

    if (span == 1) {
        // Single-step s >= 1: exact rows[0] + rows[s] (0-ULP vs reference).
        const float* off_w = full_weight + static_cast<size_t>(start_idx) * head_w_elems;
        for (size_t e = 0; e < head_w_elems; ++e) {
            out_w[e] = base_w[e] + off_w[e];
        }
        if (out_b != nullptr) {
            const float* off_b = full_bias + static_cast<size_t>(start_idx) * head_b_elems;
            for (size_t e = 0; e < head_b_elems; ++e) {
                out_b[e] = full_bias[e] + off_b[e];
            }
        }
        return true;
    }

    // Multi-step merged head: W_eff = rows[0] + sum_{k=first}^{stop-1} w[k - start] * rows[k].
    for (size_t e = 0; e < head_w_elems; ++e) {
        float delta = 0.0f;
        for (int32_t k = first; k < stop_idx; ++k) {
            const float wk = weights[static_cast<size_t>(k - start_idx)];
            delta += wk * full_weight[static_cast<size_t>(k) * head_w_elems + e];
        }
        out_w[e] = base_w[e] + delta;
    }
    if (out_b != nullptr) {
        for (size_t e = 0; e < head_b_elems; ++e) {
            float delta = 0.0f;
            for (int32_t k = first; k < stop_idx; ++k) {
                const float wk = weights[static_cast<size_t>(k - start_idx)];
                delta += wk * full_bias[static_cast<size_t>(k) * head_b_elems + e];
            }
            out_b[e] = full_bias[e] + delta;
        }
    }
    return true;
}

bool compute_pdd_step_head_weights_f32(
    const float* full_weight,
    const float* full_bias,
    int32_t pdd_steps,
    int32_t video_patch_dim,
    int32_t hidden_size,
    std::span<const float> grid,
    int32_t start_idx,
    int32_t stop_idx,
    std::vector<float>& out_w,
    std::vector<float>& out_b,
    std::string* err) {
    if (video_patch_dim <= 0 || hidden_size <= 0) {
        set_err(err, "video_patch_dim and hidden_size must be > 0");
        return false;
    }
    out_w.resize(static_cast<size_t>(video_patch_dim) * static_cast<size_t>(hidden_size));
    if (full_bias != nullptr) {
        out_b.resize(static_cast<size_t>(video_patch_dim));
    } else {
        out_b.clear();
    }
    return compute_pdd_step_head_weights_f32(
        full_weight,
        full_bias,
        pdd_steps,
        video_patch_dim,
        hidden_size,
        grid,
        start_idx,
        stop_idx,
        out_w.data(),
        full_bias != nullptr ? out_b.data() : nullptr,
        err);
}

// ============================================================================
// 4. H3-Image Packed Sequence Layout (0..3 --ref Images, T=1 Target, No Audio)
// ============================================================================

bool build_h3_image_ref_packed_layout(
    int32_t text_len,
    std::span<const std::pair<int32_t, int32_t>> ref_latent_hw_list,
    int32_t target_lat_h,
    int32_t target_lat_w,
    H3PackedLayout& out_layout,
    const H3LayoutConfig& cfg,
    std::string* err) {
    out_layout = H3PackedLayout{};
    if (text_len <= 0) {
        set_err(err, "text_len must be > 0");
        return false;
    }
    if (static_cast<int32_t>(ref_latent_hw_list.size()) > H3ImageRequest::kMaxRefImages) {
        set_err(err,
                "Too many reference images: " + std::to_string(ref_latent_hw_list.size()) +
                    " (max " + std::to_string(H3ImageRequest::kMaxRefImages) + ")");
        return false;
    }
    if (target_lat_h <= 0 || target_lat_w <= 0) {
        set_err(err, "target_lat_h and target_lat_w must be > 0");
        return false;
    }

    std::vector<std::array<int32_t, 3>> cond_video_shapes;
    cond_video_shapes.reserve(ref_latent_hw_list.size());
    for (size_t i = 0; i < ref_latent_hw_list.size(); ++i) {
        const int32_t rh = ref_latent_hw_list[i].first;
        const int32_t rw = ref_latent_hw_list[i].second;
        if (rh <= 0 || rw <= 0) {
            set_err(err, "Reference latent dimensions must be > 0 at index " + std::to_string(i));
            return false;
        }
        cond_video_shapes.push_back({1, rh, rw});
    }

    // Matches ComfyUI MiniMaxH3ImageModel PackedLayout(text_len, latent_t=1, lat_h, lat_w, audio_t=0, refs=...):
    // Text occupies t in [0, text_len), each ref image occupies a distinct preceding frame coordinate
    // t = text_len + idx (stride 1.0), audio is disabled (audio_t = 0), and target occupies t = text_len + R.
    const std::array<int32_t, 3> target_video_shape{1, target_lat_h, target_lat_w};
    return build_h3_packed_layout(
        text_len,
        cond_video_shapes,
        /*audio_t=*/0,
        target_video_shape,
        out_layout,
        cfg,
        err);
}

// ============================================================================
// 5. Latent-Space Mask Downsampling, Soft Dilation & Synchronized Blend
// ============================================================================

bool downsample_and_dilate_mask_to_latent(
    const float* mask_px_hw,
    int32_t img_h,
    int32_t img_w,
    int32_t lat_h,
    int32_t lat_w,
    int32_t soft_dilate_cells,
    std::vector<float>& out_mask_lat_hw,
    std::string* err) {
    out_mask_lat_hw.clear();
    if (mask_px_hw == nullptr) {
        set_err(err, "mask_px_hw must be non-null");
        return false;
    }
    if (img_h <= 0 || img_w <= 0 || lat_h <= 0 || lat_w <= 0) {
        set_err(err, "img_h, img_w, lat_h, and lat_w must be > 0");
        return false;
    }
    if (soft_dilate_cells < 0) {
        set_err(err, "soft_dilate_cells must be >= 0");
        return false;
    }

    const size_t lat_numel = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    std::vector<float> area_mask(lat_numel, 0.0f);

    const double scale_y = static_cast<double>(img_h) / static_cast<double>(lat_h);
    const double scale_x = static_cast<double>(img_w) / static_cast<double>(lat_w);

    for (int32_t ly = 0; ly < lat_h; ++ly) {
        const double y0 = static_cast<double>(ly) * scale_y;
        const double y1 = static_cast<double>(ly + 1) * scale_y;
        const int32_t py_begin = std::max(0, static_cast<int32_t>(std::floor(y0)));
        const int32_t py_end = std::min(img_h, static_cast<int32_t>(std::ceil(y1)));

        for (int32_t lx = 0; lx < lat_w; ++lx) {
            const double x0 = static_cast<double>(lx) * scale_x;
            const double x1 = static_cast<double>(lx + 1) * scale_x;
            const int32_t px_begin = std::max(0, static_cast<int32_t>(std::floor(x0)));
            const int32_t px_end = std::min(img_w, static_cast<int32_t>(std::ceil(x1)));

            double val_sum = 0.0;
            double w_sum = 0.0;
            for (int32_t py = py_begin; py < py_end; ++py) {
                const double wy = std::min(static_cast<double>(py + 1), y1) -
                                  std::max(static_cast<double>(py), y0);
                if (wy <= 0.0) continue;
                const float* row = mask_px_hw + static_cast<size_t>(py) * static_cast<size_t>(img_w);
                for (int32_t px = px_begin; px < px_end; ++px) {
                    const double wx = std::min(static_cast<double>(px + 1), x1) -
                                      std::max(static_cast<double>(px), x0);
                    if (wx <= 0.0) continue;
                    const float raw = row[static_cast<size_t>(px)];
                    const double mv = std::isfinite(raw) ? std::clamp(static_cast<double>(raw), 0.0, 1.0) : 0.0;
                    const double w = wy * wx;
                    val_sum += w * mv;
                    w_sum += w;
                }
            }
            const double avg = (w_sum > 0.0) ? (val_sum / w_sum) : 0.0;
            area_mask[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)] =
                static_cast<float>(std::clamp(avg, 0.0, 1.0));
        }
    }

    if (soft_dilate_cells == 0) {
        out_mask_lat_hw = std::move(area_mask);
        return true;
    }

    out_mask_lat_hw.assign(lat_numel, 0.0f);
    const int32_t r = soft_dilate_cells;
    const double denom = static_cast<double>(r + 1);

    for (int32_t ly = 0; ly < lat_h; ++ly) {
        const int32_t ny_begin = std::max(0, ly - r);
        const int32_t ny_end = std::min(lat_h - 1, ly + r);
        for (int32_t lx = 0; lx < lat_w; ++lx) {
            const int32_t nx_begin = std::max(0, lx - r);
            const int32_t nx_end = std::min(lat_w - 1, lx + r);

            float best = area_mask[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)];
            for (int32_t ny = ny_begin; ny <= ny_end; ++ny) {
                const double dy = static_cast<double>(ny - ly);
                const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(lat_w);
                for (int32_t nx = nx_begin; nx <= nx_end; ++nx) {
                    const float nv = area_mask[nrow + static_cast<size_t>(nx)];
                    if (nv <= 0.0f) continue;
                    const double dx = static_cast<double>(nx - lx);
                    const double dist = std::hypot(dy, dx);
                    const double falloff = 1.0 - dist / denom;
                    if (falloff <= 0.0) continue;
                    const float cand = static_cast<float>(static_cast<double>(nv) * falloff);
                    if (cand > best) {
                        best = cand;
                    }
                }
            }
            out_mask_lat_hw[static_cast<size_t>(ly) * static_cast<size_t>(lat_w) + static_cast<size_t>(lx)] =
                std::clamp(best, 0.0f, 1.0f);
        }
    }
    return true;
}

bool blend_inpaint_latent_step_cpu(
    const float* z_pred,
    const float* z0_canvas,
    const float* eps0_noise,
    const float* mask_lat_hw,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    float sigma_next,
    float* z_out,
    std::string* err) {
    if (z_pred == nullptr || z0_canvas == nullptr || eps0_noise == nullptr ||
        mask_lat_hw == nullptr || z_out == nullptr) {
        set_err(err, "All latent and mask pointers must be non-null");
        return false;
    }
    if (channels <= 0 || lat_h <= 0 || lat_w <= 0) {
        set_err(err, "channels, lat_h, and lat_w must be > 0");
        return false;
    }
    if (!std::isfinite(sigma_next) || sigma_next < 0.0f || sigma_next > 1.0f) {
        set_err(err, "sigma_next must be finite and in [0, 1]");
        return false;
    }

    const size_t hw = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    const float one_minus_sigma = 1.0f - sigma_next;

    for (int32_t c = 0; c < channels; ++c) {
        const size_t base = static_cast<size_t>(c) * hw;
        for (size_t s = 0; s < hw; ++s) {
            const size_t idx = base + s;
            const float m_raw = mask_lat_hw[s];
            const float m = std::isfinite(m_raw) ? std::clamp(m_raw, 0.0f, 1.0f) : 0.0f;

            float z_orig = 0.0f;
            if (sigma_next == 0.0f) {
                z_orig = z0_canvas[idx];
            } else if (sigma_next == 1.0f) {
                z_orig = eps0_noise[idx];
            } else {
                z_orig = one_minus_sigma * z0_canvas[idx] + sigma_next * eps0_noise[idx];
            }

            if (m <= 0.0f) {
                z_out[idx] = z_orig;
            } else if (m >= 1.0f) {
                z_out[idx] = z_pred[idx];
            } else {
                z_out[idx] = m * z_pred[idx] + (1.0f - m) * z_orig;
            }
        }
    }
    return true;
}

} // namespace r9700::models::h3

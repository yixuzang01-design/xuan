#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_block.hpp"
#include "r9700/pinned_copy.hpp"
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <unordered_set>

namespace r9700::models::h3 {

namespace {

uint16_t f32_to_bf16_u16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

float bf16_u16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

float f16_u16_to_f32(uint16_t h) {
    __half hh{};
    std::memcpy(&hh, &h, sizeof(__half));
    return __half2float(hh);
}

bool is_supported_lora_weight_dtype(DType dt) {
    return dt == DType::BF16 || dt == DType::F16;
}

void copy_lora_tensor_to_bf16(
    const void* src,
    DType src_dtype,
    uint16_t* dst_bf16,
    size_t count)
{
    if (src_dtype == DType::BF16) {
        std::memcpy(dst_bf16, src, count * sizeof(uint16_t));
        return;
    }
    const auto* src_u16 = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < count; ++i) {
        dst_bf16[i] = f32_to_bf16_u16_rne(f16_u16_to_f32(src_u16[i]));
    }
}

void lora_row_to_f32(
    const void* src,
    DType src_dtype,
    float* dst_f32,
    size_t count)
{
    const auto* src_u16 = static_cast<const uint16_t*>(src);
    if (src_dtype == DType::BF16) {
        for (size_t i = 0; i < count; ++i) {
            dst_f32[i] = bf16_u16_to_f32(src_u16[i]);
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            dst_f32[i] = f16_u16_to_f32(src_u16[i]);
        }
    }
}

// In-place Regular Hadamard transform matching wave32_convrot_256 (H^T = H, H^T H = I_K).
void apply_regular_hadamard_row_f32(float* row, int32_t K, int32_t group_size) {
    if ((group_size != 64 && group_size != 256) || K <= 0 || (K % group_size) != 0) {
        return;
    }
    const float norm = (group_size == 256) ? 0.0625f : 0.125f;
    for (int32_t g0 = 0; g0 < K; g0 += group_size) {
        float* blk = row + g0;
        for (int32_t stride = 1; stride < group_size; stride <<= 2) {
            const int32_t step = stride << 2;
            for (int32_t base = 0; base < group_size; base += step) {
                for (int32_t j = 0; j < stride; ++j) {
                    float* p0 = blk + base + j;
                    float* p1 = p0 + stride;
                    float* p2 = p1 + stride;
                    float* p3 = p2 + stride;
                    const float a0 = *p0, a1 = *p1, a2 = *p2, a3 = *p3;
                    const float s = a0 + a1 + a2 + a3;
                    *p0 = s - 2.0f * a3;
                    *p1 = s - 2.0f * a2;
                    *p2 = s - 2.0f * a1;
                    *p3 = s - 2.0f * a0;
                }
            }
        }
        for (int32_t i = 0; i < group_size; ++i) {
            blk[i] *= norm;
        }
    }
}

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

uint32_t crc32_ieee(std::string_view s) {
    uint32_t crc = 0xffffffffu;
    for (unsigned char ch : s) {
        crc ^= static_cast<uint32_t>(ch);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

bool check_lora_lossless_quant_policy(const SafetensorsMmap& st, std::string* err) {
    auto to_lower = [](std::string_view sv) {
        std::string out(sv.size(), '\0');
        for (size_t i = 0; i < sv.size(); ++i) {
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
        }
        return out;
    };
    auto has_forbidden = [&](std::string_view raw, std::string* matched) -> bool {
        const std::string lower = to_lower(raw);
        static constexpr std::array<std::string_view, 14> kForbidden = {
            "int4", "uint4", "nf4", "fp4", "nvfp4", "mxfp4",
            "w4a8", "w4a4", "w4a16", "4bit", "4-bit", "awq", "gptq", "qweight"
        };
        for (std::string_view tok : kForbidden) {
            if (lower.find(tok) != std::string::npos) {
                if (matched) *matched = std::string(tok);
                return true;
            }
        }
        return false;
    };
    std::string matched;
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden(mk, &matched) || has_forbidden(mv, &matched)) {
            if (err) *err = "lossless policy violation in LoRA metadata: forbidden '" + matched + "'";
            return false;
        }
    }
    for (const std::string& k : st.keys()) {
        if (has_forbidden(k, &matched)) {
            if (err) *err = "lossless policy violation in LoRA key '" + k + "': forbidden '" + matched + "'";
            return false;
        }
        const std::string lk = to_lower(k);
        if ((lk.size() >= 6 && lk.substr(lk.size() - 6) == "qzeros") ||
            (lk.size() >= 6 && lk.substr(lk.size() - 6) == ".g_idx")) {
            if (err) *err = "lossless policy violation in LoRA key: " + k;
            return false;
        }
        const SafetensorEntry& e = st.at(k);
        if (lk.find("comfy_quant") != std::string::npos && e.dtype == DType::U8) {
            const std::string qjson = st.read_utf8_tensor(k);
            if (has_forbidden(qjson, &matched)) {
                if (err) *err = "lossless policy violation in LoRA comfy_quant: " + k;
                return false;
            }
        }
        if (e.dtype == DType::I32 && e.shape.size() == 2 &&
            (lk.find("weight") != std::string::npos || lk.find("qdata") != std::string::npos)) {
            if (err) *err = "lossless policy violation: packed I32 2D weight rejected in LoRA: " + k;
            return false;
        }
    }
    return true;
}

int32_t detect_convrot_group(const SafetensorsMmap& st, const std::string& quant_key, int32_t fallback) {
    if (!quant_key.empty() && st.has(quant_key)) {
        ComfyQuantInfo qi{};
        if (parse_comfy_quant(st.read_utf8_tensor(quant_key), qi)) {
            if (qi.convrot && qi.convrot_groupsize > 0) {
                return qi.convrot_groupsize;
            }
            if (!qi.convrot) {
                return 0;
            }
        }
    }
    return fallback;
}

struct LoRAKeyMatch {
    const SafetensorEntry* lora_a = nullptr;
    const SafetensorEntry* lora_b = nullptr;
    float alpha = 0.0f;
    int32_t rank = 0;
};

// Resolves either "diffusion_model.<prefix>", "model.diffusion_model.<prefix>", "transformer.<prefix>", or "<prefix>" in lora_st.
// Gracefully returns false if this linear has no LoRA entry (skips non-LoRA keys).
bool find_lora_pair(
    const SafetensorsMmap& lora_st,
    const std::string& model_prefix,
    int32_t expected_n,
    int32_t expected_k,
    LoRAKeyMatch& out,
    std::string* err)
{
    const std::string prefixes[4] = {
        "diffusion_model." + model_prefix,
        "model.diffusion_model." + model_prefix,
        "transformer." + model_prefix,
        model_prefix
    };
    for (const auto& p : prefixes) {
        const std::string ka = p + ".lora_A.weight";
        const std::string kb = p + ".lora_B.weight";
        const std::string k_down = p + ".lora_down.weight";
        const std::string k_up   = p + ".lora_up.weight";

        std::string found_a, found_b;
        if (lora_st.has(ka) && lora_st.has(kb)) {
            found_a = ka;
            found_b = kb;
        } else if (lora_st.has(k_down) && lora_st.has(k_up)) {
            found_a = k_down;
            found_b = k_up;
        } else {
            continue;
        }

        const std::string kdora = p + ".dora_scale";
        if (lora_st.has(kdora)) {
            if (err) *err = "Unsupported DoRA tensor (.dora_scale) detected for " + p;
            return false;
        }
        const auto& ea = lora_st.at(found_a);
        const auto& eb = lora_st.at(found_b);
        if (!is_supported_lora_weight_dtype(ea.dtype) || !is_supported_lora_weight_dtype(eb.dtype)) {
            if (err) {
                *err = "LoRA A/B weights must be BF16 or F16 for " + p +
                       " (got a_dtype=" + std::to_string(static_cast<int>(ea.dtype)) +
                       ", b_dtype=" + std::to_string(static_cast<int>(eb.dtype)) + ")";
            }
            return false;
        }
        if (ea.shape.size() != 2 || eb.shape.size() != 2) {
            if (err) *err = "LoRA A/B weights must be 2D for " + p;
            return false;
        }
        const int32_t rank = static_cast<int32_t>(ea.shape[0]);
        const int32_t k_dim = static_cast<int32_t>(ea.shape[1]);
        const int32_t n_dim = static_cast<int32_t>(eb.shape[0]);
        const int32_t rank_b = static_cast<int32_t>(eb.shape[1]);
        if (rank <= 0 || rank != rank_b || n_dim != expected_n || k_dim != expected_k) {
            if (err) *err = "LoRA shape mismatch for " + p;
            return false;
        }

        float alpha_val = static_cast<float>(rank);
        const std::string kalpha = p + ".alpha";
        if (lora_st.has(kalpha)) {
            const auto& eal = lora_st.at(kalpha);
            if (eal.dtype == DType::F32 && eal.nbytes() >= sizeof(float)) {
                std::memcpy(&alpha_val, eal.host_ptr, sizeof(float));
            } else if (eal.dtype == DType::BF16 && eal.nbytes() >= sizeof(__hip_bfloat16)) {
                __hip_bfloat16 bf{};
                std::memcpy(&bf, eal.host_ptr, sizeof(__hip_bfloat16));
                alpha_val = __bfloat162float(bf);
            } else if (eal.dtype == DType::F16 && eal.nbytes() >= sizeof(__half)) {
                __half h{};
                std::memcpy(&h, eal.host_ptr, sizeof(__half));
                alpha_val = __half2float(h);
            } else if (eal.dtype == DType::I32 && eal.nbytes() >= sizeof(int32_t)) {
                int32_t iv = 0;
                std::memcpy(&iv, eal.host_ptr, sizeof(int32_t));
                alpha_val = static_cast<float>(iv);
            } else if (eal.dtype == DType::I64 && eal.nbytes() >= sizeof(int64_t)) {
                int64_t iv64 = 0;
                std::memcpy(&iv64, eal.host_ptr, sizeof(int64_t));
                alpha_val = static_cast<float>(iv64);
            } else if (eal.dtype == DType::F64 && eal.nbytes() >= sizeof(double)) {
                double dv = 0.0;
                std::memcpy(&dv, eal.host_ptr, sizeof(double));
                alpha_val = static_cast<float>(dv);
            } else {
                if (err) {
                    *err = "Unsupported LoRA .alpha dtype (" +
                           std::to_string(static_cast<int>(eal.dtype)) +
                           ", nbytes=" + std::to_string(eal.nbytes()) + ") for " + kalpha;
                }
                return false;
            }
        }

        out.lora_a = &ea;
        out.lora_b = &eb;
        out.alpha = alpha_val;
        out.rank = rank;
        return true;
    }
    return false;
}

std::string strip_lora_key_to_module_prefix(std::string_view key) {
    constexpr std::string_view kSuffixes[] = {
        ".lora_A.weight",
        ".lora_B.weight",
        ".lora_down.weight",
        ".lora_up.weight",
        ".alpha",
        ".dora_scale",
        ".diff_b"
    };
    bool matched_suffix = false;
    for (std::string_view suf : kSuffixes) {
        if (key.size() > suf.size() && key.substr(key.size() - suf.size()) == suf) {
            key.remove_suffix(suf.size());
            matched_suffix = true;
            break;
        }
    }
    if (!matched_suffix) {
        return {};
    }
    constexpr std::string_view kPrefixes[] = {
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer."
    };
    for (std::string_view pre : kPrefixes) {
        if (key.size() > pre.size() && key.substr(0, pre.size()) == pre) {
            key.remove_prefix(pre.size());
            break;
        }
    }
    return std::string(key);
}

void warn_unmatched_lora_modules(
    const SafetensorsMmap& lora_st,
    const std::string& label,
    const std::unordered_set<std::string>& known_prefixes)
{
    size_t unmatched_count = 0;
    std::string first_unmatched;
    std::unordered_set<std::string> seen_unmatched;
    for (const auto& k : lora_st.keys()) {
        const std::string mod = strip_lora_key_to_module_prefix(k);
        if (mod.empty() || known_prefixes.find(mod) != known_prefixes.end()) {
            continue;
        }
        if (seen_unmatched.insert(mod).second) {
            if (unmatched_count == 0) {
                first_unmatched = mod;
            }
            ++unmatched_count;
        }
    }
    if (unmatched_count > 0) {
        std::fprintf(
            stderr,
            "[WARN] H3LoRAFolder: skipped %zu unmatched LoRA module(s) in '%s' (first: %s)\n",
            unmatched_count,
            label.empty() ? "<in-memory-lora>" : label.c_str(),
            first_unmatched.c_str());
    }
}

struct OpenedLoRAView {
    const SafetensorsMmap* st = nullptr;
    float strength = 1.0f;
    std::string label;
};

bool fold_opened_loras_targets_inplace(
    std::span<const OpenedLoRAView> loras,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    hipStream_t compute_stream,
    std::span<const std::string> extra_known_prefixes,
    H3LoRAFoldStats& stats,
    std::string* err,
    StaticArena* scratch_arena = nullptr)
{
    stats = H3LoRAFoldStats{};
    if (targets.empty() || loras.empty()) {
        stats.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    bool any_nonzero = false;
    for (const auto& lv : loras) {
        if (lv.st != nullptr && lv.strength != 0.0f) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) {
        stats.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    if (!blas.valid()) {
        if (err) *err = "BlasLtContext is not initialized in H3LoRAFolder::fold_targets_inplace";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::unordered_set<std::string> known_prefixes;
    known_prefixes.reserve(targets.size() + extra_known_prefixes.size());
    for (const auto& t : targets) {
        known_prefixes.insert(t.model_prefix);
    }
    for (const auto& ep : extra_known_prefixes) {
        known_prefixes.insert(ep);
    }
    for (const auto& lv : loras) {
        if (lv.st != nullptr && lv.strength != 0.0f) {
            warn_unmatched_lora_modules(*lv.st, lv.label, known_prefixes);
        }
    }

    struct RawStep {
        LoRAKeyMatch match{};
        float strength = 0.0f;
    };
    struct RawTargetGroup {
        const H3QuantLinearFoldTarget* target = nullptr;
        size_t first_raw = 0;
        size_t raw_count = 0;
        int32_t total_rank = 0;
    };
    struct PacketStep {
        size_t first_raw = 0;
        size_t raw_count = 0;
        int32_t N = 0;
        int32_t K = 0;
        int32_t total_rank = 0;
        size_t a_bytes = 0;
        size_t b_bytes = 0;
        size_t b_off = 0;
        size_t packet_bytes = 0;
        bool merged = false;
    };
    struct TargetFoldPlan {
        const H3QuantLinearFoldTarget* target = nullptr;
        size_t first_step = 0;
        size_t step_count = 0;
    };

    std::vector<RawStep> raw_steps;
    std::vector<RawTargetGroup> groups;
    groups.reserve(targets.size());
    size_t max_w_f32_bytes = 0;
    size_t max_single_packet_bytes = 0;

    for (const auto& t : targets) {
        const size_t raw0 = raw_steps.size();
        int32_t r_sum = 0;
        for (const auto& lv : loras) {
            if (lv.st == nullptr || lv.strength == 0.0f) continue;
            std::string match_err;
            LoRAKeyMatch m{};
            if (!find_lora_pair(*lv.st, t.model_prefix, t.N, t.K, m, &match_err)) {
                if (!match_err.empty()) {
                    if (err) *err = match_err;
                    return false;
                }
                continue;
            }
            const size_t a_b = m.lora_a->nbytes();
            const size_t b_b = m.lora_b->nbytes();
            const size_t pkt_b = align256(a_b) + align256(b_b);
            max_single_packet_bytes = std::max(max_single_packet_bytes, pkt_b);
            r_sum += m.rank;
            raw_steps.push_back(RawStep{m, lv.strength});
        }
        const size_t n_raw = raw_steps.size() - raw0;
        if (n_raw == 0) {
            ++stats.skipped_matrices;
            continue;
        }
        groups.push_back(RawTargetGroup{&t, raw0, n_raw, r_sum});
        max_w_f32_bytes = std::max(max_w_f32_bytes, static_cast<size_t>(t.N) * t.K * sizeof(float));
    }

    if (groups.empty()) {
        return true;
    }

    // Cap merged multi-LoRA packet per slot so we stay within pinned/device staging budget
    // (and never force a fallback out of scratch_arena when single-step packets fit).
    constexpr size_t kMaxMergedPacketBytes = 64ull << 20;
    size_t merged_packet_budget = std::max(kMaxMergedPacketBytes, max_single_packet_bytes);
    if (scratch_arena != nullptr) {
        const size_t aligned_used = align256(scratch_arena->used());
        const size_t w_need = align256(max_w_f32_bytes);
        if (scratch_arena->capacity() > aligned_used + w_need) {
            const size_t rem = scratch_arena->capacity() - aligned_used - w_need;
            const size_t per_slot = (rem / 2ull) & ~255ull;
            if (per_slot >= align256(max_single_packet_bytes)) {
                merged_packet_budget = std::min(merged_packet_budget, per_slot);
            }
        }
    }

    std::vector<PacketStep> steps;
    std::vector<TargetFoldPlan> plans;
    plans.reserve(groups.size());
    size_t max_lora_packet_bytes = 0;

    for (const auto& g : groups) {
        const auto& t = *g.target;
        const size_t step0 = steps.size();
        bool use_merged = false;
        if (g.raw_count > 1 && g.total_rank > 0) {
            const size_t m_a = static_cast<size_t>(g.total_rank) * static_cast<size_t>(t.K) * sizeof(uint16_t);
            const size_t m_b = static_cast<size_t>(t.N) * static_cast<size_t>(g.total_rank) * sizeof(uint16_t);
            const size_t m_boff = align256(m_a);
            const size_t m_pkt = m_boff + align256(m_b);
            if (m_pkt <= merged_packet_budget) {
                PacketStep ps{};
                ps.first_raw = g.first_raw;
                ps.raw_count = g.raw_count;
                ps.N = t.N;
                ps.K = t.K;
                ps.total_rank = g.total_rank;
                ps.a_bytes = m_a;
                ps.b_bytes = m_b;
                ps.b_off = m_boff;
                ps.packet_bytes = m_pkt;
                ps.merged = true;
                max_lora_packet_bytes = std::max(max_lora_packet_bytes, ps.packet_bytes);
                steps.push_back(ps);
                use_merged = true;
            }
        }
        if (!use_merged) {
            for (size_t i = 0; i < g.raw_count; ++i) {
                const auto& rs = raw_steps[g.first_raw + i];
                PacketStep ps{};
                ps.first_raw = g.first_raw + i;
                ps.raw_count = 1;
                ps.N = t.N;
                ps.K = t.K;
                ps.total_rank = rs.match.rank;
                ps.a_bytes = rs.match.lora_a->nbytes();
                ps.b_bytes = rs.match.lora_b->nbytes();
                ps.b_off = align256(ps.a_bytes);
                ps.packet_bytes = ps.b_off + align256(ps.b_bytes);
                ps.merged = false;
                max_lora_packet_bytes = std::max(max_lora_packet_bytes, ps.packet_bytes);
                steps.push_back(ps);
            }
        }
        plans.push_back(TargetFoldPlan{g.target, step0, steps.size() - step0});
    }

    float* d_w_f32 = nullptr;
    uint8_t* d_lora_slots[2] = {nullptr, nullptr};
    uint8_t* h_pinned_slots[2] = {nullptr, nullptr};
    hipStream_t dma_stream = nullptr;
    hipEvent_t h2d_ready[2] = {nullptr, nullptr};
    hipEvent_t slot_free[2] = {nullptr, nullptr};
    hipEvent_t ev_gpu_start = nullptr;
    hipEvent_t ev_gpu_stop = nullptr;
    bool use_scratch = false;
    size_t scratch_mark = 0;

    const size_t total_scratch_needed = align256(max_w_f32_bytes) + 2ull * align256(max_lora_packet_bytes);
    if (scratch_arena != nullptr) {
        const size_t aligned_used = align256(scratch_arena->used());
        if (scratch_arena->capacity() >= aligned_used &&
            (scratch_arena->capacity() - aligned_used) >= total_scratch_needed) {
            use_scratch = true;
            scratch_mark = scratch_arena->mark();
        }
    }

    auto cleanup = [&]() {
        if (dma_stream) (void)hipStreamSynchronize(dma_stream);
        if (ev_gpu_start) (void)hipEventDestroy(ev_gpu_start);
        if (ev_gpu_stop)  (void)hipEventDestroy(ev_gpu_stop);
        for (int s = 0; s < 2; ++s) {
            if (h2d_ready[s]) (void)hipEventDestroy(h2d_ready[s]);
            if (slot_free[s]) (void)hipEventDestroy(slot_free[s]);
            if (h_pinned_slots[s]) (void)hipHostFree(h_pinned_slots[s]);
            if (!use_scratch && d_lora_slots[s]) (void)hipFree(d_lora_slots[s]);
        }
        if (dma_stream) (void)hipStreamDestroy(dma_stream);
        if (!use_scratch) {
            if (d_w_f32) (void)hipFree(d_w_f32);
        } else if (scratch_arena != nullptr) {
            scratch_arena->reset(scratch_mark);
        }
    };

    if (use_scratch) {
        d_w_f32 = static_cast<float*>(scratch_arena->alloc(max_w_f32_bytes, 256));
        d_lora_slots[0] = static_cast<uint8_t*>(scratch_arena->alloc(max_lora_packet_bytes, 256));
        d_lora_slots[1] = static_cast<uint8_t*>(scratch_arena->alloc(max_lora_packet_bytes, 256));
        if (!d_w_f32 || !d_lora_slots[0] || !d_lora_slots[1]) {
            cleanup();
            if (err) *err = "scratch_arena OOM in H3LoRAFolder";
            return false;
        }
    }

    if ((!use_scratch && hipMalloc(&d_w_f32, max_w_f32_bytes) != hipSuccess) ||
        (!use_scratch && hipMalloc(&d_lora_slots[0], max_lora_packet_bytes) != hipSuccess) ||
        (!use_scratch && hipMalloc(&d_lora_slots[1], max_lora_packet_bytes) != hipSuccess) ||
        hipHostMalloc(reinterpret_cast<void**>(&h_pinned_slots[0]), max_lora_packet_bytes, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_pinned_slots[1]), max_lora_packet_bytes, hipHostMallocDefault) != hipSuccess ||
        hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&h2d_ready[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&h2d_ready[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_free[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_free[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreate(&ev_gpu_start) != hipSuccess ||
        hipEventCreate(&ev_gpu_stop) != hipSuccess)
    {
        cleanup();
        if (err) *err = "Failed allocating temporary buffers/events in H3LoRAFolder";
        return false;
    }

    stats.temp_device_bytes = use_scratch ? 0ull : (max_w_f32_bytes + 2 * max_lora_packet_bytes);
    stats.temp_pinned_bytes = 2 * max_lora_packet_bytes;

    auto stage_h2d = [&](size_t step_idx, int slot) -> bool {
        const auto& ps = steps[step_idx];
        if (step_idx >= 2) {
            if (hipEventSynchronize(slot_free[slot]) != hipSuccess) return false;
        }
        auto* dst_a = reinterpret_cast<uint16_t*>(h_pinned_slots[slot]);
        auto* dst_b = reinterpret_cast<uint16_t*>(h_pinned_slots[slot] + ps.b_off);
        if (!ps.merged) {
            const auto& rs = raw_steps[ps.first_raw];
            copy_lora_tensor_to_bf16(
                rs.match.lora_a->host_ptr,
                rs.match.lora_a->dtype,
                dst_a,
                ps.a_bytes / sizeof(uint16_t));
            copy_lora_tensor_to_bf16(
                rs.match.lora_b->host_ptr,
                rs.match.lora_b->dtype,
                dst_b,
                ps.b_bytes / sizeof(uint16_t));
        } else {
            const size_t r_tot = static_cast<size_t>(ps.total_rank);
            const size_t k_sz = static_cast<size_t>(ps.K);
            int32_t r_off = 0;
            for (size_t i = 0; i < ps.raw_count; ++i) {
                const auto& rs = raw_steps[ps.first_raw + i];
                const int32_t ri = rs.match.rank;
                const size_t ri_sz = static_cast<size_t>(ri);
                const float scale_i = (rs.match.alpha / static_cast<float>(ri)) * rs.strength;
                copy_lora_tensor_to_bf16(
                    rs.match.lora_a->host_ptr,
                    rs.match.lora_a->dtype,
                    dst_a + static_cast<size_t>(r_off) * k_sz,
                    ri_sz * k_sz);
                const auto* src_b_u16 = static_cast<const uint16_t*>(rs.match.lora_b->host_ptr);
                const DType dt_b = rs.match.lora_b->dtype;
                if (scale_i == 1.0f) {
                    for (int32_t n = 0; n < ps.N; ++n) {
                        copy_lora_tensor_to_bf16(
                            src_b_u16 + static_cast<size_t>(n) * ri_sz,
                            dt_b,
                            dst_b + static_cast<size_t>(n) * r_tot + static_cast<size_t>(r_off),
                            ri_sz);
                    }
                } else if (dt_b == DType::BF16) {
                    for (int32_t n = 0; n < ps.N; ++n) {
                        const uint16_t* srow = src_b_u16 + static_cast<size_t>(n) * ri_sz;
                        uint16_t* drow = dst_b + static_cast<size_t>(n) * r_tot + static_cast<size_t>(r_off);
                        for (size_t r = 0; r < ri_sz; ++r) {
                            drow[r] = f32_to_bf16_u16_rne(bf16_u16_to_f32(srow[r]) * scale_i);
                        }
                    }
                } else {
                    for (int32_t n = 0; n < ps.N; ++n) {
                        const uint16_t* srow = src_b_u16 + static_cast<size_t>(n) * ri_sz;
                        uint16_t* drow = dst_b + static_cast<size_t>(n) * r_tot + static_cast<size_t>(r_off);
                        for (size_t r = 0; r < ri_sz; ++r) {
                            drow[r] = f32_to_bf16_u16_rne(f16_u16_to_f32(srow[r]) * scale_i);
                        }
                    }
                }
                r_off += ri;
            }
        }
        if (hipMemcpyAsync(d_lora_slots[slot], h_pinned_slots[slot], ps.packet_bytes,
                           hipMemcpyHostToDevice, dma_stream) != hipSuccess) {
            return false;
        }
        if (hipEventRecord(h2d_ready[slot], dma_stream) != hipSuccess) {
            return false;
        }
        return true;
    };

    (void)hipEventRecord(ev_gpu_start, compute_stream);

    if (!stage_h2d(0, 0)) {
        cleanup();
        if (err) *err = "Failed staging initial LoRA packet";
        return false;
    }

    for (const auto& plan : plans) {
        const auto& t = *plan.target;

        // 1. Dequantize old B-tiled INT8 + inverse Regular Hadamard -> d_w_f32 ONCE per target
        launch_dequant_inv_convrot_to_f32(
            t.qdata_btiled, t.weight_scale, d_w_f32,
            t.N, t.K, t.convrot_group, /*src_btiled=*/true, compute_stream, t.weight_preswizzled);

        // 2. Accumulate all matching LoRA deltas in FP32
        for (size_t k = 0; k < plan.step_count; ++k) {
            const size_t step_idx = plan.first_step + k;
            const int cur_slot = static_cast<int>(step_idx & 1);
            const int nxt_slot = cur_slot ^ 1;

            if (step_idx + 1 < steps.size()) {
                if (!stage_h2d(step_idx + 1, nxt_slot)) {
                    cleanup();
                    if (err) *err = "Failed staging overlapped LoRA packet";
                    return false;
                }
            }

            const auto& ps = steps[step_idx];
            (void)hipStreamWaitEvent(compute_stream, h2d_ready[cur_slot], 0);

            const auto* d_lora_a = reinterpret_cast<const __hip_bfloat16*>(d_lora_slots[cur_slot]);
            const auto* d_lora_b = reinterpret_cast<const __hip_bfloat16*>(d_lora_slots[cur_slot] + ps.b_off);
            const float scale_factor = ps.merged
                ? 1.0f
                : ((raw_steps[ps.first_raw].match.alpha / static_cast<float>(ps.total_rank)) *
                   raw_steps[ps.first_raw].strength);

            if (!blas.gemm_bf16_to_f32(
                    d_lora_b, d_lora_a, /*b_transposed=*/false,
                    d_w_f32, t.N, t.K, ps.total_rank,
                    scale_factor, /*beta=*/1.0f, compute_stream, err)) {
                cleanup();
                return false;
            }

            (void)hipEventRecord(slot_free[cur_slot], compute_stream);
        }

        // 3 & 4. Forward Regular Hadamard + per-row absmax/127 unbiased stochastic requant + B-tiled pack ONCE per target.
        // Deterministic per-tensor CRC32 seed matches ComfyUI stochastic_rounding semantics so sub-LSB LoRA deltas
        // (e.g. alpha/rank = 0.0625 turbo LoRAs) survive INT8 requantization unbiased across K.
        const uint32_t raw_crc = crc32_ieee("diffusion_model." + t.model_prefix + ".weight");
        const uint32_t sr_seed = (raw_crc != 0u) ? raw_crc : 1u;
        launch_convrot_requant_pack_btiled(
            d_w_f32, t.qdata_btiled, t.weight_scale, /*out_rowmajor_i8_opt=*/nullptr,
            t.N, t.K, t.convrot_group, compute_stream, sr_seed, t.weight_preswizzled);

        ++stats.folded_matrices;
    }

    (void)hipEventRecord(ev_gpu_stop, compute_stream);
    if (hipEventSynchronize(ev_gpu_stop) != hipSuccess ||
        hipStreamSynchronize(dma_stream) != hipSuccess) {
        cleanup();
        if (err) *err = "Synchronization failed at end of H3LoRAFolder::fold_targets_inplace";
        return false;
    }

    float gpu_ms = 0.0f;
    (void)hipEventElapsedTime(&gpu_ms, ev_gpu_start, ev_gpu_stop);
    stats.gpu_ms = static_cast<double>(gpu_ms);

    cleanup();
    const auto t1 = std::chrono::steady_clock::now();
    stats.total_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool fold_opened_loras_bf16_inplace(
    std::span<const OpenedLoRAView> loras,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    hipStream_t stream,
    std::string* err,
    StaticArena* scratch_arena = nullptr)
{
    struct MatchedBF16 {
        LoRAKeyMatch match{};
        float strength = 0.0f;
    };
    std::vector<MatchedBF16> matches;
    size_t max_a_bytes = 0;
    size_t max_b_bytes = 0;
    for (const auto& lv : loras) {
        if (lv.st == nullptr || lv.strength == 0.0f) continue;
        LoRAKeyMatch m{};
        std::string match_err;
        if (!find_lora_pair(*lv.st, model_prefix, N, K, m, &match_err)) {
            if (!match_err.empty()) {
                if (err) *err = match_err;
                return false;
            }
            continue;
        }
        max_a_bytes = std::max(max_a_bytes, m.lora_a->nbytes());
        max_b_bytes = std::max(max_b_bytes, m.lora_b->nbytes());
        matches.push_back(MatchedBF16{m, lv.strength});
    }
    if (matches.empty()) return true;

    __hip_bfloat16* d_a = nullptr;
    __hip_bfloat16* d_b = nullptr;
    float* d_delta = nullptr;
    const size_t delta_bytes = static_cast<size_t>(N) * K * sizeof(float);
    bool use_scratch = false;
    size_t scratch_mark = 0;
    const size_t scratch_needed = align256(max_a_bytes) + align256(max_b_bytes) + align256(delta_bytes);
    if (scratch_arena != nullptr) {
        const size_t aligned_used = align256(scratch_arena->used());
        if (scratch_arena->capacity() >= aligned_used &&
            (scratch_arena->capacity() - aligned_used) >= scratch_needed) {
            use_scratch = true;
            scratch_mark = scratch_arena->mark();
            d_a = static_cast<__hip_bfloat16*>(scratch_arena->alloc(max_a_bytes, 256));
            d_b = static_cast<__hip_bfloat16*>(scratch_arena->alloc(max_b_bytes, 256));
            d_delta = static_cast<float*>(scratch_arena->alloc(delta_bytes, 256));
            if (!d_a || !d_b || !d_delta) {
                scratch_arena->reset(scratch_mark);
                if (err) *err = "scratch_arena OOM in fold_bf16_weight_inplace";
                return false;
            }
        }
    }
    if (!use_scratch &&
        (hipMalloc(&d_a, max_a_bytes) != hipSuccess ||
         hipMalloc(&d_b, max_b_bytes) != hipSuccess ||
         hipMalloc(&d_delta, delta_bytes) != hipSuccess))
    {
        if (d_a) (void)hipFree(d_a);
        if (d_b) (void)hipFree(d_b);
        if (d_delta) (void)hipFree(d_delta);
        if (err) *err = "hipMalloc failed in fold_bf16_weight_inplace";
        return false;
    }

    PinnedStagingBuffer stage;
    bool ok = stage.init();
    if (!ok && err) *err = "hipHostMalloc failed in fold_bf16_weight_inplace";
    // Zero d_delta before idx==0 GEMM so uninitialized scratch pages cannot trigger 0.0f * NaN.
    if (ok && hipMemsetAsync(d_delta, 0, delta_bytes, stream) != hipSuccess) {
        ok = false;
        if (err) *err = "hipMemsetAsync failed for d_delta in fold_bf16_weight_inplace";
    }
    for (size_t idx = 0; ok && idx < matches.size(); ++idx) {
        const auto& item = matches[idx];
        std::vector<uint16_t> h_a_bf16;
        std::vector<uint16_t> h_b_bf16;
        const void* src_a = item.match.lora_a->host_ptr;
        const void* src_b = item.match.lora_b->host_ptr;
        if (item.match.lora_a->dtype == DType::F16) {
            const size_t cnt = item.match.lora_a->nbytes() / sizeof(uint16_t);
            h_a_bf16.resize(cnt);
            copy_lora_tensor_to_bf16(src_a, DType::F16, h_a_bf16.data(), cnt);
            src_a = h_a_bf16.data();
        }
        if (item.match.lora_b->dtype == DType::F16) {
            const size_t cnt = item.match.lora_b->nbytes() / sizeof(uint16_t);
            h_b_bf16.resize(cnt);
            copy_lora_tensor_to_bf16(src_b, DType::F16, h_b_bf16.data(), cnt);
            src_b = h_b_bf16.data();
        }
        ok = stage.h2d(d_a, src_a, item.match.lora_a->nbytes(), stream) &&
             stage.h2d(d_b, src_b, item.match.lora_b->nbytes(), stream);
        if (ok) {
            const float scale_factor = (item.match.alpha / static_cast<float>(item.match.rank)) * item.strength;
            const float beta = (idx == 0) ? 0.0f : 1.0f;
            ok = blas.gemm_bf16_to_f32(d_b, d_a, false, d_delta, N, K, item.match.rank, scale_factor, beta, stream, err);
        }
    }
    if (ok) {
        launch_f32_add_to_bf16_inplace(weight_bf16_dev, d_delta, static_cast<int64_t>(N) * K, stream);
        ok = (hipStreamSynchronize(stream) == hipSuccess);
        if (!ok && err) *err = "hipStreamSynchronize failed in fold_bf16_weight_inplace";
    }

    if (use_scratch) {
        scratch_arena->reset(scratch_mark);
    } else {
        (void)hipFree(d_delta);
        (void)hipFree(d_b);
        (void)hipFree(d_a);
    }
    return ok;
}

} // namespace

const char* to_string(H3LoraCompatMode mode) noexcept {
    switch (mode) {
        case H3LoraCompatMode::Exact:     return "exact";
        case H3LoraCompatMode::ComfyHalf: return "comfy-half";
        case H3LoraCompatMode::ComfyMmse: return "comfy-mmse";
    }
    return "exact";
}

bool parse_h3_lora_compat_mode(std::string_view text, H3LoraCompatMode& out_mode, std::string* err) {
    size_t b = 0;
    size_t e = text.size();
    while (b < e && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1]))) --e;
    std::string low;
    low.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(text[i]))));
    }
    if (low == "exact") {
        out_mode = H3LoraCompatMode::Exact;
        return true;
    }
    if (low == "comfy-half" || low == "comfy_half") {
        out_mode = H3LoraCompatMode::ComfyHalf;
        return true;
    }
    if (low == "comfy-mmse" || low == "comfy_mmse") {
        out_mode = H3LoraCompatMode::ComfyMmse;
        return true;
    }
    if (err) {
        *err = "invalid lora compat mode '" + std::string(text) + "' (expected exact|comfy-half|comfy-mmse)";
    }
    return false;
}

float compute_bf16_rne_mmse_gain_host(
    const float* base_w_f32,
    const float* delta_f32,
    size_t numel) noexcept
{
    if (base_w_f32 == nullptr || delta_f32 == nullptr || numel == 0) {
        return 1.0f;
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < numel; ++i) {
        const float base_bf16 = bf16_u16_to_f32(f32_to_bf16_u16_rne(base_w_f32[i]));
        const float d = delta_f32[i];
        if (!std::isfinite(base_bf16) || !std::isfinite(d)) {
            continue;
        }
        const float sum_bf16 = bf16_u16_to_f32(f32_to_bf16_u16_rne(base_bf16 + d));
        const double d_rne = static_cast<double>(sum_bf16) - static_cast<double>(base_bf16);
        const double d_exact = static_cast<double>(d);
        num += d_rne * d_exact;
        den += d_rne * d_rne;
    }
    if (!(den > 1e-30) || !std::isfinite(num) || !std::isfinite(den)) {
        return 1.0f;
    }
    const double alpha = num / den;
    if (!std::isfinite(alpha)) {
        return 1.0f;
    }
    return static_cast<float>(std::clamp(alpha, 0.80, 1.35));
}

bool H3LoRAFolder::resolve_block_arena_targets(
    const SafetensorsMmap& model_st,
    const H3Config& cfg,
    int32_t layer_idx,
    void* block_arena_begin,
    size_t block_arena_bytes,
    H3BlockFoldTargets& out_targets,
    std::string* err,
    bool preswizzled)
{
    if (!block_arena_begin) {
        if (err) *err = "Null block_arena_begin in resolve_block_arena_targets";
        return false;
    }
    const auto keys = block_keys(layer_idx);
    size_t off = 0;

    auto step_entry = [&](const std::string& k) -> bool {
        if (!model_st.has(k)) {
            if (err) *err = "Missing model key in resolve_block_arena_targets: " + k;
            return false;
        }
        off += align256(model_st.at(k).nbytes());
        return true;
    };

    if (!step_entry(keys.norm1_weight)) return false;
    if (!step_entry(keys.norm2_weight)) return false;
    if (!step_entry(keys.q_norm_weight)) return false;
    if (!step_entry(keys.k_norm_weight)) return false;

    uint8_t* base = static_cast<uint8_t*>(block_arena_begin);
    const std::string p = "blocks." + std::to_string(layer_idx) + ".";

    auto step_linear = [&](const std::string& prefix,
                           const std::string& wk,
                           const std::string& sk,
                           const std::string& bk,
                           const std::string& qk,
                           H3QuantLinearFoldTarget& dst) -> bool {
        if (!model_st.has(wk) || !model_st.has(sk)) {
            if (err) *err = "Missing linear weight/scale in resolve_block_arena_targets: " + wk;
            return false;
        }
        const auto& ew = model_st.at(wk);
        const auto& es = model_st.at(sk);
        const int32_t N = static_cast<int32_t>(ew.shape[0]);
        const int32_t K = static_cast<int32_t>(ew.shape[1]);
        const size_t tiled_bytes = kernels::tiled_weight_i8_bytes(N, K);

        dst.model_prefix = prefix;
        dst.qdata_btiled = reinterpret_cast<int8_t*>(base + off);
        off += align256(tiled_bytes);

        dst.weight_scale = reinterpret_cast<float*>(base + off);
        off += align256(es.nbytes());

        if (!bk.empty() && model_st.has(bk)) {
            off += align256(model_st.at(bk).nbytes());
        }
        dst.N = N;
        dst.K = K;
        dst.convrot_group = detect_convrot_group(model_st, qk, 256);
        dst.weight_preswizzled = preswizzled;
        return true;
    };

    out_targets.layer_idx = layer_idx;
    if (!step_linear(p + "attn.qkv_proj", keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, keys.qkv_quant, out_targets.linears[0])) return false;
    if (!step_linear(p + "attn.out_proj", keys.out_weight, keys.out_scale, keys.out_bias, keys.out_quant, out_targets.linears[1])) return false;
    if (!step_linear(p + "mlp.fc1",       keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, keys.fc1_quant, out_targets.linears[2])) return false;
    if (!step_linear(p + "mlp.fc2",       keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, keys.fc2_quant, out_targets.linears[3])) return false;

    const auto adaln_layout = H3DiTBlock::compute_adaln_packet_layout(cfg);
    off += 2 * align256(adaln_layout.total_bytes);

    if (block_arena_bytes != 0 && off != block_arena_bytes) {
        if (err) {
            *err = "Arena offset mismatch in resolve_block_arena_targets: computed=" +
                   std::to_string(off) + " actual=" + std::to_string(block_arena_bytes);
        }
        return false;
    }
    return true;
}

bool H3LoRAFolder::collect_touched_module_prefixes(
    std::span<const H3LoRASpec> loras,
    std::vector<std::string>& out_prefixes,
    std::string* err)
{
    out_prefixes.clear();
    std::unordered_set<std::string> seen;
    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        SafetensorsMmap st;
        if (!st.open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(st, err)) {
            return false;
        }
        for (const auto& k : st.keys()) {
            std::string mod = strip_lora_key_to_module_prefix(k);
            if (!mod.empty() && seen.insert(mod).second) {
                out_prefixes.push_back(std::move(mod));
            }
        }
    }
    return true;
}

bool H3LoRAFolder::fold_targets_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    float strength,
    hipStream_t compute_stream,
    std::string* err,
    StaticArena* scratch_arena)
{
    if (strength == 0.0f || targets.empty()) {
        stats_ = H3LoRAFoldStats{};
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    const OpenedLoRAView view{&lora_st, strength, ""};
    return fold_opened_loras_targets_inplace(
        std::span<const OpenedLoRAView>(&view, 1),
        blas, targets, compute_stream, {}, stats_, err, scratch_arena);
}

bool H3LoRAFolder::fold_targets_inplace(
    std::span<const H3LoRASpec> loras,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    hipStream_t compute_stream,
    std::string* err,
    std::span<const std::string> extra_known_prefixes,
    StaticArena* scratch_arena)
{
    stats_ = H3LoRAFoldStats{};
    if (targets.empty() || loras.empty()) {
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    std::vector<std::unique_ptr<SafetensorsMmap>> mmaps;
    std::vector<OpenedLoRAView> views;
    mmaps.reserve(loras.size());
    views.reserve(loras.size());
    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        auto st = std::make_unique<SafetensorsMmap>();
        if (!st->open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(*st, err)) {
            return false;
        }
        views.push_back(OpenedLoRAView{st.get(), spec.strength, spec.path});
        mmaps.push_back(std::move(st));
    }
    if (views.empty()) {
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    return fold_opened_loras_targets_inplace(
        views, blas, targets, compute_stream, extra_known_prefixes, stats_, err, scratch_arena);
}

bool H3LoRAFolder::fold_single_block_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const H3BlockFoldTargets& block_targets,
    float strength,
    const std::array<int8_t*, 4>* debug_rowmajor_out,
    hipStream_t compute_stream,
    std::string* err,
    StaticArena* scratch_arena)
{
    std::vector<H3QuantLinearFoldTarget> vec(block_targets.linears.begin(), block_targets.linears.end());
    if (!fold_targets_inplace(lora_st, blas, vec, strength, compute_stream, err, scratch_arena)) {
        return false;
    }
    if (debug_rowmajor_out != nullptr) {
        for (size_t i = 0; i < 4; ++i) {
            int8_t* dst = (*debug_rowmajor_out)[i];
            if (dst != nullptr) {
                const auto& t = block_targets.linears[i];
                launch_unpack_btiled_i8_to_rowmajor(t.qdata_btiled, dst, t.N, t.K, compute_stream, t.weight_preswizzled);
            }
        }
        if (hipStreamSynchronize(compute_stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed unpacking debug rowmajor weights";
            return false;
        }
    }
    return true;
}

bool H3LoRAFolder::fold_bf16_weight_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    float strength,
    hipStream_t stream,
    std::string* err,
    StaticArena* scratch_arena)
{
    if (strength == 0.0f) return true;
    const OpenedLoRAView view{&lora_st, strength, ""};
    return fold_opened_loras_bf16_inplace(
        std::span<const OpenedLoRAView>(&view, 1),
        blas, model_prefix, weight_bf16_dev, N, K, stream, err, scratch_arena);
}

bool H3LoRAFolder::partition_loras_for_bypass(
    std::span<const H3LoRASpec> loras,
    std::vector<H3LoRASpec>& out_inplace,
    std::vector<H3LoRASpec>& out_bypass,
    std::string* err,
    int32_t max_bypass_rank)
{
    out_inplace.clear();
    out_bypass.clear();
    if (loras.empty()) return true;

    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        if (spec.is_turbo || max_bypass_rank <= 0) {
            out_inplace.push_back(spec);
            continue;
        }

        SafetensorsMmap st;
        if (!st.open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(st, err)) {
            return false;
        }

        int32_t max_block_rank = 0;
        bool has_block_keys = false;
        for (const auto& key : st.keys()) {
            if (key.size() >= 11 && key.compare(key.size() - 11, 11, ".dora_scale") == 0) {
                if (err) *err = "Unsupported DoRA tensor (.dora_scale) detected in LoRA: " + key;
                return false;
            }
            const bool is_a = (key.size() >= 14 && key.compare(key.size() - 14, 14, ".lora_A.weight") == 0) ||
                              (key.size() >= 17 && key.compare(key.size() - 17, 17, ".lora_down.weight") == 0);
            if (!is_a) continue;
            const std::string norm = strip_lora_key_to_module_prefix(key);
            if (norm.rfind("blocks.", 0) != 0) continue;
            const auto& ea = st.at(key);
            if (!is_supported_lora_weight_dtype(ea.dtype) || ea.shape.size() != 2) {
                if (err) *err = "Unsupported LoRA A tensor dtype/shape for " + key;
                return false;
            }
            has_block_keys = true;
            max_block_rank = std::max(max_block_rank, static_cast<int32_t>(ea.shape[0]));
        }

        if (has_block_keys && max_block_rank > 0 && max_block_rank <= max_bypass_rank) {
            out_bypass.push_back(spec);
        } else {
            out_inplace.push_back(spec);
        }
    }
    return true;
}

bool H3LoRAFolder::build_block_bypass_tables(
    std::span<const H3LoRASpec> bypass_loras,
    const H3Config& cfg,
    StaticArena& bypass_arena,
    std::vector<H3BlockLoraBypass>& out_blocks,
    hipStream_t stream,
    std::string* err,
    std::span<const std::string> extra_known_prefixes,
    int32_t convrot_group)
{
    return build_block_bypass_tables_compat(
        bypass_loras,
        cfg,
        bypass_arena,
        out_blocks,
        stream,
        H3LoraCompatMode::Exact,
        nullptr,
        err,
        extra_known_prefixes,
        convrot_group);
}

bool H3LoRAFolder::build_block_bypass_tables_compat(
    std::span<const H3LoRASpec> bypass_loras,
    const H3Config& cfg,
    StaticArena& bypass_arena,
    std::vector<H3BlockLoraBypass>& out_blocks,
    hipStream_t stream,
    H3LoraCompatMode compat_mode,
    const SafetensorsMmap* base_model_st_opt,
    std::string* err,
    std::span<const std::string> extra_known_prefixes,
    int32_t convrot_group)
{
    out_blocks.clear();
    out_blocks.resize(static_cast<size_t>(cfg.num_layers));
    bypass_arena.release();
    if (bypass_loras.empty() || cfg.num_layers <= 0) {
        return true;
    }

    std::vector<std::unique_ptr<SafetensorsMmap>> mmaps;
    std::vector<OpenedLoRAView> views;
    mmaps.reserve(bypass_loras.size());
    views.reserve(bypass_loras.size());
    for (const auto& spec : bypass_loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        auto st = std::make_unique<SafetensorsMmap>();
        if (!st->open(spec.path, err)) return false;
        if (!check_lora_lossless_quant_policy(*st, err)) return false;
        views.push_back(OpenedLoRAView{st.get(), spec.strength, spec.path});
        mmaps.push_back(std::move(st));
    }
    if (views.empty()) return true;

    const int32_t hidden = cfg.hidden_size;
    const int32_t inner  = cfg.num_heads * cfg.head_dim;
    const int32_t ffn    = cfg.ffn_size;

    struct LinearSpec {
        int32_t layer;
        int32_t slot; // 0:qkv, 1:out, 2:fc1, 3:fc2
        std::string prefix;
        int32_t N;
        int32_t K;
        struct MatchItem {
            LoRAKeyMatch match{};
            float strength = 0.0f;
        };
        std::vector<MatchItem> items;
        int32_t total_rank = 0;
    };

    std::vector<LinearSpec> specs;
    specs.reserve(static_cast<size_t>(cfg.num_layers) * 4);
    std::unordered_set<std::string> known_prefixes;
    known_prefixes.reserve(static_cast<size_t>(cfg.num_layers) * 4 + extra_known_prefixes.size());
    for (const auto& kp : extra_known_prefixes) known_prefixes.insert(kp);

    for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        const std::array<std::tuple<int32_t, std::string, int32_t, int32_t>, 4> defs = {{
            {0, p + "attn.qkv_proj", 3 * inner, hidden},
            {1, p + "attn.out_proj", hidden, inner},
            {2, p + "mlp.fc1",       2 * ffn, hidden},
            {3, p + "mlp.fc2",       hidden, ffn},
        }};
        for (const auto& [slot, pref, N, K] : defs) {
            known_prefixes.insert(pref);
            LinearSpec ls{l, slot, pref, N, K, {}, 0};
            for (const auto& lv : views) {
                LoRAKeyMatch m{};
                std::string match_err;
                if (!find_lora_pair(*lv.st, pref, N, K, m, &match_err)) {
                    if (!match_err.empty()) {
                        if (err) *err = match_err;
                        return false;
                    }
                    continue;
                }
                ls.items.push_back({m, lv.strength});
                ls.total_rank += m.rank;
            }
            if (ls.total_rank > 0) {
                specs.push_back(std::move(ls));
            }
        }
    }

    for (const auto& lv : views) {
        warn_unmatched_lora_modules(*lv.st, lv.label, known_prefixes);
    }
    if (specs.empty()) return true;

    size_t total_bytes = 0;
    size_t max_buf_bytes = 0;
    for (const auto& s : specs) {
        const int32_t r_pad = ((s.total_rank + 15) / 16) * 16;
        const size_t a_bytes = static_cast<size_t>(s.total_rank) * static_cast<size_t>(s.K) * sizeof(__hip_bfloat16);
        const size_t b_bytes = static_cast<size_t>(s.N) * static_cast<size_t>(s.total_rank) * sizeof(__hip_bfloat16);
        const size_t sc_bytes = static_cast<size_t>(s.total_rank) * sizeof(float);
        const size_t a_rot_bytes = static_cast<size_t>(r_pad) * static_cast<size_t>(s.K) * sizeof(int8_t);
        const size_t a_sc_bytes = static_cast<size_t>(r_pad) * sizeof(float);
        const size_t b_pad_bytes = (r_pad == s.total_rank)
            ? 0ull
            : (static_cast<size_t>(s.N) * static_cast<size_t>(r_pad) * sizeof(__hip_bfloat16));
        total_bytes += align256(a_bytes) + align256(b_bytes) + align256(sc_bytes) +
                       align256(a_rot_bytes) + align256(a_sc_bytes) + align256(b_pad_bytes);
        max_buf_bytes = std::max({max_buf_bytes, a_bytes, b_bytes, sc_bytes, a_rot_bytes, a_sc_bytes, b_pad_bytes});
    }
    total_bytes += 4096ull;

    if (!bypass_arena.init(total_bytes)) {
        if (err) {
            *err = "Failed allocating lora_bypass_arena (" +
                   std::to_string(total_bytes / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
    }

    PinnedStagingBuffer stage;
    if (!stage.init(std::max<size_t>(max_buf_bytes, 4ull * 1024ull * 1024ull))) {
        bypass_arena.release();
        if (err) *err = "PinnedStagingBuffer::init failed in build_block_bypass_tables";
        return false;
    }

    std::vector<uint16_t> h_b_concat;
    std::vector<uint16_t> h_b_pad_concat;
    std::vector<uint16_t> h_a_concat;
    std::vector<float>    h_scales;
    std::vector<int8_t>   h_a_rot_i8;
    std::vector<float>    h_a_rot_scale;
    std::vector<float>    h_row_f32;
    std::vector<float>    h_mmse_base;
    std::vector<float>    h_mmse_delta;
    std::vector<float>    h_mmse_a_row;

    auto estimate_mmse_gain = [&](const LinearSpec& s) -> float {
        if (s.N <= 0 || s.K <= 0 || s.items.empty()) {
            return 1.0f;
        }
        const int32_t sample_rows = std::min<int32_t>(s.N, 64);
        const size_t sample_elems = static_cast<size_t>(sample_rows) * static_cast<size_t>(s.K);
        h_mmse_base.resize(sample_elems);
        h_mmse_delta.assign(sample_elems, 0.0f);
        h_mmse_a_row.resize(static_cast<size_t>(s.K));

        const SafetensorEntry* base_w = nullptr;
        const SafetensorEntry* base_sc = nullptr;
        if (base_model_st_opt != nullptr) {
            const std::string wk = s.prefix + ".weight";
            if (base_model_st_opt->has(wk)) {
                const auto& ew = base_model_st_opt->at(wk);
                if (ew.host_ptr != nullptr && ew.shape.size() == 2 &&
                    ew.shape[0] == s.N && ew.shape[1] == s.K) {
                    base_w = &ew;
                    const std::string sk = s.prefix + ".weight_scale";
                    if (base_model_st_opt->has(sk)) {
                        const auto& es = base_model_st_opt->at(sk);
                        if (es.host_ptr != nullptr && es.shape.size() >= 1 && es.shape[0] == s.N) {
                            base_sc = &es;
                        }
                    }
                }
            }
        }

        const float synth_std = 1.0f / std::sqrt(static_cast<float>(s.K));
        uint32_t rng = crc32_ieee(s.prefix) ^ 0x9e3779b9u;
        auto next_synth = [&]() -> float {
            // Deterministic Irwin-Hall zero-mean approx unit-variance sample.
            float acc = -2.0f;
            for (int t = 0; t < 4; ++t) {
                rng = rng * 1664525u + 1013904223u;
                acc += static_cast<float>((rng >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
            }
            return acc * (synth_std * 1.7320508f);
        };

        const int32_t row_stride = std::max<int32_t>(1, s.N / sample_rows);
        for (int32_t sr = 0; sr < sample_rows; ++sr) {
            const int32_t n = std::min<int32_t>(sr * row_stride, s.N - 1);
            float* base_dst = h_mmse_base.data() + static_cast<size_t>(sr) * static_cast<size_t>(s.K);
            if (base_w != nullptr && base_w->dtype == DType::I8 && base_sc != nullptr) {
                float sc_n = 1.0f;
                if (base_sc->dtype == DType::F32) {
                    sc_n = static_cast<const float*>(base_sc->host_ptr)[n];
                } else if (base_sc->dtype == DType::BF16) {
                    sc_n = bf16_u16_to_f32(static_cast<const uint16_t*>(base_sc->host_ptr)[n]);
                } else if (base_sc->dtype == DType::F16) {
                    sc_n = f16_u16_to_f32(static_cast<const uint16_t*>(base_sc->host_ptr)[n]);
                }
                const auto* qrow = static_cast<const int8_t*>(base_w->host_ptr) +
                                   static_cast<size_t>(n) * static_cast<size_t>(s.K);
                for (int32_t k = 0; k < s.K; ++k) {
                    base_dst[k] = static_cast<float>(qrow[k]) * sc_n;
                }
                apply_regular_hadamard_row_f32(base_dst, s.K, convrot_group);
            } else if (base_w != nullptr && (base_w->dtype == DType::BF16 || base_w->dtype == DType::F16)) {
                const auto* urow = static_cast<const uint16_t*>(base_w->host_ptr) +
                                   static_cast<size_t>(n) * static_cast<size_t>(s.K);
                lora_row_to_f32(urow, base_w->dtype, base_dst, static_cast<size_t>(s.K));
            } else if (base_w != nullptr && base_w->dtype == DType::F32) {
                const auto* frow = static_cast<const float*>(base_w->host_ptr) +
                                   static_cast<size_t>(n) * static_cast<size_t>(s.K);
                std::memcpy(base_dst, frow, static_cast<size_t>(s.K) * sizeof(float));
            } else {
                for (int32_t k = 0; k < s.K; ++k) {
                    base_dst[k] = next_synth();
                }
            }
        }

        for (const auto& item : s.items) {
            const int32_t ri = item.match.rank;
            const float scale_raw = (item.match.alpha / static_cast<float>(ri)) * item.strength;
            if (scale_raw == 0.0f) continue;
            const DType dt_a = item.match.lora_a->dtype;
            const DType dt_b = item.match.lora_b->dtype;
            const auto* src_a_u16 = static_cast<const uint16_t*>(item.match.lora_a->host_ptr);
            const auto* src_b_u16 = static_cast<const uint16_t*>(item.match.lora_b->host_ptr);
            for (int32_t r = 0; r < ri; ++r) {
                lora_row_to_f32(
                    src_a_u16 + static_cast<size_t>(r) * static_cast<size_t>(s.K),
                    dt_a,
                    h_mmse_a_row.data(),
                    static_cast<size_t>(s.K));
                for (int32_t sr = 0; sr < sample_rows; ++sr) {
                    const int32_t n = std::min<int32_t>(sr * row_stride, s.N - 1);
                    const uint16_t b_u16 = src_b_u16[static_cast<size_t>(n) * static_cast<size_t>(ri) + static_cast<size_t>(r)];
                    const float b_nr = (dt_b == DType::BF16) ? bf16_u16_to_f32(b_u16) : f16_u16_to_f32(b_u16);
                    const float coeff = scale_raw * b_nr;
                    if (coeff == 0.0f) continue;
                    float* delta_dst = h_mmse_delta.data() + static_cast<size_t>(sr) * static_cast<size_t>(s.K);
                    for (int32_t k = 0; k < s.K; ++k) {
                        delta_dst[k] += coeff * h_mmse_a_row[static_cast<size_t>(k)];
                    }
                }
            }
        }

        return compute_bf16_rne_mmse_gain_host(h_mmse_base.data(), h_mmse_delta.data(), sample_elems);
    };

    for (const auto& s : specs) {
        const float mmse_layer_gain = (compat_mode == H3LoraCompatMode::ComfyMmse)
            ? estimate_mmse_gain(s)
            : 1.0f;
        const int32_t r_pad = ((s.total_rank + 15) / 16) * 16;
        const size_t a_elems = static_cast<size_t>(s.total_rank) * static_cast<size_t>(s.K);
        const size_t b_elems = static_cast<size_t>(s.N) * static_cast<size_t>(s.total_rank);
        const size_t a_bytes = a_elems * sizeof(__hip_bfloat16);
        const size_t b_bytes = b_elems * sizeof(__hip_bfloat16);
        const size_t sc_bytes = static_cast<size_t>(s.total_rank) * sizeof(float);
        const size_t a_rot_elems = static_cast<size_t>(r_pad) * static_cast<size_t>(s.K);
        const size_t a_rot_bytes = a_rot_elems * sizeof(int8_t);
        const size_t a_sc_bytes = static_cast<size_t>(r_pad) * sizeof(float);
        const bool need_b_pad = (r_pad != s.total_rank);
        const size_t b_pad_elems = static_cast<size_t>(s.N) * static_cast<size_t>(r_pad);
        const size_t b_pad_bytes = b_pad_elems * sizeof(__hip_bfloat16);

        auto* d_a = static_cast<__hip_bfloat16*>(bypass_arena.alloc(a_bytes, 256));
        auto* d_b = static_cast<__hip_bfloat16*>(bypass_arena.alloc(b_bytes, 256));
        auto* d_sc = static_cast<float*>(bypass_arena.alloc(sc_bytes, 256));
        auto* d_a_rot = static_cast<int8_t*>(bypass_arena.alloc(a_rot_bytes, 256));
        auto* d_a_sc = static_cast<float*>(bypass_arena.alloc(a_sc_bytes, 256));
        auto* d_b_pad = need_b_pad
            ? static_cast<__hip_bfloat16*>(bypass_arena.alloc(b_pad_bytes, 256))
            : d_b;
        if (!d_a || !d_b || !d_sc || !d_a_rot || !d_a_sc || !d_b_pad) {
            bypass_arena.release();
            if (err) *err = "lora_bypass_arena OOM for " + s.prefix;
            return false;
        }

        // Concatenate A[R_total, K] vertically and B[N, R_total] horizontally (converting F16 -> BF16 if needed),
        // plus Regular-Hadamard pre-rotated per-row INT8 A_rot[R_pad, K] + combined a_scale[R_pad].
        h_a_concat.resize(a_elems);
        h_b_concat.resize(b_elems);
        h_scales.resize(static_cast<size_t>(s.total_rank));
        h_a_rot_i8.assign(a_rot_elems, 0);
        h_a_rot_scale.assign(static_cast<size_t>(r_pad), 0.0f);
        h_row_f32.resize(static_cast<size_t>(s.K));
        if (need_b_pad) {
            h_b_pad_concat.assign(b_pad_elems, 0u);
        }

        int32_t r_off = 0;
        for (const auto& item : s.items) {
            const int32_t ri = item.match.rank;
            float scale_i = (item.match.alpha / static_cast<float>(ri)) * item.strength;
            if (compat_mode == H3LoraCompatMode::ComfyHalf) {
                if (ri <= kDefaultBypassMaxRank) {
                    scale_i *= 0.5f;
                }
            } else if (compat_mode == H3LoraCompatMode::ComfyMmse) {
                scale_i *= mmse_layer_gain;
            }
            const DType dt_a = item.match.lora_a->dtype;
            const DType dt_b = item.match.lora_b->dtype;
            const auto* src_a_u16 = static_cast<const uint16_t*>(item.match.lora_a->host_ptr);
            const auto* src_b_u16 = static_cast<const uint16_t*>(item.match.lora_b->host_ptr);

            copy_lora_tensor_to_bf16(
                src_a_u16,
                dt_a,
                h_a_concat.data() + static_cast<size_t>(r_off) * static_cast<size_t>(s.K),
                static_cast<size_t>(ri) * static_cast<size_t>(s.K));

            for (int32_t r = 0; r < ri; ++r) {
                const int32_t gr = r_off + r;
                h_scales[static_cast<size_t>(gr)] = scale_i;
                lora_row_to_f32(
                    src_a_u16 + static_cast<size_t>(r) * static_cast<size_t>(s.K),
                    dt_a,
                    h_row_f32.data(),
                    static_cast<size_t>(s.K));
                apply_regular_hadamard_row_f32(h_row_f32.data(), s.K, convrot_group);
                float absmax = 0.0f;
                for (int32_t k = 0; k < s.K; ++k) {
                    absmax = std::max(absmax, std::fabs(h_row_f32[static_cast<size_t>(k)]));
                }
                int8_t* dst_rot_row = h_a_rot_i8.data() + static_cast<size_t>(gr) * static_cast<size_t>(s.K);
                if (absmax > 0.0f && scale_i != 0.0f) {
                    const float q_scale = std::max(absmax / 127.0f, 1e-30f);
                    const float inv_q_scale = 1.0f / q_scale;
                    for (int32_t k = 0; k < s.K; ++k) {
                        const float q = std::clamp(std::nearbyint(h_row_f32[static_cast<size_t>(k)] * inv_q_scale), -127.0f, 127.0f);
                        dst_rot_row[k] = static_cast<int8_t>(static_cast<int32_t>(q));
                    }
                    h_a_rot_scale[static_cast<size_t>(gr)] = q_scale * scale_i;
                } else {
                    h_a_rot_scale[static_cast<size_t>(gr)] = 0.0f;
                }
            }

            const size_t r_tot = static_cast<size_t>(s.total_rank);
            const size_t ri_sz = static_cast<size_t>(ri);
            for (int32_t n = 0; n < s.N; ++n) {
                uint16_t* dst_b_row = h_b_concat.data() + static_cast<size_t>(n) * r_tot + static_cast<size_t>(r_off);
                copy_lora_tensor_to_bf16(src_b_u16 + static_cast<size_t>(n) * ri_sz, dt_b, dst_b_row, ri_sz);
                if (need_b_pad) {
                    std::memcpy(
                        h_b_pad_concat.data() + static_cast<size_t>(n) * static_cast<size_t>(r_pad) + static_cast<size_t>(r_off),
                        dst_b_row,
                        ri_sz * sizeof(uint16_t));
                }
            }
            r_off += ri;
        }

        const bool h2d_ok =
            stage.h2d(d_a, h_a_concat.data(), a_bytes, stream) &&
            stage.h2d(d_b, h_b_concat.data(), b_bytes, stream) &&
            stage.h2d(d_sc, h_scales.data(), sc_bytes, stream) &&
            stage.h2d(d_a_rot, h_a_rot_i8.data(), a_rot_bytes, stream) &&
            stage.h2d(d_a_sc, h_a_rot_scale.data(), a_sc_bytes, stream) &&
            (!need_b_pad || stage.h2d(d_b_pad, h_b_pad_concat.data(), b_pad_bytes, stream));
        if (!h2d_ok) {
            bypass_arena.release();
            if (err) *err = "H2D upload failed in build_block_bypass_tables for " + s.prefix;
            return false;
        }

        kernels::LoraBypassView view{
            d_a, d_b, d_sc, s.N, s.K, s.total_rank,
            d_a_rot, d_a_sc, d_b_pad, r_pad
        };
        if (s.slot == 2 && s.N == 2 * ffn && ffn > 0 && d_b_pad != nullptr) {
            view.b_gate_pad_bf16 = d_b_pad;
            view.b_up_pad_bf16   = d_b_pad + static_cast<int64_t>(ffn) * static_cast<int64_t>(r_pad);
        }
        auto& blk = out_blocks[static_cast<size_t>(s.layer)];
        if (s.slot == 0) blk.qkv = view;
        else if (s.slot == 1) blk.out = view;
        else if (s.slot == 2) blk.fc1 = view;
        else blk.fc2 = view;
    }

    if (hipStreamSynchronize(stream) != hipSuccess) {
        bypass_arena.release();
        if (err) *err = "hipStreamSynchronize failed in build_block_bypass_tables";
        return false;
    }
    return true;
}

bool H3LoRAFolder::fold_bf16_weight_inplace(
    std::span<const H3LoRASpec> loras,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    hipStream_t stream,
    std::string* err,
    StaticArena* scratch_arena)
{
    if (loras.empty()) return true;
    std::vector<std::unique_ptr<SafetensorsMmap>> mmaps;
    std::vector<OpenedLoRAView> views;
    mmaps.reserve(loras.size());
    views.reserve(loras.size());
    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        auto st = std::make_unique<SafetensorsMmap>();
        if (!st->open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(*st, err)) {
            return false;
        }
        views.push_back(OpenedLoRAView{st.get(), spec.strength, spec.path});
        mmaps.push_back(std::move(st));
    }
    if (views.empty()) return true;
    return fold_opened_loras_bf16_inplace(
        views, blas, model_prefix, weight_bf16_dev, N, K, stream, err, scratch_arena);
}

} // namespace r9700::models::h3

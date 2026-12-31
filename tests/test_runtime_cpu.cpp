#include "r9700/arena.hpp"
#include "r9700/lifetime_planner.hpp"
#include "r9700/paths.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include "r9700/vmm_pool.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

bool verify_checkpoint(const std::string& path, bool expect_pruned) {
    r9700::SafetensorsMmap st;
    std::string err;
    if (!st.open(path, &err)) {
        std::cerr << "[FAIL] open(" << path << "): " << err << "\n";
        return false;
    }

    r9700::models::h3::H3Config cfg{};
    if (!r9700::models::h3::detect_h3_config(st, cfg, &err)) {
        std::cerr << "[FAIL] detect_h3_config(" << path << "): " << err << "\n";
        return false;
    }

    std::cout << "[INFO] Loaded " << path << "\n"
              << "       layers=" << cfg.num_layers
              << " hidden=" << cfg.hidden_size
              << " heads=" << cfg.num_heads
              << " head_dim=" << cfg.head_dim
              << " ffn=" << cfg.ffn_size
              << " rot_dim=" << cfg.rot_dim
              << " adaln_in=" << cfg.adaln_in_dim
              << " adaln_out=" << cfg.adaln_out_features
              << " adaln_pruned=" << (cfg.adaln_is_pruned ? "true" : "false")
              << " norm_eps=" << cfg.norm_eps
              << " qk_norm_eps=" << cfg.qk_norm_eps << "\n";

    if (cfg.num_layers != 50 || cfg.hidden_size != 5376 ||
        cfg.num_heads != 56 || cfg.head_dim != 128 ||
        cfg.ffn_size != 14336 || cfg.rot_dim != 96 ||
        cfg.adaln_out_features != 96768) {
        std::cerr << "[FAIL] Unexpected H3 model dimensions\n";
        return false;
    }
    if (cfg.adaln_is_pruned != expect_pruned) {
        std::cerr << "[FAIL] Expected adaln_is_pruned=" << expect_pruned
                  << " got " << cfg.adaln_is_pruned << "\n";
        return false;
    }
    if (!expect_pruned && cfg.adaln_in_dim != 2688) {
        std::cerr << "[FAIL] Expected unpruned adaln_in_dim=2688, got " << cfg.adaln_in_dim << "\n";
        return false;
    }
    if (expect_pruned && cfg.adaln_in_dim != 8) {
        std::cerr << "[FAIL] Expected pruned adaln_in_dim=8, got " << cfg.adaln_in_dim << "\n";
        return false;
    }

    const auto keys = r9700::models::h3::block_keys(0);
    const std::pair<std::string, int32_t> quant_checks[] = {
        {keys.qkv_quant, 256},
        {keys.out_quant, 256},
        {keys.fc1_quant, 256},
        {keys.fc2_quant, 256},
    };
    for (const auto& [qkey, expected_gs] : quant_checks) {
        if (!st.has(qkey)) {
            std::cerr << "[FAIL] Missing quant key: " << qkey << "\n";
            return false;
        }
        const std::string qjson = st.read_utf8_tensor(qkey);
        r9700::models::h3::ComfyQuantInfo qinfo{};
        if (!r9700::models::h3::parse_comfy_quant(qjson, qinfo) ||
            !qinfo.convrot || qinfo.convrot_groupsize != expected_gs) {
            std::cerr << "[FAIL] Unexpected comfy_quant for " << qkey << ": " << qjson << "\n";
            return false;
        }
    }

    if (!expect_pruned) {
        if (!st.has(keys.adaln_quant) || !st.has(keys.adaln_scale) || !st.has(keys.adaln_bias)) {
            std::cerr << "[FAIL] Missing unpruned adaln_proj quant/scale/bias tensors\n";
            return false;
        }
        const std::string aqjson = st.read_utf8_tensor(keys.adaln_quant);
        r9700::models::h3::ComfyQuantInfo aqinfo{};
        if (!r9700::models::h3::parse_comfy_quant(aqjson, aqinfo) ||
            !aqinfo.convrot || aqinfo.convrot_groupsize != 64) {
            std::cerr << "[FAIL] Unexpected adaln comfy_quant: " << aqjson << "\n";
            return false;
        }
        if (st.at(keys.adaln_weight).dtype != r9700::DType::I8 ||
            st.at(keys.adaln_bias).dtype != r9700::DType::BF16) {
            std::cerr << "[FAIL] Unexpected unpruned adaln dtypes\n";
            return false;
        }
    }

    return true;
}

bool verify_arena_plan_alloc() {
    // Overflow / wraparound guards
    {
        const auto p1 = r9700::arena_plan_alloc(
            std::numeric_limits<uintptr_t>::max() - 16u, 32u, 1024u, 64u, 256u, 0u);
        if (p1.ok) {
            std::cerr << "[FAIL] arena_plan_alloc must reject base_addr + current_offset wraparound\n";
            return false;
        }
        const auto p2 = r9700::arena_plan_alloc(
            0x100000u, std::numeric_limits<size_t>::max() - 8u,
            std::numeric_limits<size_t>::max(), 16u, 256u, 0u);
        if (p2.ok) {
            std::cerr << "[FAIL] arena_plan_alloc must reject alignment pad overflow\n";
            return false;
        }
        const auto p3 = r9700::arena_plan_alloc(
            0x100000u, 128u, 4096u, std::numeric_limits<size_t>::max(), 256u, 0u);
        if (p3.ok) {
            std::cerr << "[FAIL] arena_plan_alloc must reject bytes > capacity - aligned\n";
            return false;
        }
        const auto p4 = r9700::arena_plan_alloc(0x100000u, 512u, 256u, 64u, 256u, 0u);
        if (p4.ok) {
            std::cerr << "[FAIL] arena_plan_alloc must reject current_offset > capacity\n";
            return false;
        }
    }
    // Valid small non-colored and large colored plans
    {
        const auto p_small = r9700::arena_plan_alloc(0x100000u, 13u, 4096u, 128u, 256u, 3u);
        if (!p_small.ok || p_small.colored || p_small.offset != 256u) {
            std::cerr << "[FAIL] arena_plan_alloc small allocation mismatch\n";
            return false;
        }
        constexpr size_t kLarge = r9700::StaticArena::kCacheColorThreshold;
        const auto p_large = r9700::arena_plan_alloc(
            0x1000000u, 0u, kLarge + (128ULL << 10), kLarge, 256u, 5u);
        if (!p_large.ok || !p_large.colored || p_large.coloring_pad >= r9700::StaticArena::kCacheColorStride) {
            std::cerr << "[FAIL] arena_plan_alloc large colored allocation mismatch\n";
            return false;
        }
    }
    std::cout << "[PASS] arena_plan_alloc wraparound and coloring checks\n";
    return true;
}

bool verify_vmm_plan_ranges() {
    constexpr size_t kGran = r9700::VmmPool::kDefaultGranularity;
    constexpr size_t kVaAlign = r9700::VmmPool::kVirtualReserveAlignment;
    if (r9700::vmm_virtual_reserve_alignment(kGran) != kVaAlign) {
        std::cerr << "[FAIL] vmm_virtual_reserve_alignment expected 64 MiB\n";
        return false;
    }
    if (r9700::vmm_align_up(std::numeric_limits<size_t>::max() - 16u, kGran) != 0u) {
        std::cerr << "[FAIL] vmm_align_up must return 0 on size_t overflow\n";
        return false;
    }

    std::vector<r9700::VmmSubRange> ranges;
    size_t mapped = 0;
    const std::vector<size_t> reqs = {1024u, 33333u, (3ULL << 20) + 17u, 512u};
    if (!r9700::vmm_plan_ranges(reqs, 256u, kGran, ranges, mapped)) {
        std::cerr << "[FAIL] vmm_plan_ranges failed on valid requests\n";
        return false;
    }
    if (ranges.size() != reqs.size() || (mapped % kGran) != 0u ||
        !r9700::vmm_validate_ranges(ranges, 256u, mapped)) {
        std::cerr << "[FAIL] vmm_validate_ranges rejected planned ranges\n";
        return false;
    }

    // Overflow request must fail cleanly
    std::vector<r9700::VmmSubRange> bad_ranges;
    size_t bad_mapped = 0;
    if (r9700::vmm_plan_ranges({1024u, std::numeric_limits<size_t>::max() - 128u}, 256u, kGran, bad_ranges, bad_mapped)) {
        std::cerr << "[FAIL] vmm_plan_ranges must reject overflowing cumulative sizes\n";
        return false;
    }
    std::cout << "[PASS] vmm_plan_ranges alignment and overflow checks\n";
    return true;
}

bool verify_safetensors_writer_atomic() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("r9700_st_writer_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::filesystem::path out_path = tmp_dir / "atomic_roundtrip.safetensors";

    auto cleanup = [&]() {
        std::error_code rm_ec;
        std::filesystem::remove_all(tmp_dir, rm_ec);
    };

    for (int iter = 0; iter < 3; ++iter) {
        r9700::SafetensorsWriter writer;
        writer.add_metadata("format", "pt");
        writer.add_metadata("iter", std::to_string(iter));
        const std::vector<float> f32_vals = {1.5f + static_cast<float>(iter), -2.25f, 0.0f, 42.0f};
        const std::vector<int8_t> i8_vals = {1, -2, 3, -4, 5};
        std::string err;
        if (!writer.add_tensor("w_f32", r9700::DType::F32, {2, 2}, f32_vals.data(), true, &err) ||
            !writer.add_tensor("w_i8", r9700::DType::I8, {5}, i8_vals.data(), true, &err) ||
            !writer.write_to_file(out_path.string(), &err)) {
            std::cerr << "[FAIL] SafetensorsWriter round-trip write failed: " << err << "\n";
            cleanup();
            return false;
        }

        r9700::SafetensorsMmap st;
        if (!st.open(out_path.string(), &err)) {
            std::cerr << "[FAIL] SafetensorsMmap open failed: " << err << "\n";
            cleanup();
            return false;
        }
        if (!st.has("w_f32") || !st.has("w_i8")) {
            std::cerr << "[FAIL] Missing tensors after atomic write\n";
            cleanup();
            return false;
        }
        const auto& ef = st.at("w_f32");
        const auto* fp = static_cast<const float*>(ef.host_ptr);
        if (ef.nbytes() != f32_vals.size() * sizeof(float) ||
            std::fabs(fp[0] - f32_vals[0]) > 1e-6f || std::fabs(fp[3] - 42.0f) > 1e-6f) {
            std::cerr << "[FAIL] F32 payload mismatch after atomic write\n";
            cleanup();
            return false;
        }
        st.close();
    }

    // Ensure no leftover .tmp.<pid>.<seq> files remain in tmp_dir
    for (const auto& ent : std::filesystem::directory_iterator(tmp_dir, ec)) {
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            std::cerr << "[FAIL] Leftover temp file found: " << name << "\n";
            cleanup();
            return false;
        }
    }
    cleanup();
    std::cout << "[PASS] SafetensorsWriter atomic write & round-trip checks\n";
    return true;
}

bool verify_vmm_v2_and_runtime_primitives() {
    // 1. VmmPool hybrid 64M+2M planner
    constexpr size_t kGran = r9700::VmmPool::kDefaultGranularity;
    constexpr size_t kHuge = r9700::VmmPool::kVirtualReserveAlignment;
    const size_t req_243f = 243ULL * 10ULL * (1ULL << 20) + 777777ULL;
    const auto hp = r9700::vmm_plan_hybrid_64m_2m(req_243f, kGran, kHuge);
    if (hp.huge_64m_count * kHuge + hp.tail_2m_count * kGran != hp.total_mapped_bytes ||
        hp.total_mapped_bytes < req_243f || (hp.total_mapped_bytes - req_243f) >= kGran) {
        std::cerr << "[FAIL] vmm_plan_hybrid_64m_2m failed in test_runtime_cpu\n";
        return false;
    }

    // 2. Lifetime planner sanity
    const std::vector<r9700::TensorLifetimeReq> lreqs = {
        {1u, 16ULL << 20, 256u, 0, 2, true},
        {2u, 20ULL << 20, 256u, 1, 3, true},
        {3u, 16ULL << 20, 256u, 3, 5, true},
    };
    const auto lplan = r9700::plan_tensor_lifetimes(lreqs, 0x20000000ULL);
    if (!lplan.ok || !r9700::validate_lifetime_plan(lreqs, lplan) ||
        lplan.placements[0].gl2_color == lplan.placements[1].gl2_color) {
        std::cerr << "[FAIL] plan_tensor_lifetimes failed in test_runtime_cpu\n";
        return false;
    }

    // 3. StaticArena external view & epoch_digest
    std::vector<uint8_t> buf(4ULL << 20, 0u);
    r9700::StaticArena ext;
    if (!ext.init_external_view(buf.data(), buf.size(), false) || ext.owns_memory() ||
        ext.epoch_digest() == 0u || ext.alloc(1ULL << 20, 256u) == nullptr) {
        std::cerr << "[FAIL] StaticArena::init_external_view failed in test_runtime_cpu\n";
        return false;
    }
    const uint64_t ep = ext.epoch_digest();
    ext.release();
    if (ext.epoch_digest() == ep) {
        std::cerr << "[FAIL] StaticArena::release did not advance epoch_digest\n";
        return false;
    }

    // 4. PinnedSlabPool <= 512 MiB cap
    r9700::PinnedSlabPool pool;
    if (pool.set_max_budget_bytes((512ULL << 20) + 1u) ||
        !pool.set_max_budget_bytes(4ULL << 20)) {
        std::cerr << "[FAIL] PinnedSlabPool budget cap check failed\n";
        return false;
    }
    {
        auto a = pool.acquire(2ULL << 20);
        auto b = pool.acquire(2ULL << 20);
        auto c = pool.acquire(1ULL << 20);
        if (!a || !b || c || pool.total_allocated_bytes() > (4ULL << 20)) {
            std::cerr << "[FAIL] PinnedSlabPool acquire cap enforcement failed\n";
            return false;
        }
    }
    pool.release_all();
    if (pool.total_allocated_bytes() != 0u || pool.in_use_bytes() != 0u) {
        std::cerr << "[FAIL] PinnedSlabPool release_all failed\n";
        return false;
    }

    std::cout << "[PASS] VmmPool v2, LifetimePlanner, StaticArena external view, and PinnedSlabPool checks\n";
    return true;
}

} // namespace

int main() {
    if (!verify_arena_plan_alloc()) {
        return 1;
    }
    if (!verify_vmm_plan_ranges()) {
        return 1;
    }
    if (!verify_safetensors_writer_atomic()) {
        return 1;
    }
    if (!verify_vmm_v2_and_runtime_primitives()) {
        return 1;
    }

    const std::string unpruned_path =
        (r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors");
    const std::string pruned_path =
        (r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors");

    if (!std::filesystem::exists(unpruned_path) && !require_real_models()) {
        std::cout << "[SKIP] " << unpruned_path << "\n";
    } else if (!verify_checkpoint(unpruned_path, false)) {
        return 1;
    }
    if (!std::filesystem::exists(pruned_path) && !require_real_models()) {
        std::cout << "[SKIP] " << pruned_path << "\n";
    } else if (!verify_checkpoint(pruned_path, true)) {
        return 1;
    }

    std::cout << "[PASS] test_runtime_cpu all checks green.\n";
    return 0;
}

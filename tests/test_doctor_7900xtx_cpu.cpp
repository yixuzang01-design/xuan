#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include <sys/resource.h>

#if !defined(XUAN_ARCH_GFX1100)
#error "test_doctor_7900xtx_cpu.cpp must be compiled with -DXUAN_ARCH_GFX1100=1"
#endif

namespace r9700 {
namespace doctor_gfx1100 {

struct Navi31GpuClassification {
    bool is_navi31 = false;
    bool is_xtx_24gb = false;
    bool is_xt_20gb = false;
    bool block_streamer_ready = false;
    std::string sku_name;
    double vram_total_gib = 0.0;
    double headless_budget_gib = 0.0;
    double desktop_budget_gib = 0.0;
    std::string detail;
};

struct HostMemInfo {
    bool parsed = false;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_available_bytes = 0;
    double mem_total_gib = 0.0;
    double mem_available_gib = 0.0;
    std::string recommended_backing_mode;
    bool hip_graph_recommended = false;
    bool low_ram_warn = false;
    std::string note;
};

struct MemlockEvaluation {
    bool ok = false;
    bool unlimited = false;
    uint64_t soft_limit_bytes = 0;
    uint64_t hard_limit_bytes = 0;
    double soft_limit_gib = 0.0;
    std::string status;
    std::string hint;
};

struct Navi31PowerCapAdvice {
    bool known = false;
    double power_cap_w = 0.0;
    std::string tier;
    std::string display;
    std::string advice;
};

Navi31GpuClassification classify_navi31_gpu(const std::string& device_id,
                                            uint64_t vram_total_bytes,
                                            const std::string& kfd_gfx_arch = "");

HostMemInfo parse_meminfo_text(const std::string& meminfo_text);

MemlockEvaluation evaluate_memlock_bytes(uint64_t soft_limit_bytes,
                                         uint64_t hard_limit_bytes,
                                         bool is_unlimited = false);

Navi31PowerCapAdvice classify_navi31_power_cap(double power_cap_w);

} // namespace doctor_gfx1100
} // namespace r9700

namespace {

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define EXPECT(expr) expect((expr), #expr, __LINE__)

void test_classify_navi31_gpu() {
    using namespace r9700::doctor_gfx1100;

    // 1. RX 7900 XTX 24GB (0x744c, 24 GiB)
    const uint64_t vram_24g = 24ULL << 30;
    const auto xtx = classify_navi31_gpu("0x744c", vram_24g, "gfx1100");
    EXPECT(xtx.is_navi31);
    EXPECT(xtx.is_xtx_24gb);
    EXPECT(!xtx.is_xt_20gb);
    EXPECT(xtx.block_streamer_ready);
    EXPECT(xtx.sku_name.find("7900 XTX") != std::string::npos);
    EXPECT(std::fabs(xtx.headless_budget_gib - 23.3) < 0.05);
    EXPECT(std::fabs(xtx.desktop_budget_gib - 22.3) < 0.05);
    EXPECT(xtx.detail.find("BlockStreamer") != std::string::npos);

    // Upper-case hex PCI ID and slightly below 24.0 GiB (23.98 GiB reported by amdgpu)
    const uint64_t vram_23_98g = static_cast<uint64_t>(23.98 * 1073741824.0);
    const auto xtx_upper = classify_navi31_gpu("0x744C", vram_23_98g, "");
    EXPECT(xtx_upper.is_navi31);
    EXPECT(xtx_upper.is_xtx_24gb);
    EXPECT(xtx_upper.block_streamer_ready);

    // 2. RX 7900 XT 20GB (0x744c, 20 GiB)
    const uint64_t vram_20g = 20ULL << 30;
    const auto xt = classify_navi31_gpu("0x744c", vram_20g, "gfx1100");
    EXPECT(xt.is_navi31);
    EXPECT(!xt.is_xtx_24gb);
    EXPECT(xt.is_xt_20gb);
    EXPECT(xt.block_streamer_ready);
    EXPECT(xt.sku_name.find("7900 XT") != std::string::npos);
    EXPECT(std::fabs(xt.headless_budget_gib - 19.3) < 0.05);
    EXPECT(std::fabs(xt.desktop_budget_gib - 18.3) < 0.05);

    // 3. Non-Navi31 GPU (e.g. R9700 0x7551 / gfx1201 or AM5 iGPU 0x13c0 / gfx1036)
    const auto r9700 = classify_navi31_gpu("0x7551", 32ULL << 30, "gfx1201");
    EXPECT(!r9700.is_navi31);
    EXPECT(!r9700.is_xtx_24gb);
    EXPECT(!r9700.is_xt_20gb);
    EXPECT(!r9700.block_streamer_ready);
    EXPECT(r9700.sku_name == "non-Navi31");

    const auto igpu = classify_navi31_gpu("0x13c0", 2ULL << 30, "gfx1036");
    EXPECT(!igpu.is_navi31);
    EXPECT(!igpu.block_streamer_ready);
}

void test_parse_meminfo_text() {
    using namespace r9700::doctor_gfx1100;

    // 1. 64 GiB host -> PinnedContiguousRing + HIP Graph
    const std::string mem64 =
        "MemTotal:       65536000 kB\n"
        "MemFree:        48000000 kB\n"
        "MemAvailable:   54000000 kB\n"
        "Buffers:          512000 kB\n";
    const auto m64 = parse_meminfo_text(mem64);
    EXPECT(m64.parsed);
    EXPECT(m64.mem_total_bytes == 65536000ULL * 1024ULL);
    EXPECT(m64.mem_available_bytes == 54000000ULL * 1024ULL);
    EXPECT(m64.mem_total_gib > 60.0 && m64.mem_total_gib < 65.0);
    EXPECT(m64.recommended_backing_mode == "PinnedContiguousRing");
    EXPECT(m64.hip_graph_recommended);
    EXPECT(!m64.low_ram_warn);

    // 2. 64 GiB host with low MemAvailable (<18 GiB) -> still PinnedContiguousRing but warns
    const std::string mem64_low_avail =
        "MemTotal:       65536000 kB\n"
        "MemAvailable:   10485760 kB\n";
    const auto m64_la = parse_meminfo_text(mem64_low_avail);
    EXPECT(m64_la.parsed);
    EXPECT(m64_la.recommended_backing_mode == "PinnedContiguousRing");
    EXPECT(m64_la.hip_graph_recommended);
    EXPECT(m64_la.low_ram_warn);

    // 3. 32 GiB host -> ChunkedUnpinnedStaging Eager fallback
    const std::string mem32 =
        "MemTotal:       32768000 kB\n"
        "MemFree:        20000000 kB\n"
        "MemAvailable:   26000000 kB\n";
    const auto m32 = parse_meminfo_text(mem32);
    EXPECT(m32.parsed);
    EXPECT(m32.mem_total_gib > 30.0 && m32.mem_total_gib < 33.0);
    EXPECT(m32.recommended_backing_mode == "ChunkedUnpinnedStaging");
    EXPECT(!m32.hip_graph_recommended);
    EXPECT(m32.low_ram_warn);

    // 4. Empty / invalid meminfo -> safe Eager fallback
    const auto bad = parse_meminfo_text("garbage\n");
    EXPECT(!bad.parsed);
    EXPECT(bad.recommended_backing_mode == "ChunkedUnpinnedStaging");
    EXPECT(!bad.hip_graph_recommended);
    EXPECT(bad.low_ram_warn);
}

void test_evaluate_memlock_bytes() {
    using namespace r9700::doctor_gfx1100;

    // 1. Unlimited (RLIM_INFINITY)
    const auto unlim = evaluate_memlock_bytes(static_cast<uint64_t>(RLIM_INFINITY),
                                              static_cast<uint64_t>(RLIM_INFINITY),
                                              true);
    EXPECT(unlim.ok);
    EXPECT(unlim.unlimited);
    EXPECT(unlim.status == "OK");
    EXPECT(unlim.hint.empty());

    // Unlimited detected from RLIM_INFINITY value even with default bool=false
    const auto unlim2 = evaluate_memlock_bytes(static_cast<uint64_t>(RLIM_INFINITY),
                                               static_cast<uint64_t>(RLIM_INFINITY));
    EXPECT(unlim2.ok);
    EXPECT(unlim2.unlimited);

    // 2. 24 GiB (>= 16 GiB threshold) -> OK
    const uint64_t lim_24g = 24ULL << 30;
    const auto ok24 = evaluate_memlock_bytes(lim_24g, lim_24g, false);
    EXPECT(ok24.ok);
    EXPECT(!ok24.unlimited);
    EXPECT(ok24.status == "OK");
    EXPECT(std::fabs(ok24.soft_limit_gib - 24.0) < 0.01);
    EXPECT(ok24.hint.empty());

    // 3. 64 KiB (< 16 GiB threshold) -> WARN with ulimit/limits.conf hint
    const uint64_t lim_64k = 64ULL << 10;
    const auto low64k = evaluate_memlock_bytes(lim_64k, lim_64k, false);
    EXPECT(!low64k.ok);
    EXPECT(!low64k.unlimited);
    EXPECT(low64k.status == "WARN");
    EXPECT(low64k.hint.find("ulimit -l unlimited") != std::string::npos);
    EXPECT(low64k.hint.find("limits.conf") != std::string::npos);
}

void test_classify_navi31_power_cap() {
    using namespace r9700::doctor_gfx1100;

    // 1. Sweet spot 270-300W (test lower bound, mid, upper bound)
    for (double w : {270.0, 285.0, 300.0}) {
        const auto p = classify_navi31_power_cap(w);
        EXPECT(p.known);
        EXPECT(p.tier == "sweet_spot_270_300W");
        EXPECT(p.display.find("sweet spot") != std::string::npos);
    }

    // 2. Stock 355W
    const auto stock = classify_navi31_power_cap(355.0);
    EXPECT(stock.known);
    EXPECT(stock.tier == "stock_355W");
    EXPECT(stock.display.find("stock 355W") != std::string::npos);
    EXPECT(stock.advice.find("270-300 W") != std::string::npos);
    EXPECT(stock.advice.find("read-only") != std::string::npos);

    // 3. Low power (<270W)
    const auto low = classify_navi31_power_cap(220.0);
    EXPECT(low.known);
    EXPECT(low.tier == "low_power");

    // 4. Unknown (0W)
    const auto unk = classify_navi31_power_cap(0.0);
    EXPECT(!unk.known);
    EXPECT(unk.tier == "unknown");
}

} // namespace

int main() {
    test_classify_navi31_gpu();
    test_parse_meminfo_text();
    test_evaluate_memlock_bytes();
    test_classify_navi31_power_cap();

    if (g_failures != 0) {
        std::cerr << "[test_doctor_7900xtx_cpu] FAILED with " << g_failures << " assertion(s).\n";
        return 1;
    }
    std::cout << "[test_doctor_7900xtx_cpu] ALL PASS (navi31 sku, meminfo, memlock, power_cap)\n";
    return 0;
}

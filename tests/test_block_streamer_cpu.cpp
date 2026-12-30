#include "r9700/block_streamer.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kGiB = 1ULL << 30;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

uint8_t make_pattern_byte(uint32_t block_id, size_t offset) {
    const uint64_t x = (static_cast<uint64_t>(block_id) * 1315423911ULL) ^
                       (static_cast<uint64_t>(offset) * 2654435761ULL) ^ 0xA55A5AA5ULL;
    return static_cast<uint8_t>((x >> 16) ^ (x & 0xFFULL));
}

std::vector<uint8_t> make_block_payload(uint32_t block_id, size_t nbytes) {
    std::vector<uint8_t> buf(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        buf[i] = make_pattern_byte(block_id, i);
    }
    return buf;
}

void verify_block_bytes(const void* ptr,
                        uint32_t block_id,
                        size_t byte_size,
                        size_t stride_bytes) {
    CHECK(ptr != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(ptr) % r9700::BlockStreamer::kBlockAlignBytes) == 0);
    const auto* bytes = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < byte_size; ++i) {
        const uint8_t expected = make_pattern_byte(block_id, i);
        if (bytes[i] != expected) {
            std::fprintf(stderr,
                         "[FAIL] data mismatch block=%u offset=%zu got=0x%02x expected=0x%02x\n",
                         block_id, i, bytes[i], expected);
            std::exit(1);
        }
    }
    for (size_t i = byte_size; i < stride_bytes; ++i) {
        if (bytes[i] != 0) {
            std::fprintf(stderr,
                         "[FAIL] non-zero padding tail block=%u offset=%zu got=0x%02x\n",
                         block_id, i, bytes[i]);
            std::exit(1);
        }
    }
}

void test_plan_full_resident() {
    const size_t block_bytes = 367ULL * kMiB + 768ULL * 1024ULL; // 367.75 MiB
    const auto plan = r9700::plan_hybrid_blocks(
        /*total_blocks=*/50,
        block_bytes,
        /*vram_budget_bytes=*/32ULL * kGiB,
        /*static_overhead_bytes=*/4ULL * kGiB,
        /*repack_scratch_bytes=*/298ULL * kMiB,
        /*available_host_ram_bytes=*/64ULL * kGiB,
        /*desired_ring_slots=*/2);

    CHECK(plan.valid);
    CHECK(plan.total_blocks == 50);
    CHECK(plan.resident_blocks == 50);
    CHECK(plan.streamed_blocks == 0);
    CHECK(plan.ring_slots == 0);
    CHECK(plan.block_stride_bytes == block_bytes);
    CHECK((plan.block_stride_bytes % 256ULL) == 0);
    CHECK(plan.resident_vram_bytes == 50ULL * block_bytes);
    CHECK(plan.ring_vram_bytes == 0);
    CHECK(plan.total_vram_bytes == plan.resident_vram_bytes);
    CHECK(plan.host_pinned_bytes == 0);
    CHECK(plan.repack_scratch_reserved == 298ULL * kMiB);
    CHECK(plan.hip_graph_compatible);
    CHECK(plan.total_vram_bytes + 4ULL * kGiB + 298ULL * kMiB <= 32ULL * kGiB);

    // Check 256B alignment on unaligned block_bytes.
    const auto aligned_plan = r9700::plan_hybrid_blocks(
        /*total_blocks=*/4,
        /*block_bytes=*/4096 + 13,
        /*vram_budget_bytes=*/1ULL * kMiB,
        /*static_overhead_bytes=*/0,
        /*repack_scratch_bytes=*/0);
    CHECK(aligned_plan.valid);
    CHECK(aligned_plan.block_stride_bytes == 4352);
    CHECK(aligned_plan.resident_blocks == 4);
    CHECK(aligned_plan.ring_slots == 0);

    std::printf("[PASS] test_plan_full_resident\n");
}

void test_plan_hybrid_desktop_24gb() {
    // Simulated 24 GiB desktop budget: 22,835 MiB usable VRAM,
    // 50 blocks x 367.75 MiB (= 18,387.5 MiB), 298 MiB repack_scratch.
    const size_t vram_budget = 22835ULL * kMiB;
    const size_t block_bytes = 367ULL * kMiB + 768ULL * 1024ULL; // 367.75 MiB
    const size_t repack_scratch = 298ULL * kMiB;
    const size_t static_overhead = 5300ULL * kMiB; // activations + KV + static weights

    // Available for blocks = 22835 - 5300 - 298 = 17237 MiB.
    // floor(17237 / 367.75) = 46 blocks total -> 2 ring slots + 44 resident, 6 streamed.
    const auto plan = r9700::plan_hybrid_blocks(
        /*total_blocks=*/50,
        block_bytes,
        vram_budget,
        static_overhead,
        repack_scratch,
        /*available_host_ram_bytes=*/64ULL * kGiB,
        /*desired_ring_slots=*/2);

    CHECK(plan.valid);
    CHECK(plan.total_blocks == 50);
    CHECK(plan.ring_slots == 2);
    CHECK(plan.resident_blocks == 44);
    CHECK(plan.streamed_blocks == 6);
    CHECK(plan.resident_vram_bytes == 44ULL * block_bytes);
    CHECK(plan.ring_vram_bytes == 2ULL * block_bytes);
    CHECK(plan.total_vram_bytes == 46ULL * block_bytes);
    CHECK(plan.repack_scratch_reserved == repack_scratch);
    CHECK(plan.total_vram_bytes + static_overhead + repack_scratch <= vram_budget);
    CHECK(plan.backing_mode == r9700::StreamBackingMode::PinnedContiguousRing);
    CHECK(plan.hip_graph_compatible);
    CHECK(plan.host_pinned_bytes == 6ULL * block_bytes);

    // Verify repack_scratch_bytes was genuinely deducted: setting repack_scratch=0
    // frees 298 MiB (17535 MiB available -> floor(17535/367.75) = 47 -> K=45).
    const auto plan_no_repack = r9700::plan_hybrid_blocks(
        /*total_blocks=*/50,
        block_bytes,
        vram_budget,
        static_overhead,
        /*repack_scratch_bytes=*/0,
        /*available_host_ram_bytes=*/64ULL * kGiB,
        /*desired_ring_slots=*/2);
    CHECK(plan_no_repack.valid);
    CHECK(plan_no_repack.resident_blocks == 45);
    CHECK(plan_no_repack.resident_blocks > plan.resident_blocks);

    std::printf("[PASS] test_plan_hybrid_desktop_24gb (K=%u, streamed=%u, slots=%u, vram=%.2f MiB)\n",
                plan.resident_blocks,
                plan.streamed_blocks,
                plan.ring_slots,
                static_cast<double>(plan.total_vram_bytes) / static_cast<double>(kMiB));
}

void test_plan_insufficient_budget() {
    const size_t block_bytes = 367ULL * kMiB + 768ULL * 1024ULL;

    // Overhead + repack exceeds budget.
    const auto p1 = r9700::plan_hybrid_blocks(
        50, block_bytes, 4ULL * kGiB, 4ULL * kGiB, 298ULL * kMiB);
    CHECK(!p1.valid);

    // Remaining VRAM fits only 1 block (< 2 ring slots).
    const auto p2 = r9700::plan_hybrid_blocks(
        50, block_bytes, 1000ULL * kMiB, 100ULL * kMiB, 298ULL * kMiB);
    CHECK(!p2.valid);

    // Zero blocks / zero size / overflow.
    CHECK(!r9700::plan_hybrid_blocks(0, block_bytes, 24ULL * kGiB, 0, 0).valid);
    CHECK(!r9700::plan_hybrid_blocks(10, 0, 24ULL * kGiB, 0, 0).valid);
    CHECK(!r9700::plan_hybrid_blocks(
        10, block_bytes, 24ULL * kGiB, std::numeric_limits<size_t>::max(), 1).valid);

    std::printf("[PASS] test_plan_insufficient_budget\n");
}

void test_plan_host_ram_backing_modes() {
    // 80 blocks x 512 MiB = 40 GiB total; VRAM fits 28 blocks -> K=26, streamed=54 (27 GiB overflow).
    const size_t block_bytes = 512ULL * kMiB;
    const size_t vram_budget = 16ULL * kGiB;
    const size_t static_overhead = 1536ULL * kMiB;
    const size_t repack_scratch = 512ULL * kMiB;
    const size_t micro_chunk = 64ULL * kMiB;

    // 32 GiB host: 27 GiB overflow + 8 GiB headroom = 35 GiB > 32 GiB -> ChunkedUnpinnedStaging.
    const auto low_ram = r9700::plan_hybrid_blocks(
        /*total_blocks=*/80,
        block_bytes,
        vram_budget,
        static_overhead,
        repack_scratch,
        /*available_host_ram_bytes=*/32ULL * kGiB,
        /*desired_ring_slots=*/2,
        micro_chunk);
    CHECK(low_ram.valid);
    CHECK(low_ram.resident_blocks == 26);
    CHECK(low_ram.streamed_blocks == 54);
    CHECK(low_ram.backing_mode == r9700::StreamBackingMode::ChunkedUnpinnedStaging);
    CHECK(!low_ram.hip_graph_compatible);
    CHECK(low_ram.host_pinned_bytes == 2ULL * micro_chunk);

    // 64 GiB host: 27 GiB overflow + 8 GiB headroom = 35 GiB <= 64 GiB -> PinnedContiguousRing.
    const auto high_ram = r9700::plan_hybrid_blocks(
        /*total_blocks=*/80,
        block_bytes,
        vram_budget,
        static_overhead,
        repack_scratch,
        /*available_host_ram_bytes=*/64ULL * kGiB,
        /*desired_ring_slots=*/2,
        micro_chunk);
    CHECK(high_ram.valid);
    CHECK(high_ram.resident_blocks == 26);
    CHECK(high_ram.streamed_blocks == 54);
    CHECK(high_ram.backing_mode == r9700::StreamBackingMode::PinnedContiguousRing);
    CHECK(high_ram.hip_graph_compatible);
    CHECK(high_ram.host_pinned_bytes == 54ULL * block_bytes);

    std::printf("[PASS] test_plan_host_ram_backing_modes\n");
}

void test_streamer_full_resident_dry_run() {
    constexpr uint32_t kTotalBlocks = 8;
    constexpr size_t kRawBytes = 1000; // non-256B aligned -> stride 1024

    const auto plan = r9700::plan_hybrid_blocks(
        kTotalBlocks, kRawBytes, 64ULL * 1024ULL, 0, 0);
    CHECK(plan.valid);
    CHECK(plan.resident_blocks == kTotalBlocks);
    CHECK(plan.ring_slots == 0);
    CHECK(plan.block_stride_bytes == 1024);

    std::vector<std::vector<uint8_t>> payloads;
    std::vector<r9700::BlockPacket> packets;
    payloads.reserve(kTotalBlocks);
    packets.reserve(kTotalBlocks);
    for (uint32_t i = 0; i < kTotalBlocks; ++i) {
        payloads.push_back(make_block_payload(i, kRawBytes));
        r9700::BlockPacket pkt{};
        pkt.block_id = i;
        pkt.byte_size = kRawBytes;
        pkt.host_src = payloads.back().data();
        packets.push_back(pkt);
    }

    r9700::BlockStreamer streamer;
    std::string err;
    CHECK(streamer.init(plan, packets, /*cpu_dry_run=*/true, &err));
    CHECK(streamer.initialized());
    CHECK(streamer.is_dry_run());
    CHECK(streamer.hip_graph_compatible());

    for (uint32_t pass = 0; pass < 3; ++pass) {
        streamer.begin_pass(nullptr);
        for (uint32_t b = 0; b < kTotalBlocks; ++b) {
            CHECK(streamer.is_resident(b));
            CHECK(streamer.active_slot_for(b) == UINT32_MAX);
            void* ptr = streamer.acquire_block(b, nullptr);
            verify_block_bytes(ptr, b, kRawBytes, plan.block_stride_bytes);
            streamer.release_block(b, nullptr);
        }
        streamer.end_pass(nullptr);
    }

    CHECK(streamer.dma_copies() == 0);
    CHECK(streamer.wrap_prefetches() == 0);
    CHECK(streamer.resident_hits() == 3ULL * kTotalBlocks);

    // Release idempotency.
    streamer.release();
    CHECK(!streamer.initialized());
    streamer.release();
    CHECK(!streamer.initialized());

    std::printf("[PASS] test_streamer_full_resident_dry_run\n");
}

void test_streamer_hybrid_pinned_multipass() {
    constexpr uint32_t kTotalBlocks = 12;
    constexpr size_t kRawBytes = 10000; // aligns to 10240 (40 * 256)
    constexpr size_t kStride = 10240;
    // Budget fits 7 blocks (5 resident + 2 ring slots) after overhead + repack_scratch.
    constexpr size_t kOverhead = 4096;
    constexpr size_t kRepack = 2048;
    constexpr size_t kBudget = kOverhead + kRepack + 7ULL * kStride;

    const auto plan = r9700::plan_hybrid_blocks(
        kTotalBlocks,
        kRawBytes,
        kBudget,
        kOverhead,
        kRepack,
        /*available_host_ram_bytes=*/64ULL * kGiB,
        /*desired_ring_slots=*/2);
    CHECK(plan.valid);
    CHECK(plan.block_stride_bytes == kStride);
    CHECK(plan.resident_blocks == 5);
    CHECK(plan.streamed_blocks == 7);
    CHECK(plan.ring_slots == 2);
    CHECK(plan.backing_mode == r9700::StreamBackingMode::PinnedContiguousRing);
    CHECK(plan.hip_graph_compatible);

    // Also attach a temporary file descriptor to exercise posix_fadvise(POSIX_FADV_DONTNEED).
    char tmpl[] = "/tmp/r9700_block_streamer_test_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    (void)::unlink(tmpl);

    std::vector<std::vector<uint8_t>> payloads;
    std::vector<r9700::BlockPacket> packets;
    payloads.reserve(kTotalBlocks);
    packets.reserve(kTotalBlocks);
    for (uint32_t i = 0; i < kTotalBlocks; ++i) {
        payloads.push_back(make_block_payload(i, kRawBytes));
        const ssize_t wr = ::pwrite(fd, payloads.back().data(), kRawBytes, static_cast<off_t>(i * kRawBytes));
        CHECK(wr == static_cast<ssize_t>(kRawBytes));
        r9700::BlockPacket pkt{};
        pkt.block_id = i;
        pkt.byte_size = kRawBytes;
        pkt.host_src = payloads.back().data();
        pkt.fd = fd;
        pkt.file_offset = static_cast<uint64_t>(i) * kRawBytes;
        packets.push_back(pkt);
    }

    r9700::BlockStreamer streamer;
    std::string err;
    CHECK(streamer.init(plan, packets, /*cpu_dry_run=*/true, &err));
    CHECK(streamer.initialized());
    CHECK(streamer.hip_graph_compatible());

    std::vector<void*> resident_ptrs(plan.resident_blocks, nullptr);
    constexpr uint32_t kNumPasses = 4;
    for (uint32_t pass = 1; pass <= kNumPasses; ++pass) {
        streamer.begin_pass(nullptr);
        for (uint32_t b = 0; b < kTotalBlocks; ++b) {
            void* ptr = streamer.acquire_block(b, nullptr);
            verify_block_bytes(ptr, b, kRawBytes, kStride);
            if (b < plan.resident_blocks) {
                CHECK(streamer.is_resident(b));
                if (pass == 1) {
                    resident_ptrs[b] = ptr;
                } else {
                    CHECK(resident_ptrs[b] == ptr);
                }
            } else {
                CHECK(!streamer.is_resident(b));
                const uint32_t slot = streamer.active_slot_for(b);
                CHECK(slot < plan.ring_slots);
            }
            streamer.release_block(b, nullptr);
        }
        streamer.end_pass(nullptr);

        // Verify cross-pass wrap-around already staged block K for the next pass.
        CHECK(streamer.active_slot_for(plan.resident_blocks) != UINT32_MAX);
        CHECK(streamer.resident_hits() == static_cast<uint64_t>(pass) * plan.resident_blocks);
        CHECK(streamer.wrap_prefetches() == static_cast<uint64_t>(pass));
        CHECK(streamer.dma_copies() == static_cast<uint64_t>(pass) * plan.streamed_blocks + 1ULL);
    }

    CHECK(streamer.wrap_prefetches() >= 2);

    // Release idempotency + clean re-init.
    streamer.release();
    streamer.release();
    CHECK(!streamer.initialized());
    CHECK(streamer.init(plan, packets, /*cpu_dry_run=*/true, &err));
    CHECK(streamer.initialized());
    CHECK(streamer.dma_copies() == 0);
    streamer.release();
    (void)::close(fd);

    std::printf("[PASS] test_streamer_hybrid_pinned_multipass (passes=%u, dma=%llu, wraps=%llu)\n",
                kNumPasses,
                static_cast<unsigned long long>(kNumPasses * plan.streamed_blocks + 1ULL),
                static_cast<unsigned long long>(kNumPasses));
}

void test_streamer_hybrid_chunked_staging_multipass() {
    constexpr uint32_t kTotalBlocks = 10;
    constexpr size_t kRawBytes = 13000; // aligns to 13056 (51 * 256)
    constexpr size_t kStride = 13056;
    constexpr size_t kMicroChunk = 4096; // 4 chunks per block: 4096 + 4096 + 4096 + 712
    constexpr size_t kBudget = 6ULL * kStride; // 4 resident + 2 ring slots, 6 streamed

    // Small available_host_ram_bytes (< overflow + 8 GiB) triggers ChunkedUnpinnedStaging.
    const auto plan = r9700::plan_hybrid_blocks(
        kTotalBlocks,
        kRawBytes,
        kBudget,
        /*static_overhead_bytes=*/0,
        /*repack_scratch_bytes=*/0,
        /*available_host_ram_bytes=*/4ULL * kGiB,
        /*desired_ring_slots=*/2,
        /*micro_staging_chunk_bytes=*/kMicroChunk);
    CHECK(plan.valid);
    CHECK(plan.resident_blocks == 4);
    CHECK(plan.streamed_blocks == 6);
    CHECK(plan.ring_slots == 2);
    CHECK(plan.backing_mode == r9700::StreamBackingMode::ChunkedUnpinnedStaging);
    CHECK(!plan.hip_graph_compatible);
    CHECK(plan.host_pinned_bytes == 2ULL * kMicroChunk);

    // Mix memory-backed and fd-backed packets (host_src == nullptr) to test both paths.
    char tmpl[] = "/tmp/r9700_chunked_staging_test_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    (void)::unlink(tmpl);

    std::vector<std::vector<uint8_t>> payloads;
    std::vector<r9700::BlockPacket> packets;
    payloads.reserve(kTotalBlocks);
    packets.reserve(kTotalBlocks);
    for (uint32_t i = 0; i < kTotalBlocks; ++i) {
        payloads.push_back(make_block_payload(i, kRawBytes));
        const ssize_t wr = ::pwrite(fd, payloads.back().data(), kRawBytes, static_cast<off_t>(i * kRawBytes));
        CHECK(wr == static_cast<ssize_t>(kRawBytes));
        r9700::BlockPacket pkt{};
        pkt.block_id = i;
        pkt.byte_size = kRawBytes;
        pkt.host_src = (i % 2 == 0) ? payloads.back().data() : nullptr;
        pkt.fd = fd;
        pkt.file_offset = static_cast<uint64_t>(i) * kRawBytes;
        packets.push_back(pkt);
    }

    r9700::BlockStreamer streamer;
    std::string err;
    CHECK(streamer.init(plan, packets, /*cpu_dry_run=*/true, &err));
    CHECK(streamer.initialized());
    CHECK(!streamer.hip_graph_compatible());

    constexpr uint32_t kNumPasses = 4;
    for (uint32_t pass = 1; pass <= kNumPasses; ++pass) {
        streamer.begin_pass(nullptr);
        for (uint32_t b = 0; b < kTotalBlocks; ++b) {
            void* ptr = streamer.acquire_block(b, nullptr);
            verify_block_bytes(ptr, b, kRawBytes, kStride);
            streamer.release_block(b, nullptr);
        }
        streamer.end_pass(nullptr);
        CHECK(streamer.active_slot_for(plan.resident_blocks) != UINT32_MAX);
        CHECK(streamer.wrap_prefetches() == static_cast<uint64_t>(pass));
        CHECK(streamer.dma_copies() == static_cast<uint64_t>(pass) * plan.streamed_blocks + 1ULL);
    }

    CHECK(streamer.resident_hits() == static_cast<uint64_t>(kNumPasses) * plan.resident_blocks);
    streamer.release();
    streamer.release();
    (void)::close(fd);

    std::printf("[PASS] test_streamer_hybrid_chunked_staging_multipass (passes=%u, dma=%llu, wraps=%llu)\n",
                kNumPasses,
                static_cast<unsigned long long>(kNumPasses * plan.streamed_blocks + 1ULL),
                static_cast<unsigned long long>(kNumPasses));
}

void test_streamer_invalid_init() {
    r9700::BlockStreamer streamer;
    std::string err;

    r9700::HybridBlockPlan bad_plan{};
    bad_plan.valid = false;
    bad_plan.note = "synthetic invalid";
    CHECK(!streamer.init(bad_plan, {}, true, &err));
    CHECK(!err.empty());
    CHECK(!streamer.initialized());

    const auto good_plan = r9700::plan_hybrid_blocks(4, 512, 16ULL * 1024ULL, 0, 0);
    CHECK(good_plan.valid);
    // Packet count mismatch.
    err.clear();
    CHECK(!streamer.init(good_plan, {}, true, &err));
    CHECK(!err.empty());

    // Packet byte_size > block_stride_bytes.
    std::vector<r9700::BlockPacket> oversized(4);
    oversized[0].byte_size = good_plan.block_stride_bytes + 1;
    err.clear();
    CHECK(!streamer.init(good_plan, oversized, true, &err));
    CHECK(!err.empty());

    std::printf("[PASS] test_streamer_invalid_init\n");
}

} // namespace

int main() {
    test_plan_full_resident();
    test_plan_hybrid_desktop_24gb();
    test_plan_insufficient_budget();
    test_plan_host_ram_backing_modes();
    test_streamer_full_resident_dry_run();
    test_streamer_hybrid_pinned_multipass();
    test_streamer_hybrid_chunked_staging_multipass();
    test_streamer_invalid_init();
    std::printf("ALL BlockStreamer CPU tests PASSED\n");
    return 0;
}

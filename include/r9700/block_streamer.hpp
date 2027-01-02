#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

namespace r9700 {

// Model-agnostic hybrid resident + double-buffered ring streamer for constrained VRAM GPUs.
// Keeps prefix blocks [0, K-1] resident in device memory and streams [K, N-1] over PCIe
// through a 2-slot device ring with cross-pass wrap-around prefetch.
enum class StreamBackingMode : uint8_t {
    // Host overflow blocks live in contiguous hipHostMalloc pinned memory.
    // begin_pass/acquire_block/release_block/end_pass emit only async DMA + hipEvent ops
    // and are 100% compatible with HIP Graph stream capture.
    PinnedContiguousRing = 0,

    // Low-host-RAM fallback (e.g. 32 GiB hosts): overflow blocks stay in pageable memory or
    // file-backed mmap and stream via a small 2x64 MiB pinned micro-ring with host staging.
    // Because host staging synchronizes on CPU, HIP Graph capture MUST fall back to Eager.
    ChunkedUnpinnedStaging = 1,
};

struct BlockPacket {
    uint32_t block_id = 0;
    size_t byte_size = 0;
    const void* host_src = nullptr; // optional in-memory source (mmap or heap)
    int fd = -1;                    // optional read-only fd for POSIX_FADV_DONTNEED
    uint64_t file_offset = 0;
};

struct HybridBlockPlan {
    bool valid = false;
    uint32_t total_blocks = 0;
    uint32_t resident_blocks = 0;   // K in [0, total_blocks]
    uint32_t streamed_blocks = 0;   // total_blocks - K
    uint32_t ring_slots = 0;        // 0 when streamed_blocks == 0, else >= 2
    size_t block_stride_bytes = 0;  // 256-byte aligned per-block device stride
    size_t resident_vram_bytes = 0;
    size_t ring_vram_bytes = 0;
    size_t total_vram_bytes = 0;    // resident + ring
    size_t host_pinned_bytes = 0;
    size_t repack_scratch_reserved = 0;
    StreamBackingMode backing_mode = StreamBackingMode::PinnedContiguousRing;
    bool hip_graph_compatible = true;
    std::string note;
};

// Pure CPU planner: computes maximal resident prefix K after deducting static_overhead_bytes
// and repack_scratch_bytes from vram_budget_bytes. All block sizes are 256B-aligned.
HybridBlockPlan plan_hybrid_blocks(uint32_t total_blocks,
                                   size_t block_bytes,
                                   size_t vram_budget_bytes,
                                   size_t static_overhead_bytes,
                                   size_t repack_scratch_bytes,
                                   size_t available_host_ram_bytes = 0,
                                   uint32_t desired_ring_slots = 2,
                                   size_t micro_staging_chunk_bytes = 64ULL << 20);

class BlockStreamer {
public:
    static constexpr size_t kBlockAlignBytes = 256ULL;

    BlockStreamer() = default;
    ~BlockStreamer() { release(); }

    BlockStreamer(const BlockStreamer&) = delete;
    BlockStreamer& operator=(const BlockStreamer&) = delete;

    // Initialize streamer according to `plan` and `packets` (packets.size() == plan.total_blocks).
    // When `cpu_dry_run == true`, simulates all device/pinned allocations and event scheduling
    // in pure host memory without touching /dev/kfd (for offline CPU unit tests).
    bool init(const HybridBlockPlan& plan,
              const std::vector<BlockPacket>& packets,
              bool cpu_dry_run = false,
              std::string* err_out = nullptr);

    // Allocate resident VRAM, streaming ring slots, and pinned host overflow backing
    // without copying raw packets yet so callers can GPU-repack/preswizzle each block
    // directly into resident_block_dev_ptr(i) or slot_dev_ptr(0) -> overflow_block_host_ptr(i).
    bool init_unpopulated(const HybridBlockPlan& plan,
                          std::string* err_out = nullptr);

    void* resident_block_dev_ptr(uint32_t block_idx) const noexcept;
    void* slot_dev_ptr(uint32_t slot) const noexcept;
    void* overflow_block_host_ptr(uint32_t block_idx) const noexcept;

    // Begin a full forward pass over blocks [0, total_blocks - 1].
    // Pre-enqueues block K into slot 0 on the first pass; subsequent passes rely on
    // cross-pass wrap-around already prefetched at the end of the previous pass.
    void begin_pass(hipStream_t compute_stream);

    // Returns device (or dry-run virtual) base pointer for `block_idx`.
    // For streamed blocks (>= K), makes `compute_stream` wait for the slot's DMA completion
    // event and asynchronously prefetches the next streamed block (wrapping N-1 -> K).
    void* acquire_block(uint32_t block_idx, hipStream_t compute_stream);

    // Marks `block_idx` consumption complete on `compute_stream` so its ring slot can be
    // reused by future prefetches.
    void release_block(uint32_t block_idx, hipStream_t compute_stream);

    void end_pass(hipStream_t compute_stream);

    // Unconditionally synchronizes dma_stream_ before releasing events, streams, and memory.
    void release();

    bool initialized() const noexcept { return initialized_; }
    bool is_dry_run() const noexcept { return dry_run_; }
    bool hip_graph_compatible() const noexcept { return plan_.hip_graph_compatible; }
    bool is_resident(uint32_t block_idx) const noexcept {
        return block_idx < plan_.resident_blocks;
    }
    const HybridBlockPlan& plan() const noexcept { return plan_; }

    // Diagnostic telemetry for verification & CPU tests.
    uint64_t dma_copies() const noexcept { return dma_copies_; }
    uint64_t wrap_prefetches() const noexcept { return wrap_prefetches_; }
    uint64_t resident_hits() const noexcept { return resident_hits_; }
    uint32_t active_slot_for(uint32_t block_idx) const noexcept;

private:
    void enqueue_prefetch(uint32_t block_idx, uint32_t slot, bool is_wrap);
    void advise_dontneed_packet(const BlockPacket& pkt);

    HybridBlockPlan plan_{};
    std::vector<BlockPacket> packets_;
    bool initialized_ = false;
    bool dry_run_ = false;
    bool pass_primed_ = false;
    uint32_t next_slot_ = 0;

    // Device (or dry-run host) storage
    void* d_resident_ = nullptr;
    std::vector<void*> d_slots_;
    void* h_pinned_overflow_ = nullptr;
    void* h_micro_ring_[2] = {nullptr, nullptr};
    size_t micro_chunk_bytes_ = 64ULL << 20;

    // HIP synchronization primitives (null in cpu_dry_run mode)
    hipStream_t dma_stream_ = nullptr;
    std::vector<hipEvent_t> slot_ready_ev_;
    std::vector<hipEvent_t> slot_free_ev_;
    std::vector<int32_t> slot_loaded_block_;
    std::vector<bool> slot_free_recorded_;

    // Counters
    uint64_t dma_copies_ = 0;
    uint64_t wrap_prefetches_ = 0;
    uint64_t resident_hits_ = 0;
};

} // namespace r9700

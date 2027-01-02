#include "r9700/block_streamer.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace r9700 {

namespace {

constexpr size_t kHostRamSafetyMarginBytes = 8ULL << 30; // 8 GiB OS/runtime headroom
constexpr size_t kDefaultMicroChunkBytes = 64ULL << 20;  // 64 MiB

inline bool align_up_checked(size_t value, size_t alignment, size_t* out) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return false;
    }
    if (value > std::numeric_limits<size_t>::max() - (alignment - 1)) {
        return false;
    }
    *out = (value + (alignment - 1)) & ~(alignment - 1);
    return true;
}

inline bool hip_check(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) {
        return true;
    }
    if (err) {
        *err = std::string(what) + ": " + hipGetErrorString(st);
    }
    return false;
}

inline bool alloc_host_aligned(void** out, size_t alignment, size_t bytes, std::string* err) {
    *out = nullptr;
    const size_t alloc_bytes = std::max<size_t>(bytes, alignment);
    void* ptr = nullptr;
    const int rc = ::posix_memalign(&ptr, alignment, alloc_bytes);
    if (rc != 0 || ptr == nullptr) {
        if (err) {
            *err = std::string("posix_memalign failed: ") + std::strerror(rc);
        }
        return false;
    }
    *out = ptr;
    return true;
}

bool read_packet_range(const BlockPacket& pkt,
                       size_t offset,
                       void* dst,
                       size_t len,
                       std::string* err) {
    if (len == 0) {
        return true;
    }
    if (offset > pkt.byte_size || len > pkt.byte_size - offset) {
        if (err) {
            *err = "read_packet_range out of bounds for block " + std::to_string(pkt.block_id);
        }
        return false;
    }
    if (pkt.host_src != nullptr) {
        std::memcpy(dst, static_cast<const uint8_t*>(pkt.host_src) + offset, len);
        return true;
    }
    if (pkt.fd >= 0) {
        uint8_t* out_bytes = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const off_t file_off = static_cast<off_t>(pkt.file_offset + offset + done);
            const ssize_t n = ::pread(pkt.fd, out_bytes + done, len - done, file_off);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (err) {
                    *err = std::string("pread failed: ") + std::strerror(errno);
                }
                return false;
            }
            if (n == 0) {
                if (err) {
                    *err = "unexpected EOF in pread for block " + std::to_string(pkt.block_id);
                }
                return false;
            }
            done += static_cast<size_t>(n);
        }
        return true;
    }
    std::memset(dst, 0, len);
    return true;
}

} // namespace

HybridBlockPlan plan_hybrid_blocks(uint32_t total_blocks,
                                   size_t block_bytes,
                                   size_t vram_budget_bytes,
                                   size_t static_overhead_bytes,
                                   size_t repack_scratch_bytes,
                                   size_t available_host_ram_bytes,
                                   uint32_t desired_ring_slots,
                                   size_t micro_staging_chunk_bytes) {
    HybridBlockPlan plan{};
    plan.total_blocks = total_blocks;
    plan.repack_scratch_reserved = repack_scratch_bytes;

    if (total_blocks == 0 || block_bytes == 0) {
        plan.valid = false;
        plan.note = "invalid input: total_blocks and block_bytes must be non-zero";
        return plan;
    }

    size_t stride = 0;
    if (!align_up_checked(block_bytes, BlockStreamer::kBlockAlignBytes, &stride) || stride == 0) {
        plan.valid = false;
        plan.note = "block_bytes overflow during 256B alignment";
        return plan;
    }
    plan.block_stride_bytes = stride;

    if (static_overhead_bytes > std::numeric_limits<size_t>::max() - repack_scratch_bytes) {
        plan.valid = false;
        plan.note = "static_overhead_bytes + repack_scratch_bytes overflow";
        return plan;
    }
    const size_t reserved_overhead = static_overhead_bytes + repack_scratch_bytes;
    if (vram_budget_bytes <= reserved_overhead) {
        plan.valid = false;
        plan.note = "vram_budget_bytes exhausted by static_overhead + repack_scratch";
        return plan;
    }

    const size_t avail_block_vram = vram_budget_bytes - reserved_overhead;
    const size_t max_blocks_fit = avail_block_vram / stride;

    // Full-resident fast path: all blocks fit in VRAM with zero streaming ring overhead.
    if (max_blocks_fit >= static_cast<size_t>(total_blocks)) {
        plan.valid = true;
        plan.resident_blocks = total_blocks;
        plan.streamed_blocks = 0;
        plan.ring_slots = 0;
        plan.resident_vram_bytes = static_cast<size_t>(total_blocks) * stride;
        plan.ring_vram_bytes = 0;
        plan.total_vram_bytes = plan.resident_vram_bytes;
        plan.host_pinned_bytes = 0;
        plan.backing_mode = StreamBackingMode::PinnedContiguousRing;
        plan.hip_graph_compatible = true;
        plan.note = "all blocks resident in VRAM; streaming ring disabled";
        return plan;
    }

    // Hybrid resident + streaming ring path.
    const uint32_t slots = std::max<uint32_t>(desired_ring_slots, 2u);
    if (max_blocks_fit < static_cast<size_t>(slots)) {
        plan.valid = false;
        plan.note = "remaining VRAM cannot fit minimum streaming ring slots after overhead + repack_scratch";
        return plan;
    }

    const size_t ring_vram = static_cast<size_t>(slots) * stride;
    const size_t avail_resident_vram = avail_block_vram - ring_vram;
    const uint32_t resident_k = static_cast<uint32_t>(avail_resident_vram / stride);
    const uint32_t streamed_n = total_blocks - resident_k;

    if (static_cast<size_t>(streamed_n) > std::numeric_limits<size_t>::max() / stride) {
        plan.valid = false;
        plan.note = "streamed overflow bytes exceed addressable range";
        return plan;
    }
    const size_t overflow_bytes = static_cast<size_t>(streamed_n) * stride;

    plan.valid = true;
    plan.resident_blocks = resident_k;
    plan.streamed_blocks = streamed_n;
    plan.ring_slots = slots;
    plan.resident_vram_bytes = static_cast<size_t>(resident_k) * stride;
    plan.ring_vram_bytes = ring_vram;
    plan.total_vram_bytes = plan.resident_vram_bytes + plan.ring_vram_bytes;

    bool use_chunked_staging = false;
    if (available_host_ram_bytes > 0) {
        if (overflow_bytes > available_host_ram_bytes ||
            (available_host_ram_bytes - overflow_bytes) < kHostRamSafetyMarginBytes) {
            use_chunked_staging = true;
        }
    }

    if (use_chunked_staging) {
        size_t chunk_bytes = kDefaultMicroChunkBytes;
        if (micro_staging_chunk_bytes > 0) {
            if (!align_up_checked(micro_staging_chunk_bytes, BlockStreamer::kBlockAlignBytes, &chunk_bytes)) {
                plan.valid = false;
                plan.note = "micro_staging_chunk_bytes overflow during 256B alignment";
                return plan;
            }
        }
        if (chunk_bytes > std::numeric_limits<size_t>::max() / 2) {
            plan.valid = false;
            plan.note = "2x micro_staging_chunk_bytes overflow";
            return plan;
        }
        plan.backing_mode = StreamBackingMode::ChunkedUnpinnedStaging;
        plan.host_pinned_bytes = 2ULL * chunk_bytes;
        plan.hip_graph_compatible = false;
        plan.note = "hybrid resident+ring with ChunkedUnpinnedStaging (low host RAM fallback, Eager only)";
    } else {
        plan.backing_mode = StreamBackingMode::PinnedContiguousRing;
        plan.host_pinned_bytes = overflow_bytes;
        plan.hip_graph_compatible = true;
        plan.note = "hybrid resident+ring with PinnedContiguousRing (HIP Graph compatible)";
    }

    return plan;
}

void BlockStreamer::advise_dontneed_packet(const BlockPacket& pkt) {
    if (pkt.fd >= 0 && pkt.byte_size > 0) {
        (void)::posix_fadvise(
            pkt.fd,
            static_cast<off_t>(pkt.file_offset),
            static_cast<off_t>(pkt.byte_size),
            POSIX_FADV_DONTNEED);
    }
}

bool BlockStreamer::init(const HybridBlockPlan& plan,
                         const std::vector<BlockPacket>& packets,
                         bool cpu_dry_run,
                         std::string* err_out) {
    release();

    if (!plan.valid) {
        if (err_out) {
            *err_out = "cannot initialize BlockStreamer with invalid HybridBlockPlan: " + plan.note;
        }
        return false;
    }
    if (plan.total_blocks == 0 || plan.block_stride_bytes == 0 ||
        (plan.block_stride_bytes % kBlockAlignBytes) != 0) {
        if (err_out) {
            *err_out = "invalid block geometry or unaligned block_stride_bytes in HybridBlockPlan";
        }
        return false;
    }
    if (plan.resident_blocks + plan.streamed_blocks != plan.total_blocks) {
        if (err_out) {
            *err_out = "resident_blocks + streamed_blocks != total_blocks";
        }
        return false;
    }
    if (plan.streamed_blocks > 0 && plan.ring_slots < 2) {
        if (err_out) {
            *err_out = "ring_slots must be >= 2 when streamed_blocks > 0";
        }
        return false;
    }
    if (packets.size() != static_cast<size_t>(plan.total_blocks)) {
        if (err_out) {
            *err_out = "packets.size() does not match plan.total_blocks";
        }
        return false;
    }
    for (size_t i = 0; i < packets.size(); ++i) {
        if (packets[i].byte_size > plan.block_stride_bytes) {
            if (err_out) {
                *err_out = "packet " + std::to_string(i) + " byte_size exceeds block_stride_bytes";
            }
            return false;
        }
    }

    plan_ = plan;
    packets_ = packets;
    dry_run_ = cpu_dry_run;
    pass_primed_ = false;
    next_slot_ = 0;
    dma_copies_ = 0;
    wrap_prefetches_ = 0;
    resident_hits_ = 0;

    if (plan_.backing_mode == StreamBackingMode::ChunkedUnpinnedStaging && plan_.host_pinned_bytes >= 2) {
        micro_chunk_bytes_ = plan_.host_pinned_bytes / 2;
    } else {
        micro_chunk_bytes_ = kDefaultMicroChunkBytes;
    }
    if (micro_chunk_bytes_ == 0) {
        micro_chunk_bytes_ = kDefaultMicroChunkBytes;
    }

    const size_t stride = plan_.block_stride_bytes;

    // 1. Allocate and populate resident prefix blocks [0, K-1].
    if (plan_.resident_blocks > 0) {
        const size_t res_bytes = static_cast<size_t>(plan_.resident_blocks) * stride;
        if (dry_run_) {
            if (!alloc_host_aligned(&d_resident_, kBlockAlignBytes, res_bytes, err_out)) {
                release();
                return false;
            }
            for (uint32_t i = 0; i < plan_.resident_blocks; ++i) {
                uint8_t* dst = static_cast<uint8_t*>(d_resident_) + static_cast<size_t>(i) * stride;
                const BlockPacket& pkt = packets_[i];
                if (!read_packet_range(pkt, 0, dst, pkt.byte_size, err_out)) {
                    release();
                    return false;
                }
                if (pkt.byte_size < stride) {
                    std::memset(dst + pkt.byte_size, 0, stride - pkt.byte_size);
                }
                advise_dontneed_packet(pkt);
            }
        } else {
            if (!hip_check(hipMalloc(&d_resident_, res_bytes), "hipMalloc(d_resident_)", err_out)) {
                release();
                return false;
            }
            std::vector<uint8_t> fd_stage;
            for (uint32_t i = 0; i < plan_.resident_blocks; ++i) {
                uint8_t* dst = static_cast<uint8_t*>(d_resident_) + static_cast<size_t>(i) * stride;
                const BlockPacket& pkt = packets_[i];
                if (pkt.byte_size > 0) {
                    if (pkt.host_src != nullptr) {
                        if (!hip_check(hipMemcpy(dst, pkt.host_src, pkt.byte_size, hipMemcpyHostToDevice),
                                       "hipMemcpy(resident)", err_out)) {
                            release();
                            return false;
                        }
                    } else if (pkt.fd >= 0) {
                        if (fd_stage.size() < pkt.byte_size) {
                            fd_stage.resize(pkt.byte_size);
                        }
                        if (!read_packet_range(pkt, 0, fd_stage.data(), pkt.byte_size, err_out)) {
                            release();
                            return false;
                        }
                        if (!hip_check(hipMemcpy(dst, fd_stage.data(), pkt.byte_size, hipMemcpyHostToDevice),
                                       "hipMemcpy(resident_fd)", err_out)) {
                            release();
                            return false;
                        }
                    } else {
                        if (!hip_check(hipMemset(dst, 0, pkt.byte_size), "hipMemset(resident_zero)", err_out)) {
                            release();
                            return false;
                        }
                    }
                }
                if (pkt.byte_size < stride) {
                    if (!hip_check(hipMemset(dst + pkt.byte_size, 0, stride - pkt.byte_size),
                                   "hipMemset(resident_tail)", err_out)) {
                        release();
                        return false;
                    }
                }
                advise_dontneed_packet(pkt);
            }
        }
    }

    // 2. Allocate streaming ring slots, host backing, and HIP sync primitives.
    if (plan_.streamed_blocks > 0) {
        d_slots_.assign(plan_.ring_slots, nullptr);
        slot_loaded_block_.assign(plan_.ring_slots, -1);
        slot_free_recorded_.assign(plan_.ring_slots, false);

        for (uint32_t s = 0; s < plan_.ring_slots; ++s) {
            if (dry_run_) {
                if (!alloc_host_aligned(&d_slots_[s], kBlockAlignBytes, stride, err_out)) {
                    release();
                    return false;
                }
                std::memset(d_slots_[s], 0, stride);
            } else {
                if (!hip_check(hipMalloc(&d_slots_[s], stride), "hipMalloc(d_slots_)", err_out)) {
                    release();
                    return false;
                }
            }
        }

        if (plan_.backing_mode == StreamBackingMode::PinnedContiguousRing) {
            const size_t overflow_bytes = static_cast<size_t>(plan_.streamed_blocks) * stride;
            if (dry_run_) {
                if (!alloc_host_aligned(&h_pinned_overflow_, kBlockAlignBytes, overflow_bytes, err_out)) {
                    release();
                    return false;
                }
            } else {
                if (!hip_check(hipHostMalloc(&h_pinned_overflow_, overflow_bytes, hipHostMallocDefault),
                               "hipHostMalloc(h_pinned_overflow_)", err_out)) {
                    release();
                    return false;
                }
            }
            for (uint32_t j = 0; j < plan_.streamed_blocks; ++j) {
                const uint32_t block_idx = plan_.resident_blocks + j;
                const BlockPacket& pkt = packets_[block_idx];
                uint8_t* dst = static_cast<uint8_t*>(h_pinned_overflow_) + static_cast<size_t>(j) * stride;
                if (!read_packet_range(pkt, 0, dst, pkt.byte_size, err_out)) {
                    release();
                    return false;
                }
                if (pkt.byte_size < stride) {
                    std::memset(dst + pkt.byte_size, 0, stride - pkt.byte_size);
                }
                advise_dontneed_packet(pkt);
            }
        } else {
            for (int i = 0; i < 2; ++i) {
                if (dry_run_) {
                    if (!alloc_host_aligned(&h_micro_ring_[i], kBlockAlignBytes, micro_chunk_bytes_, err_out)) {
                        release();
                        return false;
                    }
                } else {
                    if (!hip_check(hipHostMalloc(&h_micro_ring_[i], micro_chunk_bytes_, hipHostMallocDefault),
                                   "hipHostMalloc(h_micro_ring_)", err_out)) {
                        release();
                        return false;
                    }
                }
            }
        }

        if (!dry_run_) {
            if (!hip_check(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking),
                           "hipStreamCreateWithFlags(dma_stream_)", err_out)) {
                release();
                return false;
            }
            slot_ready_ev_.assign(plan_.ring_slots, nullptr);
            slot_free_ev_.assign(plan_.ring_slots, nullptr);
            for (uint32_t s = 0; s < plan_.ring_slots; ++s) {
                if (!hip_check(hipEventCreateWithFlags(&slot_ready_ev_[s], hipEventDisableTiming),
                               "hipEventCreateWithFlags(slot_ready_ev_)", err_out) ||
                    !hip_check(hipEventCreateWithFlags(&slot_free_ev_[s], hipEventDisableTiming),
                               "hipEventCreateWithFlags(slot_free_ev_)", err_out)) {
                    release();
                    return false;
                }
            }
        }
    }

    initialized_ = true;
    return true;
}

bool BlockStreamer::init_unpopulated(const HybridBlockPlan& plan,
                                     std::string* err_out) {
    release();

    if (!plan.valid || plan.total_blocks == 0 || plan.block_stride_bytes == 0 ||
        (plan.block_stride_bytes % kBlockAlignBytes) != 0 ||
        plan.resident_blocks + plan.streamed_blocks != plan.total_blocks ||
        (plan.streamed_blocks > 0 && plan.ring_slots < 2)) {
        if (err_out) {
            *err_out = "cannot initialize unpopulated BlockStreamer with invalid HybridBlockPlan: " + plan.note;
        }
        return false;
    }

    plan_ = plan;
    // Unpopulated GPU-repacked streaming uses PinnedContiguousRing directly.
    plan_.backing_mode = StreamBackingMode::PinnedContiguousRing;
    packets_.assign(plan_.total_blocks, BlockPacket{});
    for (uint32_t i = 0; i < plan_.total_blocks; ++i) {
        packets_[i].block_id = i;
        packets_[i].byte_size = plan_.block_stride_bytes;
    }
    dry_run_ = false;
    pass_primed_ = false;
    next_slot_ = 0;
    dma_copies_ = 0;
    wrap_prefetches_ = 0;
    resident_hits_ = 0;

    const size_t stride = plan_.block_stride_bytes;

    if (plan_.resident_blocks > 0) {
        const size_t res_bytes = static_cast<size_t>(plan_.resident_blocks) * stride;
        if (!hip_check(hipMalloc(&d_resident_, res_bytes), "hipMalloc(d_resident_)", err_out)) {
            release();
            return false;
        }
    }

    if (plan_.streamed_blocks > 0) {
        d_slots_.assign(plan_.ring_slots, nullptr);
        slot_loaded_block_.assign(plan_.ring_slots, -1);
        slot_free_recorded_.assign(plan_.ring_slots, false);

        for (uint32_t s = 0; s < plan_.ring_slots; ++s) {
            if (!hip_check(hipMalloc(&d_slots_[s], stride), "hipMalloc(d_slots_)", err_out)) {
                release();
                return false;
            }
        }

        const size_t overflow_bytes = static_cast<size_t>(plan_.streamed_blocks) * stride;
        if (!hip_check(hipHostMalloc(&h_pinned_overflow_, overflow_bytes, hipHostMallocDefault),
                       "hipHostMalloc(h_pinned_overflow_)", err_out)) {
            release();
            return false;
        }

        if (!hip_check(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking),
                       "hipStreamCreateWithFlags(dma_stream_)", err_out)) {
            release();
            return false;
        }
        slot_ready_ev_.assign(plan_.ring_slots, nullptr);
        slot_free_ev_.assign(plan_.ring_slots, nullptr);
        for (uint32_t s = 0; s < plan_.ring_slots; ++s) {
            if (!hip_check(hipEventCreateWithFlags(&slot_ready_ev_[s], hipEventDisableTiming),
                           "hipEventCreateWithFlags(slot_ready_ev_)", err_out) ||
                !hip_check(hipEventCreateWithFlags(&slot_free_ev_[s], hipEventDisableTiming),
                           "hipEventCreateWithFlags(slot_free_ev_)", err_out)) {
                release();
                return false;
            }
        }
    }

    initialized_ = true;
    return true;
}

void* BlockStreamer::resident_block_dev_ptr(uint32_t block_idx) const noexcept {
    if (!initialized_ || d_resident_ == nullptr || block_idx >= plan_.resident_blocks) {
        return nullptr;
    }
    return static_cast<uint8_t*>(d_resident_) + static_cast<size_t>(block_idx) * plan_.block_stride_bytes;
}

void* BlockStreamer::slot_dev_ptr(uint32_t slot) const noexcept {
    if (!initialized_ || slot >= d_slots_.size()) {
        return nullptr;
    }
    return d_slots_[slot];
}

void* BlockStreamer::overflow_block_host_ptr(uint32_t block_idx) const noexcept {
    if (!initialized_ || h_pinned_overflow_ == nullptr ||
        block_idx < plan_.resident_blocks || block_idx >= plan_.total_blocks) {
        return nullptr;
    }
    const uint32_t j = block_idx - plan_.resident_blocks;
    return static_cast<uint8_t*>(h_pinned_overflow_) + static_cast<size_t>(j) * plan_.block_stride_bytes;
}

void BlockStreamer::enqueue_prefetch(uint32_t block_idx, uint32_t slot, bool is_wrap) {
    if (block_idx < plan_.resident_blocks || block_idx >= plan_.total_blocks ||
        slot >= d_slots_.size()) {
        return;
    }

    const uint32_t overflow_idx = block_idx - plan_.resident_blocks;
    const BlockPacket& pkt = packets_[block_idx];
    const size_t stride = plan_.block_stride_bytes;

    if (plan_.backing_mode == StreamBackingMode::PinnedContiguousRing) {
        const uint8_t* src =
            static_cast<const uint8_t*>(h_pinned_overflow_) + static_cast<size_t>(overflow_idx) * stride;
        if (dry_run_) {
            std::memcpy(d_slots_[slot], src, stride);
        } else {
            if (slot_free_recorded_[slot]) {
                (void)hipStreamWaitEvent(dma_stream_, slot_free_ev_[slot], 0);
            }
            (void)hipMemcpyAsync(d_slots_[slot], src, stride, hipMemcpyHostToDevice, dma_stream_);
            (void)hipEventRecord(slot_ready_ev_[slot], dma_stream_);
        }
    } else {
        const size_t copy_bytes = pkt.byte_size;
        if (dry_run_) {
            size_t offset = 0;
            uint32_t chunk_idx = 0;
            while (offset < copy_bytes) {
                const size_t len = std::min(micro_chunk_bytes_, copy_bytes - offset);
                const int ping = static_cast<int>(chunk_idx & 1u);
                (void)read_packet_range(pkt, offset, h_micro_ring_[ping], len, nullptr);
                std::memcpy(static_cast<uint8_t*>(d_slots_[slot]) + offset, h_micro_ring_[ping], len);
                offset += len;
                ++chunk_idx;
            }
            if (copy_bytes < stride) {
                std::memset(static_cast<uint8_t*>(d_slots_[slot]) + copy_bytes, 0, stride - copy_bytes);
            }
        } else {
            if (slot_free_recorded_[slot]) {
                (void)hipStreamWaitEvent(dma_stream_, slot_free_ev_[slot], 0);
            }
            hipEvent_t micro_ev[2] = {nullptr, nullptr};
            (void)hipEventCreateWithFlags(&micro_ev[0], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&micro_ev[1], hipEventDisableTiming);

            size_t offset = 0;
            uint32_t chunk_idx = 0;
            while (offset < copy_bytes) {
                const size_t len = std::min(micro_chunk_bytes_, copy_bytes - offset);
                const int ping = static_cast<int>(chunk_idx & 1u);
                if (chunk_idx >= 2u && micro_ev[ping] != nullptr) {
                    (void)hipEventSynchronize(micro_ev[ping]);
                }
                (void)read_packet_range(pkt, offset, h_micro_ring_[ping], len, nullptr);
                (void)hipMemcpyAsync(static_cast<uint8_t*>(d_slots_[slot]) + offset,
                                     h_micro_ring_[ping],
                                     len,
                                     hipMemcpyHostToDevice,
                                     dma_stream_);
                if (micro_ev[ping] != nullptr) {
                    (void)hipEventRecord(micro_ev[ping], dma_stream_);
                }
                offset += len;
                ++chunk_idx;
            }
            if (copy_bytes < stride) {
                (void)hipMemsetAsync(static_cast<uint8_t*>(d_slots_[slot]) + copy_bytes,
                                     0,
                                     stride - copy_bytes,
                                     dma_stream_);
            }
            (void)hipEventRecord(slot_ready_ev_[slot], dma_stream_);
            (void)hipStreamSynchronize(dma_stream_);
            for (int i = 0; i < 2; ++i) {
                if (micro_ev[i] != nullptr) {
                    (void)hipEventDestroy(micro_ev[i]);
                }
            }
        }
    }

    slot_loaded_block_[slot] = static_cast<int32_t>(block_idx);
    slot_free_recorded_[slot] = false;
    ++dma_copies_;
    if (is_wrap) {
        ++wrap_prefetches_;
    }
}

void BlockStreamer::begin_pass(hipStream_t compute_stream) {
    (void)compute_stream;
    if (!initialized_ || plan_.streamed_blocks == 0) {
        return;
    }
    const uint32_t first_streamed = plan_.resident_blocks;
    if (!pass_primed_ || active_slot_for(first_streamed) == UINT32_MAX) {
        const uint32_t slot = next_slot_;
        enqueue_prefetch(first_streamed, slot, /*is_wrap=*/false);
        next_slot_ = (slot + 1u) % plan_.ring_slots;
        pass_primed_ = true;
    }
}

void* BlockStreamer::acquire_block(uint32_t block_idx, hipStream_t compute_stream) {
    if (!initialized_ || block_idx >= plan_.total_blocks) {
        return nullptr;
    }
    if (block_idx < plan_.resident_blocks) {
        ++resident_hits_;
        return static_cast<uint8_t*>(d_resident_) + static_cast<size_t>(block_idx) * plan_.block_stride_bytes;
    }

    uint32_t slot = active_slot_for(block_idx);
    if (slot == UINT32_MAX) {
        slot = next_slot_;
        enqueue_prefetch(block_idx, slot, /*is_wrap=*/false);
        next_slot_ = (slot + 1u) % plan_.ring_slots;
        pass_primed_ = true;
    }

    if (!dry_run_) {
        (void)hipStreamWaitEvent(compute_stream, slot_ready_ev_[slot], 0);
    }

    // Asynchronous lookahead prefetch for the next streamed block, wrapping (N-1) -> K.
    const bool is_last_streamed = (block_idx + 1u == plan_.total_blocks);
    const uint32_t next_block = is_last_streamed ? plan_.resident_blocks : (block_idx + 1u);
    if (next_block != block_idx && active_slot_for(next_block) == UINT32_MAX) {
        uint32_t prefetch_slot = next_slot_;
        if (prefetch_slot == slot) {
            prefetch_slot = (slot + 1u) % plan_.ring_slots;
        }
        enqueue_prefetch(next_block, prefetch_slot, is_last_streamed);
        next_slot_ = (prefetch_slot + 1u) % plan_.ring_slots;
    }

    return d_slots_[slot];
}

void BlockStreamer::release_block(uint32_t block_idx, hipStream_t compute_stream) {
    if (!initialized_ || block_idx < plan_.resident_blocks || block_idx >= plan_.total_blocks) {
        return;
    }
    const uint32_t slot = active_slot_for(block_idx);
    if (slot == UINT32_MAX) {
        return;
    }
    if (!dry_run_) {
        (void)hipEventRecord(slot_free_ev_[slot], compute_stream);
    }
    slot_free_recorded_[slot] = true;
}

void BlockStreamer::end_pass(hipStream_t compute_stream) {
    (void)compute_stream;
}

uint32_t BlockStreamer::active_slot_for(uint32_t block_idx) const noexcept {
    if (!initialized_ || block_idx < plan_.resident_blocks || block_idx >= plan_.total_blocks) {
        return UINT32_MAX;
    }
    const int32_t target = static_cast<int32_t>(block_idx);
    for (uint32_t s = 0; s < static_cast<uint32_t>(slot_loaded_block_.size()); ++s) {
        if (slot_loaded_block_[s] == target) {
            return s;
        }
    }
    return UINT32_MAX;
}

void BlockStreamer::release() {
    if (!dry_run_ && dma_stream_ != nullptr) {
        (void)hipStreamSynchronize(dma_stream_);
    }

    if (!dry_run_) {
        for (hipEvent_t& ev : slot_ready_ev_) {
            if (ev != nullptr) {
                (void)hipEventDestroy(ev);
                ev = nullptr;
            }
        }
        for (hipEvent_t& ev : slot_free_ev_) {
            if (ev != nullptr) {
                (void)hipEventDestroy(ev);
                ev = nullptr;
            }
        }
        if (dma_stream_ != nullptr) {
            (void)hipStreamDestroy(dma_stream_);
            dma_stream_ = nullptr;
        }
        for (void*& slot_ptr : d_slots_) {
            if (slot_ptr != nullptr) {
                (void)hipFree(slot_ptr);
                slot_ptr = nullptr;
            }
        }
        if (d_resident_ != nullptr) {
            (void)hipFree(d_resident_);
            d_resident_ = nullptr;
        }
        if (h_pinned_overflow_ != nullptr) {
            (void)hipHostFree(h_pinned_overflow_);
            h_pinned_overflow_ = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (h_micro_ring_[i] != nullptr) {
                (void)hipHostFree(h_micro_ring_[i]);
                h_micro_ring_[i] = nullptr;
            }
        }
    } else {
        for (void*& slot_ptr : d_slots_) {
            if (slot_ptr != nullptr) {
                std::free(slot_ptr);
                slot_ptr = nullptr;
            }
        }
        if (d_resident_ != nullptr) {
            std::free(d_resident_);
            d_resident_ = nullptr;
        }
        if (h_pinned_overflow_ != nullptr) {
            std::free(h_pinned_overflow_);
            h_pinned_overflow_ = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (h_micro_ring_[i] != nullptr) {
                std::free(h_micro_ring_[i]);
                h_micro_ring_[i] = nullptr;
            }
        }
    }

    slot_ready_ev_.clear();
    slot_free_ev_.clear();
    d_slots_.clear();
    slot_loaded_block_.clear();
    slot_free_recorded_.clear();
    packets_.clear();

    plan_ = HybridBlockPlan{};
    initialized_ = false;
    dry_run_ = false;
    pass_primed_ = false;
    next_slot_ = 0;
    micro_chunk_bytes_ = kDefaultMicroChunkBytes;
    dma_copies_ = 0;
    wrap_prefetches_ = 0;
    resident_hits_ = 0;
}

} // namespace r9700

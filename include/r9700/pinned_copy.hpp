#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <hip/hip_runtime.h>

namespace r9700 {

// Reusable RAII pinned host staging buffer (default 32 MiB) to avoid ROCm/KFD
// retaining ~38 MiB of internal staging/PTE memory when hipMemcpyAsync is
// invoked directly on unpinned mmap / pageable host buffers.
// Note: h2d() and d2h() synchronize `stream` per chunk and must not be called
// while `stream` is capturing a HIP Graph.
class PinnedStagingBuffer {
public:
    static constexpr size_t kDefaultChunkBytes = 32ULL << 20; // 32 MiB

    PinnedStagingBuffer() = default;
    ~PinnedStagingBuffer() { release(); }

    PinnedStagingBuffer(const PinnedStagingBuffer&) = delete;
    PinnedStagingBuffer& operator=(const PinnedStagingBuffer&) = delete;

    bool init(size_t chunk_bytes = kDefaultChunkBytes) {
        if (ptr_ && cap_ >= chunk_bytes) {
            return true;
        }
        release();
        const size_t alloc_bytes = std::max<size_t>(chunk_bytes, 4096ULL);
        if (hipHostMalloc(&ptr_, alloc_bytes, hipHostMallocDefault) != hipSuccess || !ptr_) {
            ptr_ = nullptr;
            cap_ = 0;
            return false;
        }
        cap_ = alloc_bytes;
        return true;
    }

    void release() {
        if (ptr_) {
            (void)hipHostFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    bool h2d(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
        if (nbytes == 0) {
            return true;
        }
        if (!dst_dev || !src_host) {
            return false;
        }
        if (!ptr_ && !init(std::min<size_t>(kDefaultChunkBytes, std::max<size_t>(nbytes, 64ULL << 10)))) {
            return false;
        }
        const auto* s = static_cast<const uint8_t*>(src_host);
        auto* d = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < nbytes; off += cap_) {
            const size_t chunk = std::min(cap_, nbytes - off);
            std::memcpy(ptr_, s + off, chunk);
            if (hipMemcpyAsync(d + off, ptr_, chunk, hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
        }
        return true;
    }

    bool d2h(void* dst_host, const void* src_dev, size_t nbytes, hipStream_t stream) {
        if (nbytes == 0) {
            return true;
        }
        if (!dst_host || !src_dev) {
            return false;
        }
        if (!ptr_ && !init(std::min<size_t>(kDefaultChunkBytes, std::max<size_t>(nbytes, 64ULL << 10)))) {
            return false;
        }
        auto* d = static_cast<uint8_t*>(dst_host);
        const auto* s = static_cast<const uint8_t*>(src_dev);
        for (size_t off = 0; off < nbytes; off += cap_) {
            const size_t chunk = std::min(cap_, nbytes - off);
            if (hipMemcpyAsync(ptr_, s + off, chunk, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                return false;
            }
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            std::memcpy(d + off, ptr_, chunk);
        }
        return true;
    }

    void* data() const { return ptr_; }
    size_t capacity() const { return cap_; }

private:
    void* ptr_ = nullptr;
    size_t cap_ = 0;
};

inline bool pinned_h2d_once(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
    PinnedStagingBuffer stage;
    return stage.h2d(dst_dev, src_host, nbytes, stream);
}

inline bool pinned_d2h_once(void* dst_host, const void* src_dev, size_t nbytes, hipStream_t stream) {
    PinnedStagingBuffer stage;
    return stage.d2h(dst_host, src_dev, nbytes, stream);
}

// Double-buffered pinned staging ring (default 2 x 32 MiB) using event synchronization
// per slot so CPU memcpy into slot (s ^ 1) overlaps PCIe Gen5 DMA on slot s without
// per-chunk hipStreamSynchronize bubbles or pageable KFD PTE leaks.
class DoublePinnedStagingBuffer {
public:
    static constexpr size_t kDefaultSlotBytes = 32ULL << 20; // 32 MiB per slot

    DoublePinnedStagingBuffer() = default;
    ~DoublePinnedStagingBuffer() { release(); }

    DoublePinnedStagingBuffer(const DoublePinnedStagingBuffer&) = delete;
    DoublePinnedStagingBuffer& operator=(const DoublePinnedStagingBuffer&) = delete;

    bool init(size_t slot_bytes = kDefaultSlotBytes) {
        if (ptr_[0] && ptr_[1] && ev_[0] && ev_[1] && cap_ >= slot_bytes) {
            return true;
        }
        release();
        const size_t alloc_bytes = std::max<size_t>(slot_bytes, 4096ULL);
        for (int i = 0; i < 2; ++i) {
            if (hipHostMalloc(&ptr_[i], alloc_bytes, hipHostMallocDefault) != hipSuccess || !ptr_[i]) {
                release();
                return false;
            }
            if (hipEventCreateWithFlags(&ev_[i], hipEventDisableTiming) != hipSuccess || !ev_[i]) {
                release();
                return false;
            }
            in_flight_[i] = false;
        }
        cap_ = alloc_bytes;
        cur_ = 0;
        return true;
    }

    bool h2d_async(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
        if (nbytes == 0) {
            return true;
        }
        if (!dst_dev || !src_host) {
            return false;
        }
        if ((!ptr_[0] || !ptr_[1]) &&
            !init(std::min<size_t>(kDefaultSlotBytes, std::max<size_t>(nbytes, 64ULL << 10)))) {
            return false;
        }
        const auto* s = static_cast<const uint8_t*>(src_host);
        auto* d = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < nbytes; off += cap_) {
            const size_t chunk = std::min(cap_, nbytes - off);
            const int slot = cur_;
            cur_ ^= 1;
            if (in_flight_[slot]) {
                if (hipEventSynchronize(ev_[slot]) != hipSuccess) {
                    return false;
                }
                in_flight_[slot] = false;
            }
            std::memcpy(ptr_[slot], s + off, chunk);
            if (hipMemcpyAsync(d + off, ptr_[slot], chunk, hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (hipEventRecord(ev_[slot], stream) != hipSuccess) {
                return false;
            }
            in_flight_[slot] = true;
        }
        return true;
    }

    bool flush() {
        for (int i = 0; i < 2; ++i) {
            if (in_flight_[i]) {
                if (hipEventSynchronize(ev_[i]) != hipSuccess) {
                    return false;
                }
                in_flight_[i] = false;
            }
        }
        return true;
    }

    bool h2d(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
        return h2d_async(dst_dev, src_host, nbytes, stream) && flush();
    }

    void release() noexcept {
        (void)flush();
        for (int i = 0; i < 2; ++i) {
            if (ev_[i]) {
                (void)hipEventDestroy(ev_[i]);
                ev_[i] = nullptr;
            }
            if (ptr_[i]) {
                (void)hipHostFree(ptr_[i]);
                ptr_[i] = nullptr;
            }
            in_flight_[i] = false;
        }
        cap_ = 0;
        cur_ = 0;
    }

    size_t slot_capacity() const noexcept { return cap_; }

private:
    void* ptr_[2] = {nullptr, nullptr};
    hipEvent_t ev_[2] = {nullptr, nullptr};
    bool in_flight_[2] = {false, false};
    size_t cap_ = 0;
    int cur_ = 0;
};

// Process-wide shared pinned host slab pool capped strictly at <= 512 MiB.
// Eliminates repeated hipHostMalloc / hipHostFree calls across stages while keeping
// pinned host residency bounded well below system memory limits.
class PinnedSlabPool {
public:
    static constexpr size_t kMaxPoolBytes = 512ULL << 20; // 512 MiB hard cap

    struct Lease {
        void* ptr = nullptr;
        size_t bytes = 0;
        PinnedSlabPool* pool = nullptr;

        Lease() = default;
        Lease(void* p, size_t b, PinnedSlabPool* pl) noexcept : ptr(p), bytes(b), pool(pl) {}
        ~Lease() noexcept { reset(); }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept : ptr(other.ptr), bytes(other.bytes), pool(other.pool) {
            other.ptr = nullptr;
            other.bytes = 0;
            other.pool = nullptr;
        }
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                reset();
                ptr = other.ptr;
                bytes = other.bytes;
                pool = other.pool;
                other.ptr = nullptr;
                other.bytes = 0;
                other.pool = nullptr;
            }
            return *this;
        }
        void reset() noexcept {
            if (ptr && pool) {
                pool->return_slab(ptr, bytes);
            }
            ptr = nullptr;
            bytes = 0;
            pool = nullptr;
        }
        explicit operator bool() const noexcept { return ptr != nullptr; }
    };

    PinnedSlabPool() = default;
    ~PinnedSlabPool() noexcept;
    PinnedSlabPool(const PinnedSlabPool&) = delete;
    PinnedSlabPool& operator=(const PinnedSlabPool&) = delete;

    static PinnedSlabPool& instance();

    Lease acquire(size_t min_bytes);
    void return_slab(void* ptr, size_t bytes) noexcept;
    void release_all() noexcept;

    bool set_max_budget_bytes(size_t bytes) noexcept;
    size_t max_budget_bytes() const noexcept;
    size_t total_allocated_bytes() const noexcept;
    size_t in_use_bytes() const noexcept;

private:
    struct Impl;
    Impl* ensure_impl() const;
    mutable Impl* impl_ = nullptr;
};

// Descriptor for model-agnostic multi-threaded pinned DMA + optional async INT8 B-tile repack.
struct WeightStreamItem {
    const void* src_host = nullptr;
    void* dst_dev = nullptr;
    size_t nbytes = 0;
    bool repack_i8_btiled = false;
    int32_t N = 0;
    int32_t K = 0;
    bool repack_preswizzle = false;
    bool repack_interleaved_gate_up = false;
};

using WeightRepackFn = void (*)(
    const int8_t* w_rowmajor,
    int8_t* w_tiled,
    int32_t N,
    int32_t K,
    hipStream_t stream,
    bool preswizzle);

// 3-stage overlapped weight loader (implemented in src/runtime/pinned_copy.cpp):
//   Stage 0: multi-threaded CPU memcpy from mmap into 2 x host_slot_bytes hipHostMalloc ring
//            (never calls hipMemcpyAsync on pageable mmap pointers).
//   Stage 1: async PCIe Gen5 H2D on dma_stream (coalescing small raw tensors into super-packets).
//   Stage 2: cross-stream event handoff to compute_stream for async INT8 B-tile repack.
class PipelinedWeightStreamer {
public:
    static constexpr size_t kDefaultHostSlotBytes = 64ULL << 20; // 64 MiB per slot

    PipelinedWeightStreamer() = default;
    ~PipelinedWeightStreamer() noexcept;

    PipelinedWeightStreamer(const PipelinedWeightStreamer&) = delete;
    PipelinedWeightStreamer& operator=(const PipelinedWeightStreamer&) = delete;

    bool init(
        size_t host_slot_bytes,
        void* d_stage0,
        void* d_stage1,
        size_t d_stage_cap,
        hipStream_t dma_stream,
        hipStream_t compute_stream,
        int cpu_threads = 0,
        std::string* err = nullptr,
        WeightRepackFn repack_fn = nullptr);

    void set_repack_fn(WeightRepackFn fn) noexcept { repack_fn_ = fn; }
    void set_repack_interleaved_fn(WeightRepackFn fn) noexcept { repack_interleaved_fn_ = fn; }

    bool enqueue(const WeightStreamItem& item, std::string* err = nullptr);
    bool flush(std::string* err = nullptr);
    void release() noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    WeightRepackFn repack_fn_ = nullptr;
    WeightRepackFn repack_interleaved_fn_ = nullptr;
};

} // namespace r9700

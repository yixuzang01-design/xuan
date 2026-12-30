#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace r9700 {

namespace {

constexpr size_t kParallelCopyThresholdBytes = 512ULL << 10; // 512 KiB
constexpr int32_t kWeightTileN = 128;
constexpr int32_t kWeightTileK = 64;

inline bool hip_check(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) {
        return true;
    }
    if (err) {
        *err = std::string(what) + ": " + hipGetErrorString(st);
    }
    return false;
}

struct CopySlice {
    const uint8_t* src = nullptr;
    void* dst_dev = nullptr;
    size_t slot_off = 0;
    size_t nbytes = 0;
};

void execute_copy_range(
    size_t tid,
    size_t num_workers,
    uint8_t* dst_base,
    const CopySlice* slices,
    size_t num_slices,
    size_t total_bytes)
{
    if (num_workers == 0 || total_bytes == 0 || num_slices == 0) {
        return;
    }
    const size_t per = (((total_bytes + num_workers - 1) / num_workers) + 63ULL) & ~63ULL;
    const size_t b_start = std::min(tid * per, total_bytes);
    const size_t b_end = std::min(b_start + per, total_bytes);
    if (b_start >= b_end) {
        return;
    }

    size_t lo = 0;
    size_t hi = num_slices;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (slices[mid].slot_off + slices[mid].nbytes <= b_start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    size_t cur = b_start;
    for (size_t i = lo; i < num_slices && cur < b_end; ++i) {
        const CopySlice& sl = slices[i];
        const size_t sl_end = sl.slot_off + sl.nbytes;
        if (cur < sl.slot_off) {
            cur = sl.slot_off;
        }
        if (cur >= b_end) {
            break;
        }
        if (cur >= sl_end) {
            continue;
        }
        const size_t copy_end = std::min(sl_end, b_end);
        const size_t len = copy_end - cur;
        std::memcpy(dst_base + cur, sl.src + (cur - sl.slot_off), len);
        cur = copy_end;
    }
}

} // namespace

struct PipelinedWeightStreamer::Impl {
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    void* d_stage[2] = {nullptr, nullptr};
    size_t host_slot_bytes = 0;
    size_t d_stage_cap = 0;
    hipStream_t dma_stream = nullptr;
    hipStream_t compute_stream = nullptr;

    hipEvent_t host_free[2] = {nullptr, nullptr};
    hipEvent_t stage_free[2] = {nullptr, nullptr};
    hipEvent_t flush_dma_ev = nullptr;
    bool host_in_flight[2] = {false, false};
    bool stage_in_flight[2] = {false, false};
    int cur_slot = 0;

    std::vector<CopySlice> raw_batch;
    size_t raw_batch_bytes = 0;

    // Persistent worker pool for multi-threaded mmap -> pinned host memcpy.
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t generation = 0;
    int active_workers = 0;
    bool shutdown = false;

    uint8_t* job_dst_base = nullptr;
    const CopySlice* job_slices = nullptr;
    size_t job_num_slices = 0;
    size_t job_total_bytes = 0;

    void start_workers(int num_threads) {
        if (num_threads <= 1) {
            return;
        }
        workers.reserve(static_cast<size_t>(num_threads));
        const size_t total_workers = static_cast<size_t>(num_threads);
        for (size_t tid = 0; tid < total_workers; ++tid) {
            workers.emplace_back([this, tid, total_workers]() {
                uint64_t my_gen = 0;
                for (;;) {
                    uint8_t* dst_base = nullptr;
                    const CopySlice* slices = nullptr;
                    size_t num_slices = 0;
                    size_t total_bytes = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return shutdown || generation != my_gen; });
                        if (shutdown) {
                            return;
                        }
                        my_gen = generation;
                        dst_base = job_dst_base;
                        slices = job_slices;
                        num_slices = job_num_slices;
                        total_bytes = job_total_bytes;
                    }
                    execute_copy_range(tid, total_workers, dst_base, slices, num_slices, total_bytes);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active_workers == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void stop_workers() noexcept {
        if (workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            shutdown = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
    }

    void parallel_copy(uint8_t* dst_base, const CopySlice* slices, size_t num_slices, size_t total_bytes) {
        if (total_bytes == 0 || num_slices == 0) {
            return;
        }
        if (total_bytes < kParallelCopyThresholdBytes || workers.empty()) {
            for (size_t i = 0; i < num_slices; ++i) {
                std::memcpy(dst_base + slices[i].slot_off, slices[i].src, slices[i].nbytes);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            job_dst_base = dst_base;
            job_slices = slices;
            job_num_slices = num_slices;
            job_total_bytes = total_bytes;
            active_workers = static_cast<int>(workers.size());
            ++generation;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }
    }

    bool flush_raw_batch(std::string* err) {
        if (raw_batch.empty()) {
            raw_batch_bytes = 0;
            return true;
        }
        const int slot = cur_slot;
        if (host_in_flight[slot]) {
            if (!hip_check(hipEventSynchronize(host_free[slot]),
                           "PipelinedWeightStreamer raw batch host_free sync", err)) {
                return false;
            }
            host_in_flight[slot] = false;
        }

        parallel_copy(h_pinned[slot], raw_batch.data(), raw_batch.size(), raw_batch_bytes);

        for (const CopySlice& entry : raw_batch) {
            if (!hip_check(hipMemcpyAsync(entry.dst_dev, h_pinned[slot] + entry.slot_off, entry.nbytes,
                                          hipMemcpyHostToDevice, dma_stream),
                           "PipelinedWeightStreamer raw batch H2D", err)) {
                return false;
            }
        }
        if (!hip_check(hipEventRecord(host_free[slot], dma_stream),
                       "PipelinedWeightStreamer raw batch record host_free", err)) {
            return false;
        }
        host_in_flight[slot] = true;
        raw_batch.clear();
        raw_batch_bytes = 0;
        cur_slot ^= 1;
        return true;
    }
};

PipelinedWeightStreamer::~PipelinedWeightStreamer() noexcept {
    release();
}

bool PipelinedWeightStreamer::init(
    size_t host_slot_bytes,
    void* d_stage0,
    void* d_stage1,
    size_t d_stage_cap,
    hipStream_t dma_stream,
    hipStream_t compute_stream,
    int cpu_threads,
    std::string* err,
    WeightRepackFn repack_fn)
{
    release();
    if (repack_fn != nullptr) {
        repack_fn_ = repack_fn;
    }

    const size_t slot_bytes = std::max<size_t>(
        host_slot_bytes > 0 ? host_slot_bytes : kDefaultHostSlotBytes,
        4096ULL);

    impl_ = new Impl();
    impl_->host_slot_bytes = slot_bytes;
    impl_->d_stage[0] = d_stage0;
    impl_->d_stage[1] = d_stage1;
    impl_->d_stage_cap = d_stage_cap;
    impl_->dma_stream = dma_stream;
    impl_->compute_stream = compute_stream;

    for (int i = 0; i < 2; ++i) {
        void* ptr = nullptr;
        if (!hip_check(hipHostMalloc(&ptr, slot_bytes, hipHostMallocDefault),
                       "PipelinedWeightStreamer hipHostMalloc", err) ||
            !ptr) {
            if (err && err->empty()) {
                *err = "PipelinedWeightStreamer hipHostMalloc returned null";
            }
            release();
            return false;
        }
        impl_->h_pinned[i] = static_cast<uint8_t*>(ptr);

        if (!hip_check(hipEventCreateWithFlags(&impl_->host_free[i], hipEventDisableTiming),
                       "PipelinedWeightStreamer create host_free event", err) ||
            !hip_check(hipEventCreateWithFlags(&impl_->stage_free[i], hipEventDisableTiming),
                       "PipelinedWeightStreamer create stage_free event", err)) {
            release();
            return false;
        }
    }

    if (!hip_check(hipEventCreateWithFlags(&impl_->flush_dma_ev, hipEventDisableTiming),
                   "PipelinedWeightStreamer create flush_dma_ev", err)) {
        release();
        return false;
    }

    const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    const int num_threads = (cpu_threads > 0)
        ? cpu_threads
        : std::clamp<int>(hw_threads - 4, 4, 12);
    impl_->start_workers(num_threads);
    return true;
}

bool PipelinedWeightStreamer::enqueue(const WeightStreamItem& item, std::string* err) {
    if (!impl_) {
        if (err) {
            *err = "PipelinedWeightStreamer::enqueue called before init";
        }
        return false;
    }
    if (item.nbytes == 0) {
        return true;
    }
    if (!item.src_host || !item.dst_dev) {
        if (err) {
            *err = "PipelinedWeightStreamer::enqueue received null src_host or dst_dev";
        }
        return false;
    }

    if (!item.repack_i8_btiled) {
        if (item.nbytes > impl_->host_slot_bytes) {
            if (!impl_->flush_raw_batch(err)) {
                return false;
            }
            const auto* s = static_cast<const uint8_t*>(item.src_host);
            auto* d = static_cast<uint8_t*>(item.dst_dev);
            for (size_t off = 0; off < item.nbytes; off += impl_->host_slot_bytes) {
                const size_t chunk = std::min(impl_->host_slot_bytes, item.nbytes - off);
                const int slot = impl_->cur_slot;
                if (impl_->host_in_flight[slot]) {
                    if (!hip_check(hipEventSynchronize(impl_->host_free[slot]),
                                   "PipelinedWeightStreamer large raw host_free sync", err)) {
                        return false;
                    }
                    impl_->host_in_flight[slot] = false;
                }
                CopySlice sl{s + off, d + off, 0, chunk};
                impl_->parallel_copy(impl_->h_pinned[slot], &sl, 1, chunk);
                if (!hip_check(hipMemcpyAsync(d + off, impl_->h_pinned[slot], chunk,
                                              hipMemcpyHostToDevice, impl_->dma_stream),
                               "PipelinedWeightStreamer large raw H2D", err)) {
                    return false;
                }
                if (!hip_check(hipEventRecord(impl_->host_free[slot], impl_->dma_stream),
                               "PipelinedWeightStreamer large raw record host_free", err)) {
                    return false;
                }
                impl_->host_in_flight[slot] = true;
                impl_->cur_slot ^= 1;
            }
            return true;
        }

        if (impl_->raw_batch_bytes + item.nbytes > impl_->host_slot_bytes) {
            if (!impl_->flush_raw_batch(err)) {
                return false;
            }
        }

        impl_->raw_batch.push_back(CopySlice{
            static_cast<const uint8_t*>(item.src_host),
            item.dst_dev,
            impl_->raw_batch_bytes,
            item.nbytes});
        impl_->raw_batch_bytes += item.nbytes;

        if (impl_->raw_batch_bytes >= impl_->host_slot_bytes) {
            return impl_->flush_raw_batch(err);
        }
        return true;
    }

    // Repack path (repack_i8_btiled == true).
    if (!impl_->flush_raw_batch(err)) {
        return false;
    }
    if (!repack_fn_) {
        if (err) {
            *err = "PipelinedWeightStreamer repack item requires repack_fn";
        }
        return false;
    }
    if (!impl_->d_stage[0] || !impl_->d_stage[1] || impl_->d_stage_cap == 0) {
        if (err) {
            *err = "PipelinedWeightStreamer repack item requires non-null d_stage0/d_stage1 and d_stage_cap > 0";
        }
        return false;
    }
    if (item.N <= 0 || item.K <= 0) {
        if (err) {
            *err = "PipelinedWeightStreamer repack item requires positive N and K";
        }
        return false;
    }
    const size_t expected_bytes = static_cast<size_t>(item.N) * static_cast<size_t>(item.K);
    if (item.nbytes != expected_bytes) {
        if (err) {
            *err = "PipelinedWeightStreamer repack item nbytes != N * K";
        }
        return false;
    }

    const size_t eff_cap = std::min(impl_->host_slot_bytes, impl_->d_stage_cap);
    const size_t max_rows_sz =
        ((eff_cap / static_cast<size_t>(item.K)) / static_cast<size_t>(kWeightTileN)) *
        static_cast<size_t>(kWeightTileN);
    if (max_rows_sz < static_cast<size_t>(kWeightTileN)) {
        if (err) {
            *err = "PipelinedWeightStreamer staging buffer too small for 128-row repack slice";
        }
        return false;
    }

    const int32_t max_rows = static_cast<int32_t>(
        std::min<size_t>(max_rows_sz, static_cast<size_t>(INT_MAX)));
    const size_t num_k_tiles =
        (static_cast<size_t>(item.K) + static_cast<size_t>(kWeightTileK) - 1) /
        static_cast<size_t>(kWeightTileK);
    const size_t tile_n_stride_bytes =
        num_k_tiles * static_cast<size_t>(kWeightTileN) * static_cast<size_t>(kWeightTileK);

    const auto* src_base = static_cast<const uint8_t*>(item.src_host);
    auto* dst_tiled_base = static_cast<int8_t*>(item.dst_dev);

    for (int32_t r0 = 0; r0 < item.N; r0 += max_rows) {
        const int32_t cur_N = std::min(max_rows, item.N - r0);
        const size_t chunk_bytes = static_cast<size_t>(cur_N) * static_cast<size_t>(item.K);
        const size_t dst_tiled_off = static_cast<size_t>(r0 / kWeightTileN) * tile_n_stride_bytes;
        const int slot = impl_->cur_slot;

        if (impl_->host_in_flight[slot]) {
            if (!hip_check(hipEventSynchronize(impl_->host_free[slot]),
                           "PipelinedWeightStreamer repack host_free sync", err)) {
                return false;
            }
            impl_->host_in_flight[slot] = false;
        }

        CopySlice sl{
            src_base + static_cast<size_t>(r0) * static_cast<size_t>(item.K),
            nullptr,
            0,
            chunk_bytes};
        impl_->parallel_copy(impl_->h_pinned[slot], &sl, 1, chunk_bytes);

        if (impl_->stage_in_flight[slot]) {
            if (!hip_check(hipStreamWaitEvent(impl_->dma_stream, impl_->stage_free[slot], 0),
                           "PipelinedWeightStreamer dma wait stage_free", err)) {
                return false;
            }
        }

        if (!hip_check(hipMemcpyAsync(impl_->d_stage[slot], impl_->h_pinned[slot], chunk_bytes,
                                      hipMemcpyHostToDevice, impl_->dma_stream),
                       "PipelinedWeightStreamer repack stage H2D", err)) {
            return false;
        }
        if (!hip_check(hipEventRecord(impl_->host_free[slot], impl_->dma_stream),
                       "PipelinedWeightStreamer repack record host_free", err)) {
            return false;
        }
        impl_->host_in_flight[slot] = true;

        if (impl_->compute_stream != impl_->dma_stream) {
            if (!hip_check(hipStreamWaitEvent(impl_->compute_stream, impl_->host_free[slot], 0),
                           "PipelinedWeightStreamer compute wait host_free", err)) {
                return false;
            }
        }

        repack_fn_(
            static_cast<const int8_t*>(impl_->d_stage[slot]),
            dst_tiled_base + dst_tiled_off,
            cur_N,
            item.K,
            impl_->compute_stream,
            item.repack_preswizzle);

        if (!hip_check(hipEventRecord(impl_->stage_free[slot], impl_->compute_stream),
                       "PipelinedWeightStreamer repack record stage_free", err)) {
            return false;
        }
        impl_->stage_in_flight[slot] = true;
        impl_->cur_slot ^= 1;
    }
    return true;
}

bool PipelinedWeightStreamer::flush(std::string* err) {
    if (!impl_) {
        return true;
    }
    if (!impl_->flush_raw_batch(err)) {
        return false;
    }
    if (impl_->dma_stream != impl_->compute_stream) {
        if (!hip_check(hipEventRecord(impl_->flush_dma_ev, impl_->dma_stream),
                       "PipelinedWeightStreamer flush record dma_ev", err)) {
            return false;
        }
        if (!hip_check(hipStreamWaitEvent(impl_->compute_stream, impl_->flush_dma_ev, 0),
                       "PipelinedWeightStreamer flush compute wait dma_ev", err)) {
            return false;
        }
    }
    if (!hip_check(hipStreamSynchronize(impl_->dma_stream),
                   "PipelinedWeightStreamer flush dma_stream sync", err)) {
        return false;
    }
    if (impl_->compute_stream != impl_->dma_stream) {
        if (!hip_check(hipStreamSynchronize(impl_->compute_stream),
                       "PipelinedWeightStreamer flush compute_stream sync", err)) {
            return false;
        }
    }
    impl_->host_in_flight[0] = false;
    impl_->host_in_flight[1] = false;
    impl_->stage_in_flight[0] = false;
    impl_->stage_in_flight[1] = false;
    return true;
}

void PipelinedWeightStreamer::release() noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->dma_stream != nullptr) {
        (void)hipStreamSynchronize(impl_->dma_stream);
    }
    for (int i = 0; i < 2; ++i) {
        if (impl_->host_in_flight[i] && impl_->host_free[i]) {
            (void)hipEventSynchronize(impl_->host_free[i]);
            impl_->host_in_flight[i] = false;
        }
        if (impl_->stage_in_flight[i] && impl_->stage_free[i]) {
            (void)hipEventSynchronize(impl_->stage_free[i]);
            impl_->stage_in_flight[i] = false;
        }
    }
    impl_->stop_workers();
    if (impl_->flush_dma_ev) {
        (void)hipEventDestroy(impl_->flush_dma_ev);
        impl_->flush_dma_ev = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (impl_->host_free[i]) {
            (void)hipEventDestroy(impl_->host_free[i]);
            impl_->host_free[i] = nullptr;
        }
        if (impl_->stage_free[i]) {
            (void)hipEventDestroy(impl_->stage_free[i]);
            impl_->stage_free[i] = nullptr;
        }
        if (impl_->h_pinned[i]) {
            (void)hipHostFree(impl_->h_pinned[i]);
            impl_->h_pinned[i] = nullptr;
        }
    }
    delete impl_;
    impl_ = nullptr;
}

} // namespace r9700

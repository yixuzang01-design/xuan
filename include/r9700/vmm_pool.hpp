#pragma once
#include "r9700/types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700 {

struct VmmSubRange {
    size_t offset = 0;
    size_t size = 0;
};

enum class VmmBackendKind : uint8_t {
    Uninitialized = 0,
    Vmm = 1,
    ContiguousMallocFallback = 2,
};

enum class VmmAperture : uint8_t {
    Persistent = 0,
    Transient = 1,
    Handoff = 2,
};

enum class VmmReleasePolicy : uint8_t {
    KeepSlabsWarm = 0,
    ReleaseToOs = 1,
};

struct VmmHybridPlan {
    size_t huge_64m_count = 0;
    size_t tail_2m_count = 0;
    size_t total_mapped_bytes = 0;
    size_t reserved_bytes = 0;
};

// Pure CPU helpers for VMM granularity alignment, 64 MiB VA reservation alignment,
// 64 MiB huge-page prefix + 2 MiB tail micro-block planning, and sub-range layout verification.
size_t vmm_align_up(size_t bytes, size_t granularity = (2ULL << 20));
size_t vmm_virtual_reserve_alignment(size_t page_granularity = (2ULL << 20));
VmmHybridPlan vmm_plan_hybrid_64m_2m(size_t requested_bytes,
                                     size_t page_granularity = (2ULL << 20),
                                     size_t huge_granularity = (64ULL << 20));
bool vmm_plan_ranges(const std::vector<size_t>& request_sizes,
                     size_t sub_alignment,
                     size_t page_granularity,
                     std::vector<VmmSubRange>& out_ranges,
                     size_t& out_mapped_bytes);
bool vmm_validate_ranges(const std::vector<VmmSubRange>& ranges,
                         size_t sub_alignment,
                         size_t mapped_bytes);

// Model-agnostic ROCm Virtual Memory Management (VMM) stage pool.
// Uses hipMemCreate / hipMemAddressReserve / hipMemMap / hipMemSetAccess /
// hipMemUnmap / hipMemRelease / hipMemAddressFree to return physical pages
// cleanly to the driver between pipeline stages (Encoder -> Backbone -> Upscaler -> Decoder),
// with automatic fallback to hipMalloc / hipFree when VMM is unsupported.
class VmmPool {
public:
    static constexpr size_t kDefaultGranularity = 2ULL * 1024ULL * 1024ULL;      // 2 MiB physical pages
    static constexpr size_t kVirtualReserveAlignment = 64ULL * 1024ULL * 1024ULL; // 64 MiB VA align (UTCL2 frag=14)

    VmmPool() = default;
    ~VmmPool();

    VmmPool(const VmmPool&) = delete;
    VmmPool& operator=(const VmmPool&) = delete;
    VmmPool(VmmPool&& other) noexcept;
    VmmPool& operator=(VmmPool&& other) noexcept;

    // Initialize pool metadata for target device (queries hipMemGetAllocationGranularity;
    // falls back gracefully if VMM is unavailable).
    bool init(int device_id = 0, bool allow_fallback = true, std::string* err = nullptr);

    // Allocate and map a contiguous stage buffer (rounded up to granularity).
    // Releases any currently active stage allocation first.
    void* allocate_stage(size_t bytes, std::string* err = nullptr);

    // Unmap physical pages, release handle, and free virtual address reservation
    // (or hipFree in fallback mode). Synchronizes the target device when releasing
    // an active stage; call at non-capture stage boundaries from a single host thread.
    void release_stage();
    void release_stage(VmmReleasePolicy policy);

    // Multi-aperture VmmPool v2 API (Persistent / Transient / Handoff) with
    // 64 MiB huge-page prefix + 2 MiB tail micro-blocks and optional warm slab retention.
    void* allocate_aperture(VmmAperture aperture, size_t bytes, std::string* err = nullptr);
    void release_aperture(VmmAperture aperture, VmmReleasePolicy policy = VmmReleasePolicy::ReleaseToOs);
    void release_warm_slabs();
    void release_to_idle();

    void* aperture_base(VmmAperture aperture) const noexcept;
    size_t aperture_mapped_bytes(VmmAperture aperture) const noexcept;
    size_t aperture_requested_bytes(VmmAperture aperture) const noexcept;

    // Cross-gen budget probes (model-agnostic).
    VmmBackendKind backend_kind() const noexcept;
    void set_reserved_static_bytes(size_t bytes) noexcept { reserved_static_bytes_ = bytes; }
    size_t reserved_static_bytes() const noexcept { return reserved_static_bytes_; }
    size_t mapped_total_bytes() const noexcept;
    size_t warm_slab_bytes() const noexcept;
    size_t free_budget_bytes(size_t safety_margin_bytes = (512ULL << 20)) const noexcept;

    // Bump sub-allocator over the currently mapped stage region.
    void* sub_alloc(size_t bytes, size_t alignment = 256);
    size_t sub_mark() const { return sub_offset_; }
    void sub_reset(size_t saved_mark = 0);
    size_t sub_used() const { return sub_offset_; }

    bool initialized() const { return initialized_; }
    bool using_vmm() const { return using_vmm_; }
    bool has_active_stage() const { return stage_ptr_ != nullptr; }
    int device_id() const { return device_id_; }
    size_t granularity() const { return granularity_; }
    size_t virtual_alignment() const { return va_alignment_; }
    void* stage_base() const { return stage_ptr_; }
    size_t stage_mapped_bytes() const { return mapped_bytes_; }
    size_t stage_reserved_bytes() const { return reserved_bytes_; }
    size_t stage_requested_bytes() const { return requested_bytes_; }
    const std::string& last_status() const { return last_status_; }

private:
    int device_id_ = 0;
    bool allow_fallback_ = true;
    bool initialized_ = false;
    bool using_vmm_ = false;
    bool stage_is_vmm_ = false;
    size_t granularity_ = kDefaultGranularity;
    size_t va_alignment_ = kVirtualReserveAlignment;

    uint8_t* stage_ptr_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t reserved_bytes_ = 0;
    size_t requested_bytes_ = 0;
    size_t sub_offset_ = 0;
    hipMemGenericAllocationHandle_t alloc_handle_{};

    struct VmmSlab {
        hipMemGenericAllocationHandle_t handle{};
        size_t bytes = 0;
    };
    struct ApertureState {
        uint8_t* ptr = nullptr;
        size_t mapped_bytes = 0;
        size_t reserved_bytes = 0;
        size_t requested_bytes = 0;
        bool is_vmm = false;
        std::vector<VmmSlab> slabs;
    };
    ApertureState apertures_[3]{};
    std::vector<VmmSlab> warm_slabs_;
    size_t reserved_static_bytes_ = 0;
    std::string last_status_;
};

} // namespace r9700

#include "r9700/vmm_pool.hpp"

#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <limits>
#include <utility>

namespace r9700 {

size_t vmm_align_up(size_t bytes, size_t granularity) {
    if (bytes == 0) {
        return 0;
    }
    if (granularity <= 1) {
        return bytes;
    }
    const size_t rem = bytes % granularity;
    if (rem == 0) {
        return bytes;
    }
    const size_t pad = granularity - rem;
    if (bytes > std::numeric_limits<size_t>::max() - pad) {
        return 0;
    }
    return bytes + pad;
}

size_t vmm_virtual_reserve_alignment(size_t page_granularity) {
    if (page_granularity == 0) {
        page_granularity = VmmPool::kDefaultGranularity;
    }
    constexpr size_t kTarget = VmmPool::kVirtualReserveAlignment;
    if (page_granularity >= kTarget) {
        return page_granularity;
    }
    if ((kTarget % page_granularity) == 0) {
        return kTarget;
    }
    const size_t aligned = vmm_align_up(kTarget, page_granularity);
    return aligned != 0 ? aligned : page_granularity;
}

VmmHybridPlan vmm_plan_hybrid_64m_2m(size_t requested_bytes,
                                     size_t page_granularity,
                                     size_t huge_granularity) {
    VmmHybridPlan plan{};
    if (requested_bytes == 0) {
        return plan;
    }
    if (page_granularity == 0) {
        page_granularity = VmmPool::kDefaultGranularity;
    }
    if (huge_granularity == 0) {
        huge_granularity = VmmPool::kVirtualReserveAlignment;
    }
    if (huge_granularity < page_granularity) {
        huge_granularity = page_granularity;
    } else if ((huge_granularity % page_granularity) != 0) {
        const size_t aligned_huge = vmm_align_up(huge_granularity, page_granularity);
        huge_granularity = (aligned_huge != 0) ? aligned_huge : page_granularity;
    }

    const size_t total_mapped = vmm_align_up(requested_bytes, page_granularity);
    if (total_mapped == 0) {
        return plan;
    }

    plan.huge_64m_count = total_mapped / huge_granularity;
    const size_t tail_bytes = total_mapped % huge_granularity;
    plan.tail_2m_count = tail_bytes / page_granularity;
    plan.total_mapped_bytes = total_mapped;

    const size_t va_align = std::max(vmm_virtual_reserve_alignment(page_granularity), huge_granularity);
    const size_t va_reserved = vmm_align_up(total_mapped, va_align);
    plan.reserved_bytes = (va_reserved != 0) ? va_reserved : total_mapped;
    return plan;
}

bool vmm_plan_ranges(const std::vector<size_t>& request_sizes,
                     size_t sub_alignment,
                     size_t page_granularity,
                     std::vector<VmmSubRange>& out_ranges,
                     size_t& out_mapped_bytes) {
    out_ranges.clear();
    out_mapped_bytes = 0;
    if (sub_alignment == 0) {
        sub_alignment = 1;
    }
    if (page_granularity == 0) {
        page_granularity = VmmPool::kDefaultGranularity;
    }

    out_ranges.reserve(request_sizes.size());
    size_t cursor = 0;
    for (size_t req : request_sizes) {
        size_t aligned_offset = 0;
        if (cursor > 0) {
            aligned_offset = vmm_align_up(cursor, sub_alignment);
            if (aligned_offset == 0) {
                out_ranges.clear();
                return false;
            }
        }
        if (req > std::numeric_limits<size_t>::max() - aligned_offset) {
            out_ranges.clear();
            return false;
        }
        out_ranges.push_back(VmmSubRange{aligned_offset, req});
        cursor = aligned_offset + req;
    }

    if (cursor == 0) {
        out_mapped_bytes = 0;
        return true;
    }
    out_mapped_bytes = vmm_align_up(cursor, page_granularity);
    if (out_mapped_bytes == 0) {
        out_ranges.clear();
        return false;
    }
    return true;
}

bool vmm_validate_ranges(const std::vector<VmmSubRange>& ranges,
                         size_t sub_alignment,
                         size_t mapped_bytes) {
    if (sub_alignment == 0) {
        sub_alignment = 1;
    }
    size_t prev_end = 0;
    for (const auto& r : ranges) {
        if (r.offset % sub_alignment != 0) {
            return false;
        }
        if (r.offset < prev_end) {
            return false;
        }
        if (r.size > mapped_bytes || r.offset > mapped_bytes - r.size) {
            return false;
        }
        prev_end = r.offset + r.size;
    }
    return true;
}

namespace {

struct ScopedHipDevice {
    int prev_device = -1;
    bool restore = false;

    explicit ScopedHipDevice(int target_device) {
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            prev_device = cur;
            if (cur != target_device && hipSetDevice(target_device) == hipSuccess) {
                restore = true;
            }
        } else {
            (void)hipSetDevice(target_device);
        }
    }

    ~ScopedHipDevice() {
        if (restore && prev_device >= 0) {
            (void)hipSetDevice(prev_device);
        }
    }

    ScopedHipDevice(const ScopedHipDevice&) = delete;
    ScopedHipDevice& operator=(const ScopedHipDevice&) = delete;
};

hipMemAllocationProp make_vmm_prop(int device_id) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device_id;
    return prop;
}

inline size_t aperture_index(VmmAperture aperture) noexcept {
    return static_cast<size_t>(aperture);
}

} // namespace

VmmPool::~VmmPool() {
    release_to_idle();
}

VmmPool::VmmPool(VmmPool&& other) noexcept
    : device_id_(other.device_id_),
      allow_fallback_(other.allow_fallback_),
      initialized_(other.initialized_),
      using_vmm_(other.using_vmm_),
      stage_is_vmm_(other.stage_is_vmm_),
      granularity_(other.granularity_),
      va_alignment_(other.va_alignment_),
      stage_ptr_(other.stage_ptr_),
      mapped_bytes_(other.mapped_bytes_),
      reserved_bytes_(other.reserved_bytes_),
      requested_bytes_(other.requested_bytes_),
      sub_offset_(other.sub_offset_),
      alloc_handle_(other.alloc_handle_),
      warm_slabs_(std::move(other.warm_slabs_)),
      reserved_static_bytes_(other.reserved_static_bytes_),
      last_status_(std::move(other.last_status_)) {
    for (size_t i = 0; i < 3; ++i) {
        apertures_[i] = std::move(other.apertures_[i]);
        other.apertures_[i] = ApertureState{};
    }
    other.initialized_ = false;
    other.using_vmm_ = false;
    other.stage_is_vmm_ = false;
    other.va_alignment_ = kVirtualReserveAlignment;
    other.stage_ptr_ = nullptr;
    other.mapped_bytes_ = 0;
    other.reserved_bytes_ = 0;
    other.requested_bytes_ = 0;
    other.sub_offset_ = 0;
    other.alloc_handle_ = hipMemGenericAllocationHandle_t{};
    other.warm_slabs_.clear();
    other.reserved_static_bytes_ = 0;
}

VmmPool& VmmPool::operator=(VmmPool&& other) noexcept {
    if (this != &other) {
        release_to_idle();
        device_id_ = other.device_id_;
        allow_fallback_ = other.allow_fallback_;
        initialized_ = other.initialized_;
        using_vmm_ = other.using_vmm_;
        stage_is_vmm_ = other.stage_is_vmm_;
        granularity_ = other.granularity_;
        va_alignment_ = other.va_alignment_;
        stage_ptr_ = other.stage_ptr_;
        mapped_bytes_ = other.mapped_bytes_;
        reserved_bytes_ = other.reserved_bytes_;
        requested_bytes_ = other.requested_bytes_;
        sub_offset_ = other.sub_offset_;
        alloc_handle_ = other.alloc_handle_;
        for (size_t i = 0; i < 3; ++i) {
            apertures_[i] = std::move(other.apertures_[i]);
            other.apertures_[i] = ApertureState{};
        }
        warm_slabs_ = std::move(other.warm_slabs_);
        reserved_static_bytes_ = other.reserved_static_bytes_;
        last_status_ = std::move(other.last_status_);

        other.initialized_ = false;
        other.using_vmm_ = false;
        other.stage_is_vmm_ = false;
        other.va_alignment_ = kVirtualReserveAlignment;
        other.stage_ptr_ = nullptr;
        other.mapped_bytes_ = 0;
        other.reserved_bytes_ = 0;
        other.requested_bytes_ = 0;
        other.sub_offset_ = 0;
        other.alloc_handle_ = hipMemGenericAllocationHandle_t{};
        other.warm_slabs_.clear();
        other.reserved_static_bytes_ = 0;
    }
    return *this;
}

bool VmmPool::init(int device_id, bool allow_fallback, std::string* err) {
    release_to_idle();
    device_id_ = device_id;
    allow_fallback_ = allow_fallback;
    granularity_ = kDefaultGranularity;
    va_alignment_ = kVirtualReserveAlignment;

    const hipMemAllocationProp prop = make_vmm_prop(device_id_);
    size_t queried_gran = 0;
    hipError_t st = hipMemGetAllocationGranularity(
        &queried_gran, &prop, hipMemAllocationGranularityRecommended);
    if (st != hipSuccess || queried_gran == 0) {
        st = hipMemGetAllocationGranularity(
            &queried_gran, &prop, hipMemAllocationGranularityMinimum);
    }

    if (st == hipSuccess && queried_gran > 0) {
        if (queried_gran < kDefaultGranularity && (kDefaultGranularity % queried_gran == 0)) {
            granularity_ = kDefaultGranularity;
        } else {
            granularity_ = queried_gran;
        }
        va_alignment_ = vmm_virtual_reserve_alignment(granularity_);
        using_vmm_ = true;
        initialized_ = true;
        last_status_ = "vmm_ready";
        return true;
    }

    using_vmm_ = false;
    const char* hip_msg = hipGetErrorString(st);
    last_status_ = std::string("vmm_granularity_unavailable: ") + (hip_msg ? hip_msg : "unknown");
    if (allow_fallback_) {
        initialized_ = true;
        return true;
    }
    initialized_ = false;
    if (err) {
        *err = last_status_;
    }
    return false;
}

void* VmmPool::allocate_stage(size_t bytes, std::string* err) {
    if (!initialized_) {
        if (!init(device_id_, allow_fallback_, err)) {
            return nullptr;
        }
    }

    release_stage(VmmReleasePolicy::ReleaseToOs);
    if (bytes == 0) {
        return nullptr;
    }

    const size_t aligned_bytes = vmm_align_up(bytes, granularity_);
    if (aligned_bytes == 0) {
        last_status_ = "vmm_align_overflow";
        if (err) *err = last_status_;
        return nullptr;
    }

    ScopedHipDevice dev_guard(device_id_);

    if (using_vmm_) {
        const hipMemAllocationProp prop = make_vmm_prop(device_id_);
        hipMemGenericAllocationHandle_t handle{};
        void* va_ptr = nullptr;
        bool created = false;
        bool from_warm = false;
        bool reserved = false;
        bool mapped = false;

        hipError_t st = hipSuccess;
        for (size_t i = 0; i < warm_slabs_.size(); ++i) {
            if (warm_slabs_[i].bytes == aligned_bytes) {
                handle = warm_slabs_[i].handle;
                warm_slabs_[i] = warm_slabs_.back();
                warm_slabs_.pop_back();
                created = true;
                from_warm = true;
                break;
            }
        }
        if (!created) {
            st = hipMemCreate(&handle, aligned_bytes, &prop, 0);
            if (st == hipSuccess) {
                created = true;
            }
        }

        size_t reserve_bytes = aligned_bytes;
        if (st == hipSuccess) {
            const size_t target_va_align = vmm_virtual_reserve_alignment(granularity_);
            st = hipMemAddressReserve(&va_ptr, aligned_bytes, target_va_align, nullptr, 0);
            if (st != hipSuccess) {
                const size_t va_rounded = vmm_align_up(aligned_bytes, target_va_align);
                if (va_rounded != 0 && va_rounded != aligned_bytes) {
                    st = hipMemAddressReserve(&va_ptr, va_rounded, target_va_align, nullptr, 0);
                    if (st == hipSuccess) {
                        reserve_bytes = va_rounded;
                    }
                }
            }
            if (st != hipSuccess) {
                reserve_bytes = aligned_bytes;
                st = hipMemAddressReserve(&va_ptr, aligned_bytes, granularity_, nullptr, 0);
            }
        }
        if (st == hipSuccess) {
            reserved = true;
            st = hipMemMap(va_ptr, aligned_bytes, 0, handle, 0);
        }
        if (st == hipSuccess) {
            mapped = true;
            hipMemAccessDesc access_desc{};
            access_desc.location.type = hipMemLocationTypeDevice;
            access_desc.location.id = device_id_;
            access_desc.flags = hipMemAccessFlagsProtReadWrite;
            st = hipMemSetAccess(va_ptr, aligned_bytes, &access_desc, 1);
        }

        if (st == hipSuccess && va_ptr != nullptr) {
            stage_ptr_ = static_cast<uint8_t*>(va_ptr);
            alloc_handle_ = handle;
            mapped_bytes_ = aligned_bytes;
            reserved_bytes_ = reserve_bytes;
            requested_bytes_ = bytes;
            sub_offset_ = 0;
            stage_is_vmm_ = true;
            using_vmm_ = true;
            last_status_ = "vmm_mapped";
            return stage_ptr_;
        }

        if (mapped && va_ptr != nullptr) {
            (void)hipMemUnmap(va_ptr, aligned_bytes);
        }
        if (reserved && va_ptr != nullptr) {
            (void)hipMemAddressFree(va_ptr, reserve_bytes);
        }
        if (created) {
            if (from_warm) {
                warm_slabs_.push_back(VmmSlab{handle, aligned_bytes});
            } else {
                (void)hipMemRelease(handle);
            }
        }

        const char* hip_msg = hipGetErrorString(st);
        last_status_ = std::string("vmm_map_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (!allow_fallback_) {
            if (err) *err = last_status_;
            return nullptr;
        }
    }

    // Automatic fallback to hipMalloc
    void* fallback_ptr = nullptr;
    hipError_t mst = hipMalloc(&fallback_ptr, aligned_bytes);
    if (mst != hipSuccess || fallback_ptr == nullptr) {
        const char* hip_msg = hipGetErrorString(mst);
        last_status_ = std::string("fallback_hipMalloc_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (err) *err = last_status_;
        return nullptr;
    }

    stage_ptr_ = static_cast<uint8_t*>(fallback_ptr);
    mapped_bytes_ = aligned_bytes;
    reserved_bytes_ = aligned_bytes;
    requested_bytes_ = bytes;
    sub_offset_ = 0;
    stage_is_vmm_ = false;
    last_status_ = "fallback_hipMalloc";
    return stage_ptr_;
}

void VmmPool::release_stage() {
    release_stage(VmmReleasePolicy::ReleaseToOs);
}

void VmmPool::release_stage(VmmReleasePolicy policy) {
    if (stage_ptr_ != nullptr) {
        ScopedHipDevice dev_guard(device_id_);
        (void)hipDeviceSynchronize();
        if (stage_is_vmm_) {
            (void)hipMemUnmap(stage_ptr_, mapped_bytes_);
            if (policy == VmmReleasePolicy::KeepSlabsWarm && mapped_bytes_ > 0) {
                warm_slabs_.push_back(VmmSlab{alloc_handle_, mapped_bytes_});
            } else {
                (void)hipMemRelease(alloc_handle_);
            }
            (void)hipMemAddressFree(stage_ptr_, reserved_bytes_ != 0 ? reserved_bytes_ : mapped_bytes_);
            if (policy == VmmReleasePolicy::ReleaseToOs) {
                (void)hipDeviceSynchronize();
            }
        } else {
            (void)hipFree(stage_ptr_);
            if (policy == VmmReleasePolicy::ReleaseToOs) {
                hipMemPool_t def_pool = nullptr;
                if (hipDeviceGetDefaultMemPool(&def_pool, device_id_) == hipSuccess && def_pool != nullptr) {
                    (void)hipMemPoolTrimTo(def_pool, 0);
                }
            }
        }
    }
    stage_ptr_ = nullptr;
    mapped_bytes_ = 0;
    reserved_bytes_ = 0;
    requested_bytes_ = 0;
    sub_offset_ = 0;
    stage_is_vmm_ = false;
    alloc_handle_ = hipMemGenericAllocationHandle_t{};
}

void* VmmPool::allocate_aperture(VmmAperture aperture, size_t bytes, std::string* err) {
    const size_t idx = aperture_index(aperture);
    if (idx >= 3u) {
        last_status_ = "vmm_invalid_aperture";
        if (err) *err = last_status_;
        return nullptr;
    }
    if (!initialized_) {
        if (!init(device_id_, allow_fallback_, err)) {
            return nullptr;
        }
    }

    release_aperture(aperture, VmmReleasePolicy::ReleaseToOs);
    if (bytes == 0) {
        return nullptr;
    }

    const size_t huge_gran = vmm_virtual_reserve_alignment(granularity_);
    const VmmHybridPlan plan = vmm_plan_hybrid_64m_2m(bytes, granularity_, huge_gran);
    if (plan.total_mapped_bytes == 0) {
        last_status_ = "vmm_align_overflow";
        if (err) *err = last_status_;
        return nullptr;
    }

    ScopedHipDevice dev_guard(device_id_);

    if (using_vmm_) {
        const hipMemAllocationProp prop = make_vmm_prop(device_id_);
        const size_t total_slabs = plan.huge_64m_count + plan.tail_2m_count;
        std::vector<VmmSlab> slabs;
        std::vector<uint8_t> from_warm;
        slabs.reserve(total_slabs);
        from_warm.reserve(total_slabs);

        hipError_t st = hipSuccess;
        auto acquire_slab = [&](size_t slab_bytes) -> bool {
            for (size_t i = 0; i < warm_slabs_.size(); ++i) {
                if (warm_slabs_[i].bytes == slab_bytes) {
                    slabs.push_back(warm_slabs_[i]);
                    from_warm.push_back(1u);
                    warm_slabs_[i] = warm_slabs_.back();
                    warm_slabs_.pop_back();
                    return true;
                }
            }
            hipMemGenericAllocationHandle_t h{};
            st = hipMemCreate(&h, slab_bytes, &prop, 0);
            if (st != hipSuccess) {
                return false;
            }
            slabs.push_back(VmmSlab{h, slab_bytes});
            from_warm.push_back(0u);
            return true;
        };

        for (size_t i = 0; i < plan.huge_64m_count; ++i) {
            if (!acquire_slab(huge_gran)) {
                break;
            }
        }
        if (st == hipSuccess) {
            for (size_t i = 0; i < plan.tail_2m_count; ++i) {
                if (!acquire_slab(granularity_)) {
                    break;
                }
            }
        }

        void* va_ptr = nullptr;
        size_t reserve_bytes = plan.reserved_bytes;
        bool reserved = false;
        size_t mapped_count = 0;

        if (st == hipSuccess) {
            st = hipMemAddressReserve(&va_ptr, reserve_bytes, huge_gran, nullptr, 0);
            if (st != hipSuccess && reserve_bytes != plan.total_mapped_bytes) {
                reserve_bytes = plan.total_mapped_bytes;
                st = hipMemAddressReserve(&va_ptr, reserve_bytes, huge_gran, nullptr, 0);
            }
            if (st != hipSuccess) {
                reserve_bytes = plan.total_mapped_bytes;
                st = hipMemAddressReserve(&va_ptr, reserve_bytes, granularity_, nullptr, 0);
            }
        }
        if (st == hipSuccess && va_ptr != nullptr) {
            reserved = true;
            auto* base_u8 = static_cast<uint8_t*>(va_ptr);
            size_t map_off = 0;
            for (size_t i = 0; i < slabs.size(); ++i) {
                st = hipMemMap(base_u8 + map_off, slabs[i].bytes, 0, slabs[i].handle, 0);
                if (st != hipSuccess) {
                    break;
                }
                map_off += slabs[i].bytes;
                mapped_count = i + 1u;
            }
        }
        if (st == hipSuccess && va_ptr != nullptr) {
            hipMemAccessDesc access_desc{};
            access_desc.location.type = hipMemLocationTypeDevice;
            access_desc.location.id = device_id_;
            access_desc.flags = hipMemAccessFlagsProtReadWrite;
            st = hipMemSetAccess(va_ptr, plan.total_mapped_bytes, &access_desc, 1);
        }

        if (st == hipSuccess && va_ptr != nullptr) {
            ApertureState& ap = apertures_[idx];
            ap.ptr = static_cast<uint8_t*>(va_ptr);
            ap.mapped_bytes = plan.total_mapped_bytes;
            ap.reserved_bytes = reserve_bytes;
            ap.requested_bytes = bytes;
            ap.is_vmm = true;
            ap.slabs = std::move(slabs);
            last_status_ = "vmm_aperture_mapped";
            return ap.ptr;
        }

        if (mapped_count > 0 && va_ptr != nullptr) {
            auto* base_u8 = static_cast<uint8_t*>(va_ptr);
            size_t off = 0;
            for (size_t i = 0; i < mapped_count; ++i) {
                (void)hipMemUnmap(base_u8 + off, slabs[i].bytes);
                off += slabs[i].bytes;
            }
        }
        if (reserved && va_ptr != nullptr) {
            (void)hipMemAddressFree(va_ptr, reserve_bytes);
        }
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (from_warm[i] != 0u) {
                warm_slabs_.push_back(slabs[i]);
            } else {
                (void)hipMemRelease(slabs[i].handle);
            }
        }

        const char* hip_msg = hipGetErrorString(st);
        last_status_ = std::string("vmm_aperture_map_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (!allow_fallback_) {
            if (err) *err = last_status_;
            return nullptr;
        }
    }

    // Fallback to contiguous hipMalloc
    void* fallback_ptr = nullptr;
    hipError_t mst = hipMalloc(&fallback_ptr, plan.total_mapped_bytes);
    if (mst != hipSuccess || fallback_ptr == nullptr) {
        const char* hip_msg = hipGetErrorString(mst);
        last_status_ = std::string("fallback_aperture_hipMalloc_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (err) *err = last_status_;
        return nullptr;
    }

    ApertureState& ap = apertures_[idx];
    ap.ptr = static_cast<uint8_t*>(fallback_ptr);
    ap.mapped_bytes = plan.total_mapped_bytes;
    ap.reserved_bytes = plan.total_mapped_bytes;
    ap.requested_bytes = bytes;
    ap.is_vmm = false;
    ap.slabs.clear();
    last_status_ = "fallback_aperture_hipMalloc";
    return ap.ptr;
}

void VmmPool::release_aperture(VmmAperture aperture, VmmReleasePolicy policy) {
    const size_t idx = aperture_index(aperture);
    if (idx >= 3u) {
        return;
    }
    ApertureState& ap = apertures_[idx];
    if (ap.ptr != nullptr) {
        ScopedHipDevice dev_guard(device_id_);
        (void)hipDeviceSynchronize();
        if (ap.is_vmm) {
            size_t off = 0;
            for (const VmmSlab& slab : ap.slabs) {
                (void)hipMemUnmap(ap.ptr + off, slab.bytes);
                off += slab.bytes;
            }
            for (const VmmSlab& slab : ap.slabs) {
                if (policy == VmmReleasePolicy::KeepSlabsWarm && slab.bytes > 0) {
                    warm_slabs_.push_back(slab);
                } else {
                    (void)hipMemRelease(slab.handle);
                }
            }
            (void)hipMemAddressFree(ap.ptr, ap.reserved_bytes != 0 ? ap.reserved_bytes : ap.mapped_bytes);
            if (policy == VmmReleasePolicy::ReleaseToOs) {
                (void)hipDeviceSynchronize();
            }
        } else {
            (void)hipFree(ap.ptr);
            if (policy == VmmReleasePolicy::ReleaseToOs) {
                hipMemPool_t def_pool = nullptr;
                if (hipDeviceGetDefaultMemPool(&def_pool, device_id_) == hipSuccess && def_pool != nullptr) {
                    (void)hipMemPoolTrimTo(def_pool, 0);
                }
            }
        }
    }
    ap.ptr = nullptr;
    ap.mapped_bytes = 0;
    ap.reserved_bytes = 0;
    ap.requested_bytes = 0;
    ap.is_vmm = false;
    ap.slabs.clear();
}

void VmmPool::release_warm_slabs() {
    if (!warm_slabs_.empty()) {
        ScopedHipDevice dev_guard(device_id_);
        (void)hipDeviceSynchronize();
        for (const VmmSlab& slab : warm_slabs_) {
            (void)hipMemRelease(slab.handle);
        }
        warm_slabs_.clear();
        (void)hipDeviceSynchronize();
    }
}

void VmmPool::release_to_idle() {
    release_stage(VmmReleasePolicy::ReleaseToOs);
    release_aperture(VmmAperture::Persistent, VmmReleasePolicy::ReleaseToOs);
    release_aperture(VmmAperture::Transient, VmmReleasePolicy::ReleaseToOs);
    release_aperture(VmmAperture::Handoff, VmmReleasePolicy::ReleaseToOs);
    release_warm_slabs();
}

void* VmmPool::aperture_base(VmmAperture aperture) const noexcept {
    const size_t idx = aperture_index(aperture);
    return (idx < 3u) ? apertures_[idx].ptr : nullptr;
}

size_t VmmPool::aperture_mapped_bytes(VmmAperture aperture) const noexcept {
    const size_t idx = aperture_index(aperture);
    return (idx < 3u) ? apertures_[idx].mapped_bytes : 0u;
}

size_t VmmPool::aperture_requested_bytes(VmmAperture aperture) const noexcept {
    const size_t idx = aperture_index(aperture);
    return (idx < 3u) ? apertures_[idx].requested_bytes : 0u;
}

VmmBackendKind VmmPool::backend_kind() const noexcept {
    if (!initialized_) {
        return VmmBackendKind::Uninitialized;
    }
    return using_vmm_ ? VmmBackendKind::Vmm : VmmBackendKind::ContiguousMallocFallback;
}

size_t VmmPool::mapped_total_bytes() const noexcept {
    size_t total = mapped_bytes_;
    for (size_t i = 0; i < 3; ++i) {
        total += apertures_[i].mapped_bytes;
    }
    return total;
}

size_t VmmPool::warm_slab_bytes() const noexcept {
    size_t total = 0;
    for (const VmmSlab& slab : warm_slabs_) {
        total += slab.bytes;
    }
    return total;
}

size_t VmmPool::free_budget_bytes(size_t safety_margin_bytes) const noexcept {
    size_t free_b = 0;
    size_t total_b = 0;
    if (initialized_) {
        ScopedHipDevice dev_guard(device_id_);
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            return 0u;
        }
    } else {
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            return 0u;
        }
    }
    const size_t warm_b = warm_slab_bytes();
    const size_t avail = (warm_b > std::numeric_limits<size_t>::max() - free_b)
        ? std::numeric_limits<size_t>::max()
        : (free_b + warm_b);
    const size_t deduct = (reserved_static_bytes_ > std::numeric_limits<size_t>::max() - safety_margin_bytes)
        ? std::numeric_limits<size_t>::max()
        : (safety_margin_bytes + reserved_static_bytes_);
    return (avail > deduct) ? (avail - deduct) : 0u;
}

void* VmmPool::sub_alloc(size_t bytes, size_t alignment) {
    if (stage_ptr_ == nullptr) {
        return nullptr;
    }
    if (alignment == 0) {
        alignment = 1;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(stage_ptr_);
    if (sub_offset_ > std::numeric_limits<uintptr_t>::max() - base_addr) {
        return nullptr;
    }
    const uintptr_t cur_addr = base_addr + static_cast<uintptr_t>(sub_offset_);
    const uintptr_t rem = cur_addr % static_cast<uintptr_t>(alignment);
    size_t pad = 0;
    if (rem != 0) {
        pad = alignment - static_cast<size_t>(rem);
        if (sub_offset_ > std::numeric_limits<size_t>::max() - pad) {
            return nullptr;
        }
    }
    const size_t aligned = sub_offset_ + pad;
    if (aligned > mapped_bytes_ || bytes > mapped_bytes_ - aligned) {
        return nullptr;
    }
    void* out = stage_ptr_ + aligned;
    sub_offset_ = aligned + bytes;
    return out;
}

void VmmPool::sub_reset(size_t saved_mark) {
    if (saved_mark <= mapped_bytes_) {
        sub_offset_ = saved_mark;
    }
}

} // namespace r9700

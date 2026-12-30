#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

// Standard GFX12 Wave32 launch bounds helpers (guarded by __gfx1201__ for cross-gen portability).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
#define R9700_LAUNCH_BOUNDS_W16 \
    __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#define R9700_LAUNCH_BOUNDS_W12 \
    __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#define R9700_LAUNCH_BOUNDS_W12_512 \
    __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 12)))
#define R9700_LAUNCH_BOUNDS_W10 \
    __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 10)))
#define R9700_LAUNCH_BOUNDS_W8 \
    __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
#define R9700_LAUNCH_BOUNDS_W16
#define R9700_LAUNCH_BOUNDS_W12
#define R9700_LAUNCH_BOUNDS_W12_512
#define R9700_LAUNCH_BOUNDS_W10
#define R9700_LAUNCH_BOUNDS_W8
#endif

namespace r9700 {
namespace cache {

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

#if defined(__HIPCC__)
#define R9700_CACHE_DEVICE __device__ __forceinline__
#else
#define R9700_CACHE_DEVICE inline
#endif

// Wait until at most `Count` global/flat loads remain outstanding (GFX12 s_wait_loadcnt).
template <unsigned Count = 0>
R9700_CACHE_DEVICE void wait_loadcnt() {
#if defined(__gfx1201__)
    static_assert(Count <= 63, "GFX12 s_wait_loadcnt immediate must be in [0, 63]");
    asm volatile("s_wait_loadcnt %0\n" : : "i"(Count) : "memory");
#endif
}

// Wait until at most `Count` LDS operations remain outstanding (GFX12 s_wait_dscnt;
// note: __builtin_amdgcn_s_wait_dscnt is NOT registered in AMD Clang 24).
template <unsigned Count = 0>
R9700_CACHE_DEVICE void wait_dscnt() {
#if defined(__gfx1201__)
    static_assert(Count <= 63, "GFX12 s_wait_dscnt immediate must be in [0, 63]");
    asm volatile("s_wait_dscnt %0\n" : : "i"(Count) : "memory");
#endif
}

// GFX12 split barrier signal/wait & wave priority hints.
R9700_CACHE_DEVICE void barrier_signal_lds() {
#if defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
#else
    __syncthreads();
#endif
}

R9700_CACHE_DEVICE void barrier_wait_lds() {
#if defined(__gfx1201__)
    __builtin_amdgcn_s_barrier_wait(-1);
#endif
}

template <int Prio>
R9700_CACHE_DEVICE void set_wave_prio() {
#if defined(__gfx1201__)
    static_assert(Prio >= 0 && Prio <= 3, "GFX12 s_setprio must be in [0, 3]");
    __builtin_amdgcn_s_setprio(Prio);
#endif
}

// Async (pipelined) streaming weight load: caller MUST invoke wait_loadcnt<N>() before consuming.
// Emits GFX12 `global_load_b128 ... th:TH_LOAD_RT_NT scope:SCOPE_SE` on gfx1201.
R9700_CACHE_DEVICE u32x4 load_b128_stream_weight_async(const void* ptr) {
#if defined(__gfx1201__)
    u32x4 res;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "global_load_b128 %0, %1, off th:TH_LOAD_RT_NT scope:SCOPE_SE\n"
        : "=&v"(res)
        : "v"(addr)
        : "memory");
    return res;
#else
    return *reinterpret_cast<const u32x4*>(ptr);
#endif
}

// Streaming weight load (synchronous, safe-by-default): retain in SE-local GL2, bypass 64 MiB MALL.
// Includes `s_wait_loadcnt 0x0` because LLVM SIInsertWaitcnts does not track inline-asm VMEM loads.
R9700_CACHE_DEVICE u32x4 load_b128_stream_weight(const void* ptr) {
#if defined(__gfx1201__)
    u32x4 res = load_b128_stream_weight_async(ptr);
    wait_loadcnt<0>();
    return res;
#else
    return *reinterpret_cast<const u32x4*>(ptr);
#endif
}

// Async (pipelined) hot activation load: caller MUST invoke wait_loadcnt<N>() before consuming.
// Emits GFX12 `global_load_b128 ... th:TH_LOAD_NT_HT scope:SCOPE_CU` on gfx1201.
R9700_CACHE_DEVICE u32x4 load_b128_hot_act_async(const void* ptr) {
#if defined(__gfx1201__)
    u32x4 res;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "global_load_b128 %0, %1, off th:TH_LOAD_NT_HT scope:SCOPE_CU\n"
        : "=&v"(res)
        : "v"(addr)
        : "memory");
    return res;
#else
    return *reinterpret_cast<const u32x4*>(ptr);
#endif
}

// Hot activation load (synchronous, safe-by-default): bypass L0D, high-priority retain in 64 MiB MALL.
// Includes `s_wait_loadcnt 0x0` because LLVM SIInsertWaitcnts does not track inline-asm VMEM loads.
R9700_CACHE_DEVICE u32x4 load_b128_hot_act(const void* ptr) {
#if defined(__gfx1201__)
    u32x4 res = load_b128_hot_act_async(ptr);
    wait_loadcnt<0>();
    return res;
#else
    return *reinterpret_cast<const u32x4*>(ptr);
#endif
}

// Non-temporal 128-bit load (bypasses caches where supported).
R9700_CACHE_DEVICE u32x4 load_b128_nt(const void* ptr) {
#if defined(__gfx1201__) && defined(__clang__)
    return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
#else
    return *reinterpret_cast<const u32x4*>(ptr);
#endif
}

// Non-temporal 128-bit store (bypasses caches to avoid polluting MALL on final outputs).
R9700_CACHE_DEVICE void store_b128_nt(void* ptr, u32x4 val) {
#if defined(__gfx1201__) && defined(__clang__)
    __builtin_nontemporal_store(val, reinterpret_cast<u32x4*>(ptr));
#else
    *reinterpret_cast<u32x4*>(ptr) = val;
#endif
}

#undef R9700_CACHE_DEVICE

} // namespace cache
} // namespace r9700

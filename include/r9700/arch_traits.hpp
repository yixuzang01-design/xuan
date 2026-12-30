#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace r9700 {
namespace arch {

#if defined(__HIPCC__)
#define R9700_ARCH_DEVICE __device__ __forceinline__
#else
#define R9700_ARCH_DEVICE inline
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define R9700_DEVICE_RDNA3 1
#else
#define R9700_DEVICE_RDNA3 0
#endif

#if defined(__gfx1201__) || defined(__gfx1200__)
#define R9700_DEVICE_RDNA4 1
#else
#define R9700_DEVICE_RDNA4 0
#endif

static constexpr int kWaveSize = 32;
#if R9700_DEVICE_RDNA3
static constexpr int kWgpLdsBytes = 65536;
static constexpr int kVgprAllocGranularity = 24;
#else
static constexpr int kWgpLdsBytes = 131072;
static constexpr int kVgprAllocGranularity = 16;
#endif

using i32x2  = int      __attribute__((ext_vector_type(2)));
using i32x4  = int      __attribute__((ext_vector_type(4)));
using i32x8  = int      __attribute__((ext_vector_type(8)));
using f32x8  = float    __attribute__((ext_vector_type(8)));
using f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using f16x4  = _Float16 __attribute__((ext_vector_type(4)));
using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using s16x16 = short    __attribute__((ext_vector_type(16)));
using bf16x8 = __bf16   __attribute__((ext_vector_type(8)));

// Lightweight LDS workgroup barrier without draining VMEM or issuing buffer_gl0_inv.
R9700_ARCH_DEVICE void lds_barrier() {
#if R9700_DEVICE_RDNA4
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif R9700_DEVICE_RDNA3
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

// Single-wave LDS ordering fence (never uses __syncthreads so divergent waves cannot deadlock).
R9700_ARCH_DEVICE void wave_lds_fence() {
#if R9700_DEVICE_RDNA4
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif R9700_DEVICE_RDNA3
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" ::: "memory");
#endif
}

// Hardened split-barrier: on RDNA3, signal is a pure compiler fence and wait performs
// `s_waitcnt lgkmcnt(0); s_barrier` so early-exit branches cannot race on WAR hazards.
R9700_ARCH_DEVICE void lds_barrier_signal() {
#if R9700_DEVICE_RDNA4
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1" ::: "memory");
#elif R9700_DEVICE_RDNA3
    asm volatile("" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" ::: "memory");
#endif
}

R9700_ARCH_DEVICE void lds_barrier_wait() {
#if R9700_DEVICE_RDNA4
    asm volatile("s_barrier_wait -1" ::: "memory");
#elif R9700_DEVICE_RDNA3
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

R9700_ARCH_DEVICE uint32_t v_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__) && (R9700_DEVICE_RDNA4 || R9700_DEVICE_RDNA3)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    const uint64_t combined = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (i * 8)) & 0xFFu;
        uint32_t b = 0;
        if (idx < 8u) {
            b = static_cast<uint32_t>((combined >> (idx * 8u)) & 0xFFu);
        } else if (idx == 0xCu) {
            b = 0x00u;
        } else {
            b = 0xFFu;
        }
        out |= (b << (i * 8));
    }
    return out;
#endif
}

// WMMA 16x16x16 accumulator row mapping for Wave32:
//   RDNA4 (gfx1201): blocked     m = half * 8 + r
//   RDNA3 (gfx1100): interleaved m = 2 * r + half
R9700_ARCH_DEVICE constexpr int wmma_acc_row(int half, int r) {
#if R9700_DEVICE_RDNA3
    return 2 * r + half;
#else
    return half * 8 + r;
#endif
}

// 0-ULP exact unpack of 4 packed signed int8 bytes -> 4 FP16 lanes (Smooth-V RDNA3 path).
// Exact identity for every x in [-128, 127]:
//   u = x ^ 0x80 = x + 128 in [0, 255]
//   fp16(0x6400 | u) = 1024.0 + u (ULP == 1.0, 0-ULP exact)
//   (1024.0 + x + 128.0) - 1152.0 = x (0-ULP exact)
R9700_ARCH_DEVICE f16x4 unpack_i8x4_to_f16x4(uint32_t packed_i8x4) {
    const uint32_t ux4 = packed_i8x4 ^ 0x80808080u;
    const uint32_t lo_bits = v_perm_b32(0x64646464u, ux4, 0x04010400u);
    const uint32_t hi_bits = v_perm_b32(0x64646464u, ux4, 0x04030402u);
    const f16x2 bias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    f16x2 lo_v;
    f16x2 hi_v;
    __builtin_memcpy(&lo_v, &lo_bits, sizeof(lo_v));
    __builtin_memcpy(&hi_v, &hi_bits, sizeof(hi_v));
    lo_v = lo_v + bias;
    hi_v = hi_v + bias;
    f16x4 out;
    out[0] = lo_v[0];
    out[1] = lo_v[1];
    out[2] = hi_v[0];
    out[3] = hi_v[1];
    return out;
}

R9700_ARCH_DEVICE f16x16 unpack_i8x16_to_f16x16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    const f16x4 v0 = unpack_i8x4_to_f16x4(w0);
    const f16x4 v1 = unpack_i8x4_to_f16x4(w1);
    const f16x4 v2 = unpack_i8x4_to_f16x4(w2);
    const f16x4 v3 = unpack_i8x4_to_f16x4(w3);
    f16x16 out;
    out[0]  = v0[0]; out[1]  = v0[1]; out[2]  = v0[2]; out[3]  = v0[3];
    out[4]  = v1[0]; out[5]  = v1[1]; out[6]  = v1[2]; out[7]  = v1[3];
    out[8]  = v2[0]; out[9]  = v2[1]; out[10] = v2[2]; out[11] = v2[3];
    out[12] = v3[0]; out[13] = v3[1]; out[14] = v3[2]; out[15] = v3[3];
    return out;
}

// Fast 0-ULP biased unpack of 16 pre-biased unsigned bytes u = (i8 + 128) in [1, 255] -> FP16 (i8 + 1152.0).
// Uses ONLY 8x v_perm_b32 (0 v_xor_b32, 0 v_pk_add_f16); the exact +1152.0*l_exact bias is subtracted once in epilogue.
R9700_ARCH_DEVICE f16x16 unpack_u8x16_to_f16x16_biased(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    uint32_t words[8];
    words[0] = v_perm_b32(0x64646464u, w0, 0x04010400u);
    words[1] = v_perm_b32(0x64646464u, w0, 0x04030402u);
    words[2] = v_perm_b32(0x64646464u, w1, 0x04010400u);
    words[3] = v_perm_b32(0x64646464u, w1, 0x04030402u);
    words[4] = v_perm_b32(0x64646464u, w2, 0x04010400u);
    words[5] = v_perm_b32(0x64646464u, w2, 0x04030402u);
    words[6] = v_perm_b32(0x64646464u, w3, 0x04010400u);
    words[7] = v_perm_b32(0x64646464u, w3, 0x04030402u);
    f16x16 out;
    __builtin_memcpy(&out, words, sizeof(out));
    return out;
}

#if defined(__HIP_DEVICE_COMPILE__) && R9700_DEVICE_RDNA3
R9700_ARCH_DEVICE i32x8 wmma_i32_16x16x16_iu8(i32x4 a, i32x4 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// Mixed-sign INT8 (A, signed) x UINT8 (B, unsigned) -> INT32 WMMA for zero-unpack RDNA3 PV.
R9700_ARCH_DEVICE i32x8 wmma_i32_16x16x16_i8_u8(i32x4 a_i8, i32x4 b_u8, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_i8, false, b_u8, c, false);
}

R9700_ARCH_DEVICE f32x8 wmma_f32_16x16x16_f16(f16x16 a, f16x16 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

R9700_ARCH_DEVICE f32x8 wmma_f32_16x16x16_bf16(s16x16 a, s16x16 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
#endif

#undef R9700_ARCH_DEVICE

} // namespace arch
} // namespace r9700

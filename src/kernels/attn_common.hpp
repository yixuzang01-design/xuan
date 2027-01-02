#pragma once
#include "r9700/kernels.hpp"
#include "r9700/arch_traits.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstddef>

namespace r9700::kernels::attn_detail {

using i32x2  = int      __attribute__((ext_vector_type(2)));
using i32x8  = int      __attribute__((ext_vector_type(8)));
using f32x8  = float    __attribute__((ext_vector_type(8)));
using f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using f16x4  = _Float16 __attribute__((ext_vector_type(4)));
using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using bf16x8 = __bf16   __attribute__((ext_vector_type(8)));

static constexpr int32_t kAttnBr     = 64;
static constexpr int32_t kAttnBc     = 64;
static constexpr int32_t kAttnD      = 128;
static constexpr int32_t kStatChunks = 128;
static constexpr float   kLog2E      = 1.44269504088896340736f;
static constexpr float   kFp8Max     = 448.0f;
static constexpr float   kPvTauLog2  = -20.0f; // exp2(-20) < 1e-6 whole-wave PV skip threshold

// RDNA4 (gfx1201) lightweight LDS barrier: waits only on pending DS ops without draining VMEM prefetches
__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier();
#else
    __syncthreads();
#endif
}

// RDNA4 (gfx1201) Split-Barrier helpers (signal immediately after Pair 1 ds_load, wait after Softmax+PV)
__device__ __forceinline__ void lds_barrier_signal_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier_signal();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void lds_barrier_wait_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::lds_barrier_wait();
#else
    // already synchronized in lds_barrier_signal_gfx12 fallback
#endif
}

// Wave-local LDS fence (zero CTA barrier; guarantees DS ops issued by this Wave32 have completed)
__device__ __forceinline__ void wave_lds_fence_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__gfx1100__)
    r9700::arch::wave_lds_fence();
#else
    __threadfence_block();
#endif
}

// Fast RNE FP32x2 -> BF16x2 pack (pure 32-bit VALU + v_perm_b32 on gfx1201, ZERO v_mov_b16_e32)
__device__ __forceinline__ uint32_t pack_2xf32_to_bf16_u32(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
    const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
#else
    return (ra >> 16) | (rb & 0xFFFF0000u);
#endif
}

// Fast RNE FP32x8 -> uint4 (8 x __hip_bfloat16) pack (ZERO v_mov_b16_e32)
__device__ __forceinline__ uint4 pack_8xf32_to_bf16_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    return make_uint4(
        pack_2xf32_to_bf16_u32(v0, v1),
        pack_2xf32_to_bf16_u32(v2, v3),
        pack_2xf32_to_bf16_u32(v4, v5),
        pack_2xf32_to_bf16_u32(v6, v7));
}

// Hardware Wave32 predicate any (zero ds_bpermute)
__device__ __forceinline__ bool wave32_any(bool cond) {
    return __builtin_amdgcn_ballot_w32(cond) != 0u;
}

// Order-preserving float -> FP16 -> uint16 mapping for 2-pass 256-bin radix Top-K
__device__ __forceinline__ uint16_t float_to_ordered_u16(float x) {
    _Float16 h = static_cast<_Float16>(x);
    uint16_t u = __builtin_bit_cast(uint16_t, h);
    return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

__host__ __device__ __forceinline__ size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

// Hardware FP8 E4M3fn pack (2x v_cvt_pk_fp8_f32), verified on gfx1201.
// On RDNA3 (gfx1100) without hardware FP8, packs 4 signed int8 bytes (Smooth-V 1B INT8 path).
__device__ __forceinline__ int pack_4xf32_to_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__gfx1100__)
    auto i8 = [](float x) __attribute__((always_inline)) -> uint32_t {
        int q = static_cast<int>(__builtin_rintf(x));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return static_cast<int>(i8(a) | (i8(b) << 8) | (i8(c) << 16) | (i8(d) << 24));
#else
    a = fminf(fmaxf(a, -kFp8Max), kFp8Max);
    b = fminf(fmaxf(b, -kFp8Max), kFp8Max);
    c = fminf(fmaxf(c, -kFp8Max), kFp8Max);
    d = fminf(fmaxf(d, -kFp8Max), kFp8Max);
#if defined(__gfx1201__) || defined(__gfx1200__)
    int lo;
    asm("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(lo) : "v"(a), "v"(b));
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#else
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#endif
#endif
}

// Non-negative probability FP8 pack (inputs already >= 0 and <= 256.0f <= 448.0f)
__device__ __forceinline__ int pack_4xf32_prob_to_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__gfx1100__)
    (void)a; (void)b; (void)c; (void)d;
    return 0;
#elif defined(__gfx1201__) || defined(__gfx1200__)
    int lo;
    asm("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(lo) : "v"(a), "v"(b));
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#else
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#endif
}

// Hardware cross-half Wave32 lane^16 swap (v_permlanex16_b32, zero ds_bpermute)
__device__ __forceinline__ float swap_half_wave32(float v) {
    int bits = __float_as_int(v);
    int swapped = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    return __int_as_float(swapped);
}

__device__ __forceinline__ int32_t swap_half_wave32_i32(int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    return static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

// Hardware Wave32 all-reduce max (zero ds_bpermute, zero LDS)
__device__ __forceinline__ float wave32_max_f32(float v) {
    int b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, false)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0xfedcba98u, 0x76543210u, false, false)));
    return fmaxf(v, swap_half_wave32(v));
}

__device__ __forceinline__ int32_t wave32_sum_i32(int32_t v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, true);
    uint32_t u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    return v;
}

__device__ __forceinline__ int8_t quant_f32_to_i8(float x) {
    int q = static_cast<int>(__builtin_rintf(x));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ i32x2 lds_load_b64_off(const uint8_t* lds_base, uint32_t byte_off) {
    return *reinterpret_cast<const i32x2*>(lds_base + byte_off);
}

// v0.5.0 Wave 1: KV block-level XOR + (row&8)/(d_row&8) 64-bit half-swap sunk into O(N_kv) preprocess.
// Global k_i8 [H, NK*64, 128] and v_t_fp8 [H, NK, 128, 64] are stored ALREADY preswizzled so
// Dense & Spark main loops perform pure linear uint4 -> LDS writes with zero XOR/swap overhead.
static constexpr bool kAttnKvPreswizzled = true;

__device__ __forceinline__ uint4 preswizzle_k_u4(int32_t row, int32_t c16, uint4 v, int32_t& out_pc) {
    out_pc = c16 ^ (row & 7);
#if defined(__gfx1100__)
    return v;
#else
    return ((row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
#endif
}

__device__ __forceinline__ uint4 preswizzle_vt_u4(int32_t d_row, int32_t c16, uint4 v, int32_t& out_pc) {
    out_pc = c16 ^ ((d_row >> 1) & 3);
#if defined(__gfx1100__)
    return v;
#else
    return ((d_row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
#endif
}

// Pure linear LDS stores (inputs already preswizzled in global k_i8 / v_t_fp8)
__device__ __forceinline__ void store_k_lds(uint4 (&smem_k)[64][8], int32_t row, int32_t pc, uint4 v) {
    smem_k[row][pc] = v;
}

__device__ __forceinline__ i32x2 load_k_lds(
    const uint4 (&smem_k)[64][8], int32_t ks, int32_t idx16, int32_t ds, int32_t half) {
    const int32_t row = ks * 16 + idx16;
    const int32_t pc  = ds ^ (idx16 & 7);
    const int32_t ph  = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(&smem_k[row][pc])[ph];
}

__device__ __forceinline__ void store_vt_lds(uint4 (&smem_vt)[128][4], int32_t d_row, int32_t pc, uint4 v) {
    smem_vt[d_row][pc] = v;
}

__device__ __forceinline__ i32x2 load_vt_lds(
    const uint4 (&smem_vt)[128][4], int32_t dt, int32_t idx16, int32_t ks, int32_t half) {
    const int32_t d_row = dt * 16 + idx16;
    const int32_t pc    = ks ^ ((idx16 >> 1) & 3);
    const int32_t ph    = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(&smem_vt[d_row][pc])[ph];
}

#if defined(__gfx1100__)
__device__ __forceinline__ uint32_t swap_half_wave32_u32(uint32_t u) {
    return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
}

__device__ __forceinline__ uint4 lds_load_b128_gfx11(
    const uint8_t* lds_base, uint32_t byte_off) {
    return *reinterpret_cast<const uint4*>(lds_base + byte_off);
}

__device__ __forceinline__ r9700::arch::i32x4 load_k_lds_off_gfx11(
    const uint8_t* k_stage_ptr, uint32_t byte_off, bool /*swap64*/ = false) {
    const uint4 u = lds_load_b128_gfx11(k_stage_ptr, byte_off);
    r9700::arch::i32x4 out;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ r9700::arch::i32x4 load_k_lds_gfx11(
    const uint4 (&smem_k)[64][8], int32_t ks, int32_t idx16, int32_t ds) {
    const int32_t row = ks * 16 + idx16;
    const int32_t pc  = ds ^ (idx16 & 7);
    const uint4 u     = smem_k[row][pc];
    r9700::arch::i32x4 out;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ r9700::arch::f16x16 load_vt_lds_off_gfx11(
    const uint8_t* vt_stage_ptr, uint32_t byte_off, bool /*swap64*/ = false) {
    const uint4 u = lds_load_b128_gfx11(vt_stage_ptr, byte_off);
    return r9700::arch::unpack_i8x16_to_f16x16(u.x, u.y, u.z, u.w);
}

__device__ __forceinline__ r9700::arch::f16x16 load_vt_lds_gfx11(
    const uint4 (&smem_vt)[128][4], int32_t dt, int32_t idx16, int32_t ks) {
    const int32_t d_row = dt * 16 + idx16;
    const int32_t pc    = ks ^ ((idx16 >> 1) & 3);
    const uint4 u       = smem_vt[d_row][pc];
    return r9700::arch::unpack_i8x16_to_f16x16(u.x, u.y, u.z, u.w);
}

__device__ __forceinline__ r9700::arch::i32x4 load_vt_i8_lds_off_gfx11(
    const uint8_t* vt_stage_ptr, uint32_t byte_off) {
    const uint4 u = lds_load_b128_gfx11(vt_stage_ptr, byte_off);
    r9700::arch::i32x4 out;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

__device__ __forceinline__ r9700::arch::i32x4 load_vt_i8_lds_gfx11(
    const uint4 (&smem_vt)[128][4], int32_t dt, int32_t idx16, int32_t ks) {
    const int32_t d_row = dt * 16 + idx16;
    const int32_t pc    = ks ^ ((idx16 >> 1) & 3);
    const uint4 u       = smem_vt[d_row][pc];
    r9700::arch::i32x4 out;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

// Cooperative int8 -> FP16 unpack directly into bank-conflict-free smem_vt_f16[128][8] (16 KiB).
// Each thread unpacks 16 int8 elements once per CTA instead of every wave unpacking 8x redundantly.
__device__ __forceinline__ void store_vt_f16_lds_gfx11(
    uint4 (&smem_vt_f16)[128][8], int32_t d_row, int32_t pc_in, uint4 v_i8) {
    const int32_t ks = pc_in ^ ((d_row >> 1) & 3);
    const r9700::arch::f16x16 f16 = r9700::arch::unpack_i8x16_to_f16x16(v_i8.x, v_i8.y, v_i8.z, v_i8.w);
    uint4 lo, hi;
    __builtin_memcpy(&lo, reinterpret_cast<const uint8_t*>(&f16) + 0, 16);
    __builtin_memcpy(&hi, reinterpret_cast<const uint8_t*>(&f16) + 16, 16);
    const int32_t sw = d_row & 7;
    smem_vt_f16[d_row][(ks * 2 + 0) ^ sw] = lo;
    smem_vt_f16[d_row][(ks * 2 + 1) ^ sw] = hi;
}

__device__ __forceinline__ r9700::arch::f16x16 load_vt_f16_lds_off_gfx11(
    const uint8_t* vt_f16_base, uint32_t off_lo, uint32_t off_hi) {
    const uint4 lo = lds_load_b128_gfx11(vt_f16_base, off_lo);
    const uint4 hi = lds_load_b128_gfx11(vt_f16_base, off_hi);
    r9700::arch::f16x16 out;
    __builtin_memcpy(reinterpret_cast<uint8_t*>(&out) + 0, &lo, 16);
    __builtin_memcpy(reinterpret_cast<uint8_t*>(&out) + 16, &hi, 16);
    return out;
}

__device__ __forceinline__ r9700::arch::f16x16 load_vt_f16_lds_gfx11(
    const uint4 (&smem_vt_f16)[128][8], int32_t dt, int32_t idx16, int32_t ks) {
    const int32_t d_row = dt * 16 + idx16;
    const int32_t sw    = idx16 & 7;
    const uint4 lo      = smem_vt_f16[d_row][(ks * 2 + 0) ^ sw];
    const uint4 hi      = smem_vt_f16[d_row][(ks * 2 + 1) ^ sw];
    r9700::arch::f16x16 out;
    __builtin_memcpy(reinterpret_cast<uint8_t*>(&out) + 0, &lo, 16);
    __builtin_memcpy(reinterpret_cast<uint8_t*>(&out) + 16, &hi, 16);
    return out;
}

__device__ __forceinline__ uint32_t pack_4xf32_to_u8_u32_gfx11(float a, float b, float c, float d) {
    uint32_t u = __builtin_amdgcn_cvt_pk_u8_f32(a + 0.5f, 0, 0u);
    u = __builtin_amdgcn_cvt_pk_u8_f32(b + 0.5f, 1, u);
    u = __builtin_amdgcn_cvt_pk_u8_f32(c + 0.5f, 2, u);
    u = __builtin_amdgcn_cvt_pk_u8_f32(d + 0.5f, 3, u);
    return u;
}

// Pack Wave32 RDNA3 interleaved probabilities in [0, 255] (half=0: even k; half=1: odd k)
// into sequential k=0..15 uint8x16 (i32x4) replicated on both halves for wmma_i32_16x16x16_i8_u8.
__device__ __forceinline__ r9700::arch::i32x4 pack_prob8_to_u8x16_gfx11(
    float p0, float p1, float p2, float p3,
    float p4, float p5, float p6, float p7,
    int32_t half) {
    const uint32_t u0 = pack_4xf32_to_u8_u32_gfx11(p0, p1, p2, p3);
    const uint32_t u1 = pack_4xf32_to_u8_u32_gfx11(p4, p5, p6, p7);
    const uint32_t o0 = swap_half_wave32_u32(u0);
    const uint32_t o1 = swap_half_wave32_u32(u1);
    const uint32_t e0 = (half == 0) ? u0 : o0;
    const uint32_t d0 = (half == 0) ? o0 : u0;
    const uint32_t e1 = (half == 0) ? u1 : o1;
    const uint32_t d1 = (half == 0) ? o1 : u1;
    uint32_t words[4];
    words[0] = r9700::arch::v_perm_b32(d0, e0, 0x05010400u);
    words[1] = r9700::arch::v_perm_b32(d0, e0, 0x07030602u);
    words[2] = r9700::arch::v_perm_b32(d1, e1, 0x05010400u);
    words[3] = r9700::arch::v_perm_b32(d1, e1, 0x07030602u);
    r9700::arch::i32x4 out;
    __builtin_memcpy(&out, words, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t pack_2xf32_to_f16_u32_gfx11(float a, float b) {
    const r9700::arch::f16x2 v = {static_cast<_Float16>(a), static_cast<_Float16>(b)};
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

// Pack Wave32 RDNA3 interleaved probabilities (half=0: even k=0,2..14; half=1: odd k=1,3..15)
// into full sequential k=0..15 f16x16 replicated on both halves (zero ds_bpermute).
__device__ __forceinline__ r9700::arch::f16x16 pack_prob8_to_f16x16_gfx11(
    float p0, float p1, float p2, float p3,
    float p4, float p5, float p6, float p7,
    int32_t half) {
    const uint32_t u0 = pack_2xf32_to_f16_u32_gfx11(p0, p1);
    const uint32_t u1 = pack_2xf32_to_f16_u32_gfx11(p2, p3);
    const uint32_t u2 = pack_2xf32_to_f16_u32_gfx11(p4, p5);
    const uint32_t u3 = pack_2xf32_to_f16_u32_gfx11(p6, p7);
    const uint32_t o0 = swap_half_wave32_u32(u0);
    const uint32_t o1 = swap_half_wave32_u32(u1);
    const uint32_t o2 = swap_half_wave32_u32(u2);
    const uint32_t o3 = swap_half_wave32_u32(u3);
    const uint32_t e0 = (half == 0) ? u0 : o0;
    const uint32_t d0 = (half == 0) ? o0 : u0;
    const uint32_t e1 = (half == 0) ? u1 : o1;
    const uint32_t d1 = (half == 0) ? o1 : u1;
    const uint32_t e2 = (half == 0) ? u2 : o2;
    const uint32_t d2 = (half == 0) ? o2 : u2;
    const uint32_t e3 = (half == 0) ? u3 : o3;
    const uint32_t d3 = (half == 0) ? o3 : u3;
    uint32_t words[8];
    words[0] = r9700::arch::v_perm_b32(d0, e0, 0x05040100u);
    words[1] = r9700::arch::v_perm_b32(d0, e0, 0x07060302u);
    words[2] = r9700::arch::v_perm_b32(d1, e1, 0x05040100u);
    words[3] = r9700::arch::v_perm_b32(d1, e1, 0x07060302u);
    words[4] = r9700::arch::v_perm_b32(d2, e2, 0x05040100u);
    words[5] = r9700::arch::v_perm_b32(d2, e2, 0x07060302u);
    words[6] = r9700::arch::v_perm_b32(d3, e3, 0x05040100u);
    words[7] = r9700::arch::v_perm_b32(d3, e3, 0x07060302u);
    r9700::arch::f16x16 out;
    __builtin_memcpy(&out, words, sizeof(out));
    return out;
}

// De-interleave RDNA3 WMMA 8x16-bit elements (half=0: {0,2..14}; half=1: {1,3..15})
// into contiguous uint4 (half=0: {0..7}; half=1: {8..15}) via 2x permlanex16 + 4x v_perm_b32.
__device__ __forceinline__ uint4 deinterleave_8xu16_to_u4_gfx11(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, int32_t half) {
    const uint32_t recv0 = swap_half_wave32_u32((half == 0) ? u2 : u0);
    const uint32_t recv1 = swap_half_wave32_u32((half == 0) ? u3 : u1);
    const uint32_t even0 = (half == 0) ? u0 : recv0;
    const uint32_t odd0  = (half == 0) ? recv0 : u2;
    const uint32_t even1 = (half == 0) ? u1 : recv1;
    const uint32_t odd1  = (half == 0) ? recv1 : u3;
    return make_uint4(
        r9700::arch::v_perm_b32(odd0, even0, 0x05040100u),
        r9700::arch::v_perm_b32(odd0, even0, 0x07060302u),
        r9700::arch::v_perm_b32(odd1, even1, 0x05040100u),
        r9700::arch::v_perm_b32(odd1, even1, 0x07060302u));
}
#endif

struct AttnWorkspacePtrs {
    float*    partial_ksum;    // [kStatChunks, H, 128]
    float*    partial_vsum;    // [kStatChunks, H, 128] (Smooth-V)
    float*    partial_vmax;    // [kStatChunks, H, 128] (signed max of V or absmax when !smooth_v)
    float*    partial_vmin;    // [kStatChunks, H, 128] (signed min of V for Smooth-V)
    float*    k_mean;          // [H, 128]
    float*    v_mean;          // [H, 128] (Smooth-V channel mean; 0 when disabled)
    float*    v_scale;         // [H, 128]
    int8_t*   q_i8;            // [H, NQ*64, 128]
    float*    q_scale;         // [H, NQ*64]
    int8_t*   k_i8;            // [H, NK*64, 128]
    float*    k_scale;         // [H, NK]
    uint8_t*  v_t_fp8;         // [H, NK, 128, 64]
    // Sparse-only buffers (non-null when sparse == true)
    float*    q_blk_mean;      // [H, NQ, 128]
    float*    k_blk_mean;      // [H, NK, 128] (centered by k_mean)
    float*    v_blk_sum;       // [H, NK, 128]
    uint16_t* spark_scores;    // [H, NQ, spark_scores_stride] (ordered FP16 uint16)
    uint16_t* spark_exact_idx; // [H, NQ, exact_idx_stride] (NK <= 65535)
    int32_t*  spark_exact_cnt; // [H, NQ] (< 0 sentinel = full dense over all NK blocks)
    float*    spark_tail_ml;   // [H, NQ, 2] -> (m_tail, l_tail)
    float*    spark_tail_o;    // [H, NQ, 128] -> pooled tail numerator
    int32_t   exact_idx_stride    = 0;
    int32_t   spark_scores_stride = 0; // padded to multiple of 8 (>= NK); 0 falls back to NK
    size_t    total_bytes;
};

inline void bind_attn_kv_stats_aux(
    void* kv_stats_aux, int32_t S_kv, int32_t H, int32_t D,
    float*& out_k_blk_mean, float*& out_v_blk_sum, size_t* out_bytes = nullptr) {
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t blk_bytes = align256(
        static_cast<size_t>(H) * nk * static_cast<size_t>(D) * sizeof(float));
    uint8_t* ptr = static_cast<uint8_t*>(kv_stats_aux);
    out_k_blk_mean = ptr ? reinterpret_cast<float*>(ptr) : nullptr;
    out_v_blk_sum  = ptr ? reinterpret_cast<float*>(ptr + blk_bytes) : nullptr;
    if (out_bytes) *out_bytes = blk_bytes * 2ULL;
}

inline AttnWorkspacePtrs bind_attn_kv_workspace(
    void* base, int32_t S_kv, int32_t H, int32_t D, bool sparse,
    void* kv_stats_aux_override = nullptr) {
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t k_s_pad = nk * kAttnBc;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws{};
    ws.partial_ksum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vsum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmax = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmin = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.k_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_scale      = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.k_i8         = static_cast<int8_t*>(alloc(h * k_s_pad * d * sizeof(int8_t)));
    ws.k_scale      = static_cast<float*>(alloc(h * nk * sizeof(float)));
    ws.v_t_fp8      = static_cast<uint8_t*>(alloc(h * nk * d * kAttnBc * sizeof(uint8_t)));
    if (kv_stats_aux_override != nullptr) {
        bind_attn_kv_stats_aux(kv_stats_aux_override, S_kv, H, D, ws.k_blk_mean, ws.v_blk_sum);
    } else if (sparse) {
        ws.k_blk_mean = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.v_blk_sum  = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
    }
    ws.total_bytes = off;
    return ws;
}

inline AttnWorkspacePtrs slice_kv_workspace_head(
    const AttnWorkspacePtrs& kv_ws, int32_t S_kv, int32_t D, int32_t h) {
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t k_s_pad = nk * kAttnBc;
    const size_t hh = static_cast<size_t>(h);
    const size_t d  = static_cast<size_t>(D);
    AttnWorkspacePtrs out = kv_ws;
    out.k_mean     = kv_ws.k_mean     ? (kv_ws.k_mean     + hh * d)                  : nullptr;
    out.v_mean     = kv_ws.v_mean     ? (kv_ws.v_mean     + hh * d)                  : nullptr;
    out.v_scale    = kv_ws.v_scale    ? (kv_ws.v_scale    + hh * d)                  : nullptr;
    out.k_i8       = kv_ws.k_i8       ? (kv_ws.k_i8       + hh * k_s_pad * d)        : nullptr;
    out.k_scale    = kv_ws.k_scale    ? (kv_ws.k_scale    + hh * nk)                 : nullptr;
    out.v_t_fp8    = kv_ws.v_t_fp8    ? (kv_ws.v_t_fp8    + hh * nk * d * kAttnBc)   : nullptr;
    out.k_blk_mean = kv_ws.k_blk_mean ? (kv_ws.k_blk_mean + hh * nk * d)             : nullptr;
    out.v_blk_sum  = kv_ws.v_blk_sum  ? (kv_ws.v_blk_sum  + hh * nk * d)             : nullptr;
    return out;
}

inline AttnWorkspacePtrs slice_q_chunk_workspace_head(
    const AttnWorkspacePtrs& ws, int32_t S_q, int32_t S_kv, int32_t D, int32_t dh) {
    const size_t nq = static_cast<size_t>((S_q + kAttnBr - 1) / kAttnBr);
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t q_s_pad = nq * kAttnBr;
    const size_t hh = static_cast<size_t>(dh);
    const size_t d  = static_cast<size_t>(D);
    const size_t sc_stride = static_cast<size_t>(ws.spark_scores_stride > 0 ? ws.spark_scores_stride : static_cast<int32_t>(nk));
    const size_t ex_stride = static_cast<size_t>(ws.exact_idx_stride > 0 ? ws.exact_idx_stride : static_cast<int32_t>(nk));
    AttnWorkspacePtrs out = slice_kv_workspace_head(ws, S_kv, D, dh);
    out.q_i8            = ws.q_i8            ? (ws.q_i8            + hh * q_s_pad * d)         : nullptr;
    out.q_scale         = ws.q_scale         ? (ws.q_scale         + hh * q_s_pad)             : nullptr;
    out.q_blk_mean      = ws.q_blk_mean      ? (ws.q_blk_mean      + hh * nq * d)              : nullptr;
    out.spark_scores    = ws.spark_scores    ? (ws.spark_scores    + hh * nq * sc_stride)      : nullptr;
    out.spark_exact_idx = ws.spark_exact_idx ? (ws.spark_exact_idx + hh * nq * ex_stride)      : nullptr;
    out.spark_exact_cnt = ws.spark_exact_cnt ? (ws.spark_exact_cnt + hh * nq)                  : nullptr;
    out.spark_tail_ml   = ws.spark_tail_ml   ? (ws.spark_tail_ml   + hh * nq * 2)              : nullptr;
    out.spark_tail_o    = ws.spark_tail_o    ? (ws.spark_tail_o    + hh * nq * d)              : nullptr;
    return out;
}

inline AttnWorkspacePtrs bind_attn_q_chunk_workspace(
    void* q_base, const AttnWorkspacePtrs& kv_ws,
    int32_t max_q_rows, int32_t S_kv, int32_t H, int32_t D, bool sparse,
    int32_t exact_stride_cap = 0)
{
    const size_t nq = static_cast<size_t>((max_q_rows + kAttnBr - 1) / kAttnBr);
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t q_s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(q_base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws = kv_ws;
    ws.q_i8    = static_cast<int8_t*>(alloc(h * q_s_pad * d * sizeof(int8_t)));
    ws.q_scale = static_cast<float*>(alloc(h * q_s_pad * sizeof(float)));
    if (sparse) {
        const int32_t stride = (exact_stride_cap > 0 && static_cast<size_t>(exact_stride_cap) < nk)
                                   ? exact_stride_cap
                                   : static_cast<int32_t>(nk);
        const size_t scores_stride = (nk + 7u) & ~size_t(7u);
        ws.exact_idx_stride    = stride;
        ws.spark_scores_stride = static_cast<int32_t>(scores_stride);
        ws.q_blk_mean          = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
        ws.spark_scores        = static_cast<uint16_t*>(alloc(h * nq * scores_stride * sizeof(uint16_t)));
        ws.spark_exact_idx     = static_cast<uint16_t*>(alloc(h * nq * static_cast<size_t>(stride) * sizeof(uint16_t)));
        ws.spark_exact_cnt     = static_cast<int32_t*>(alloc(h * nq * sizeof(int32_t)));
        ws.spark_tail_ml       = static_cast<float*>(alloc(h * nq * 2 * sizeof(float)));
        ws.spark_tail_o        = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
    } else {
        ws.exact_idx_stride    = 0;
        ws.spark_scores_stride = 0;
    }
    ws.total_bytes = off;
    return ws;
}

inline AttnWorkspacePtrs bind_attn_workspace(
    void* base, int32_t S, int32_t H, int32_t D, bool sparse,
    int32_t exact_stride_cap = 0) {
    const size_t nq = static_cast<size_t>((S + kAttnBr - 1) / kAttnBr);
    const size_t nk = nq;
    const size_t s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws{};
    ws.partial_ksum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vsum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmax = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmin = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.k_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_scale      = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.q_i8         = static_cast<int8_t*>(alloc(h * s_pad * d * sizeof(int8_t)));
    ws.q_scale      = static_cast<float*>(alloc(h * s_pad * sizeof(float)));
    ws.k_i8         = static_cast<int8_t*>(alloc(h * s_pad * d * sizeof(int8_t)));
    ws.k_scale      = static_cast<float*>(alloc(h * nk * sizeof(float)));
    ws.v_t_fp8      = static_cast<uint8_t*>(alloc(h * nk * d * kAttnBc * sizeof(uint8_t)));

    if (sparse) {
        const int32_t stride = (exact_stride_cap > 0 && static_cast<size_t>(exact_stride_cap) < nk)
                                   ? exact_stride_cap
                                   : static_cast<int32_t>(nk);
        const size_t scores_stride = (nk + 7u) & ~size_t(7u);
        ws.exact_idx_stride    = stride;
        ws.spark_scores_stride = static_cast<int32_t>(scores_stride);
        ws.q_blk_mean          = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
        ws.k_blk_mean          = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.v_blk_sum           = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.spark_scores        = static_cast<uint16_t*>(alloc(h * nq * scores_stride * sizeof(uint16_t)));
        ws.spark_exact_idx     = static_cast<uint16_t*>(alloc(h * nq * static_cast<size_t>(stride) * sizeof(uint16_t)));
        ws.spark_exact_cnt     = static_cast<int32_t*>(alloc(h * nq * sizeof(int32_t)));
        ws.spark_tail_ml       = static_cast<float*>(alloc(h * nq * 2 * sizeof(float)));
        ws.spark_tail_o        = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
    } else {
        ws.exact_idx_stride    = 0;
        ws.spark_scores_stride = 0;
    }
    ws.total_bytes = off;
    return ws;
}

// Shared preprocessing entrypoint implemented in attn_dense_wmma.hip
void launch_attn_preprocess(
    const AttnQKVDesc& qkv,
    const AttnWorkspacePtrs& ws,
    int32_t S, int32_t H, int32_t D,
    bool write_block_stats,
    hipStream_t stream,
    int32_t q_row_start = 0,
    bool skip_kv_stats = false,
    bool skip_q = false,
    bool smooth_v = true);

void launch_attn_preprocess_q_only(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t H,
    bool write_block_stats,
    hipStream_t stream);

void launch_attn_dense_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t S_kv_override = 0);

void launch_attn_spark_proxy(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start = 0);

void launch_attn_spark_select(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t qb_diag_offset = 0,
    const float* d_topk_ratio = nullptr,
    int32_t boundary_qb = -1,
    int32_t dense_qb_start = -1,
    int32_t dense_qb_end = -1);

void launch_attn_spark_tail_from_mask(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0);

void launch_attn_spark_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t out_head_offset = 0,
    int32_t out_total_heads = 0,
    int32_t boundary_qb = -1,
    int32_t dense_qb_start = -1,
    int32_t dense_qb_end = -1);

void launch_attn_spark_wmma_main_dense(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t out_head_offset = 0,
    int32_t out_total_heads = 0);

} // namespace r9700::kernels::attn_detail

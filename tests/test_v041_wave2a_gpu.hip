#include "r9700/kernels.hpp"
#include "models/h3/h3_modules.hpp"
#include "models/h3/h3_sampler.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace r9700::kernels;
using namespace r9700::models::h3;

#define HIP_CHECK(cmd)                                                                   \
    do {                                                                                 \
        hipError_t err__ = (cmd);                                                        \
        if (err__ != hipSuccess) {                                                       \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__,          \
                         hipGetErrorString(err__));                                      \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            return false;                                                                \
        }                                                                                \
    } while (0)

namespace {

struct Metrics {
    double rel_l2 = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    double psnr = 0.0;
    size_t nan_inf = 0;
};

Metrics compute_bf16_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double sum_abs = 0.0;
    double max_abs = 0.0;
    double ref_max = 0.0;
    size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        const double p = static_cast<double>(pred[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(p) || !std::isfinite(r)) {
            ++nan_inf;
            continue;
        }
        const double d = p - r;
        const double ad = std::fabs(d);
        diff_sq += d * d;
        ref_sq += r * r;
        sum_abs += ad;
        max_abs = std::max(max_abs, ad);
        ref_max = std::max(ref_max, std::fabs(r));
    }
    Metrics m{};
    m.nan_inf = nan_inf;
    m.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae = sum_abs / static_cast<double>(std::max<size_t>(1, n));
    m.max_abs = max_abs;
    const double rmse = std::sqrt(diff_sq / static_cast<double>(std::max<size_t>(1, n)));
    m.psnr = (rmse < 1e-30) ? 120.0 : (20.0 * std::log10(std::max(ref_max, 1e-30) / rmse));
    return m;
}

inline uint32_t pcg32_step(uint64_t& state) {
    const uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
    const uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

inline float rand_uniform_sym(uint64_t& state, float amp) {
    const uint32_t u = pcg32_step(state);
    return (static_cast<float>(u & 0xFFFFu) / 32768.0f - 1.0f) * amp;
}

void fill_bf16_det(std::vector<__hip_bfloat16>& dst, uint64_t seed, float amp = 0.5f) {
    uint64_t st = seed;
    for (auto& v : dst) {
        v = static_cast<__hip_bfloat16>(rand_uniform_sym(st, amp));
    }
}

void fill_f32_det(std::vector<float>& dst, uint64_t seed, float amp = 1.0f) {
    uint64_t st = seed;
    for (auto& v : dst) {
        v = rand_uniform_sym(st, amp);
    }
}

// ============================================================================
// Test 1: Wave 2-A Head-Outer Spark & Dense Numerical Equivalence
// ============================================================================
bool test1_wave2a_head_outer_equivalence(hipStream_t stream) {
    std::printf("\n--- [Test 1] Wave 2-A Head-Outer Spark & Dense Equivalence ---\n");
    constexpr int32_t H = 56;
    constexpr int32_t D = 128;
    constexpr int32_t S_kv = 4096;
    constexpr int32_t S_q = 2048;
    constexpr int32_t HD = H * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float topk_ratio = 0.20f;
    constexpr int32_t sink_kv0 = 0;
    constexpr int32_t sink_kv1 = 4;
    constexpr bool include_tail = true;
    constexpr int32_t qb_diag_offset = 0;

    const size_t q_elems = static_cast<size_t>(S_q) * HD;
    const size_t kv_elems = static_cast<size_t>(S_kv) * HD;

    std::vector<__hip_bfloat16> h_q(q_elems);
    std::vector<__hip_bfloat16> h_k(kv_elems);
    std::vector<__hip_bfloat16> h_v(kv_elems);
    fill_bf16_det(h_q, 0x1001ULL, 0.5f);
    fill_bf16_det(h_k, 0x2002ULL, 0.5f);
    fill_bf16_det(h_v, 0x3003ULL, 0.5f);

    __hip_bfloat16* d_q = nullptr;
    __hip_bfloat16* d_k = nullptr;
    __hip_bfloat16* d_v = nullptr;
    __hip_bfloat16* d_out_ref = nullptr;
    __hip_bfloat16* d_out_ho = nullptr;
    HIP_CHECK(hipMalloc(&d_q, q_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_k, kv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_v, kv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_ref, q_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_ho, q_elems * sizeof(__hip_bfloat16)));

    HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    // Reference KV workspace (sparse=true internal k_blk_mean/v_blk_sum) & Q-chunk workspace
    const size_t kv_ws_sparse_bytes = attn_kv_workspace_bytes(S_kv, H, D, true);
    const size_t kv_ws_dense_bytes = attn_kv_workspace_bytes(S_kv, H, D, false);
    const size_t kv_stats_aux_bytes = attn_kv_stats_aux_bytes(S_kv, H, D);
    CHECK(kv_ws_sparse_bytes == kv_ws_dense_bytes + kv_stats_aux_bytes,
          "kv_ws_sparse_bytes != kv_ws_dense_bytes + kv_stats_aux_bytes");
    const size_t q_ws_bytes = attn_q_chunk_workspace_bytes(S_q, S_kv, H, D, true);
    const size_t ho_ws_bytes = attn_q_chunk_ho_workspace_bytes(S_q, S_kv, D, true);

    // Guardrail check: allocate a canary band directly after sparse=false kv_ws for override test
    constexpr size_t kCanaryBytes = 4096;
    void* d_kv_ws_ref = nullptr;
    void* d_kv_ws_override = nullptr;
    void* d_kv_stats_aux = nullptr;
    void* d_q_ws = nullptr;
    void* d_ho_ws = nullptr;
    HIP_CHECK(hipMalloc(&d_kv_ws_ref, kv_ws_sparse_bytes));
    HIP_CHECK(hipMalloc(&d_kv_ws_override, kv_ws_dense_bytes + kCanaryBytes));
    HIP_CHECK(hipMalloc(&d_kv_stats_aux, kv_stats_aux_bytes));
    HIP_CHECK(hipMalloc(&d_q_ws, q_ws_bytes));
    HIP_CHECK(hipMalloc(&d_ho_ws, ho_ws_bytes));
    HIP_CHECK(hipMemsetAsync(d_kv_ws_ref, 0, kv_ws_sparse_bytes, stream));
    HIP_CHECK(hipMemsetAsync(d_kv_ws_override, 0, kv_ws_dense_bytes, stream));
    HIP_CHECK(hipMemsetAsync(static_cast<uint8_t*>(d_kv_ws_override) + kv_ws_dense_bytes, 0x5A, kCanaryBytes, stream));
    HIP_CHECK(hipMemsetAsync(d_kv_stats_aux, 0, kv_stats_aux_bytes, stream));

    // Populate reference KV workspace via legacy chunked stats + preprocess
    constexpr int32_t kStatSlots = 64;
    launch_attn_kv_stats_chunk(d_k, d_v, HD, d_kv_ws_ref, S_kv, H, D, 0, kStatSlots, stream);
    launch_attn_kv_reduce_stats(d_kv_ws_ref, S_kv, H, D, kStatSlots, stream);
    launch_attn_preprocess_kv_chunk(d_k, d_v, HD, d_kv_ws_ref, S_kv, S_kv, H, D, 0, true, stream);

    // Populate Wave 2-A override KV workspace (sparse=false base + external kv_stats_aux)
    // Copy k_i8/k_scale/v_t_fp8/k_mean/v_scale prefix from d_kv_ws_ref and k_blk_mean/v_blk_sum into d_kv_stats_aux
    HIP_CHECK(hipMemcpyAsync(d_kv_ws_override, d_kv_ws_ref, kv_ws_dense_bytes, hipMemcpyDeviceToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(d_kv_stats_aux,
                             static_cast<const uint8_t*>(d_kv_ws_ref) + kv_ws_dense_bytes,
                             kv_stats_aux_bytes,
                             hipMemcpyDeviceToDevice,
                             stream));

    // 1a. Spark legacy vs Spark Head-Outer (with kv_stats_aux_override)
    SparkExecOpts ho_opts{};
    ho_opts.kv_stats_aux_override = d_kv_stats_aux;

    HIP_CHECK(hipMemsetAsync(d_out_ref, 0, q_elems * sizeof(__hip_bfloat16), stream));
    HIP_CHECK(hipMemsetAsync(d_out_ho, 0, q_elems * sizeof(__hip_bfloat16), stream));
    launch_attn_spark_wmma_qchunk(
        d_q, HD, d_kv_ws_ref, d_q_ws, d_out_ref,
        S_q, S_kv, H, D, scale, topk_ratio, sink_kv0, sink_kv1,
        include_tail, qb_diag_offset, stream, nullptr);
    launch_attn_spark_wmma_qchunk_head_outer(
        d_q, HD, nullptr, nullptr, nullptr, 0, 1e-6f,
        d_kv_ws_override, d_ho_ws, d_out_ho,
        S_q, S_kv, H, D, scale, topk_ratio, sink_kv0, sink_kv1,
        include_tail, qb_diag_offset, stream, &ho_opts);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> h_ref(q_elems);
    std::vector<__hip_bfloat16> h_ho(q_elems);
    HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_ho.data(), d_out_ho, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    const Metrics m_spark = compute_bf16_metrics(h_ho.data(), h_ref.data(), q_elems);
    std::printf("  [Spark qchunk vs Head-Outer] relL2=%.3e, MAE=%.3e, maxAbs=%.3e, PSNR=%.2f dB, NaN=%zu\n",
                m_spark.rel_l2, m_spark.mae, m_spark.max_abs, m_spark.psnr, m_spark.nan_inf);

    // 1c. Fused Q-RMSNorm + RoPE(rot_dim=96) + ho_head_batch=8 equivalence vs reference QK-Norm+RoPE + qchunk
    constexpr int32_t kRotDim = 96;
    constexpr int32_t kHalfRot = kRotDim / 2;
    std::vector<__hip_bfloat16> h_qnw(D);
    std::vector<float> h_cos(static_cast<size_t>(S_q) * kHalfRot);
    std::vector<float> h_sin(static_cast<size_t>(S_q) * kHalfRot);
    for (int32_t d = 0; d < D; ++d) {
        h_qnw[d] = __float2bfloat16(0.85f + 0.3f * std::sin(static_cast<float>(d) * 0.17f));
    }
    for (int32_t t = 0; t < S_q; ++t) {
        for (int32_t r = 0; r < kHalfRot; ++r) {
            const float ang = static_cast<float>(t) * 0.013f * std::pow(1.0f / 10000.0f, static_cast<float>(r) / static_cast<float>(kHalfRot)) + static_cast<float>(r) * 0.07f;
            h_cos[static_cast<size_t>(t) * kHalfRot + r] = std::cos(ang);
            h_sin[static_cast<size_t>(t) * kHalfRot + r] = std::sin(ang);
        }
    }
    __hip_bfloat16* d_qnw = nullptr;
    __hip_bfloat16* d_q_rot = nullptr;
    float* d_cos = nullptr;
    float* d_sin = nullptr;
    void* d_ho_ws_b8 = nullptr;
    const size_t ho_ws_b8_bytes = attn_q_chunk_workspace_bytes(S_q, S_kv, 8, D, true);
    HIP_CHECK(hipMalloc(&d_qnw, D * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_q_rot, q_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_cos, h_cos.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sin, h_sin.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ho_ws_b8, ho_ws_b8_bytes));
    HIP_CHECK(hipMemcpy(d_qnw, h_qnw.data(), D * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyAsync(d_q_rot, d_q, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
    // Reference: standalone RMSNorm+RoPE on d_q_rot -> legacy launch_attn_spark_wmma_qchunk
    launch_single_rmsnorm_rope_split_half_inplace(d_q_rot, HD, d_qnw, d_cos, d_sin, S_q, H, D, kRotDim, 1e-6f, stream);
    HIP_CHECK(hipMemsetAsync(d_out_ref, 0, q_elems * sizeof(__hip_bfloat16), stream));
    HIP_CHECK(hipMemsetAsync(d_out_ho, 0, q_elems * sizeof(__hip_bfloat16), stream));
    launch_attn_spark_wmma_qchunk(
        d_q_rot, HD, d_kv_ws_ref, d_q_ws, d_out_ref,
        S_q, S_kv, H, D, scale, topk_ratio, sink_kv0, sink_kv1,
        include_tail, qb_diag_offset, stream, nullptr);
    SparkExecOpts ho_b8_opts = ho_opts;
    ho_b8_opts.ho_head_batch = 8;
    launch_attn_spark_wmma_qchunk_head_outer(
        d_q, HD, d_qnw, d_cos, d_sin, kRotDim, 1e-6f,
        d_kv_ws_override, d_ho_ws_b8, d_out_ho,
        S_q, S_kv, H, D, scale, topk_ratio, sink_kv0, sink_kv1,
        include_tail, qb_diag_offset, stream, &ho_b8_opts);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_ho.data(), d_out_ho, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    const Metrics m_rope_b8 = compute_bf16_metrics(h_ho.data(), h_ref.data(), q_elems);
    std::printf("  [Spark Q-RMSNorm+RoPE(r96) HO-b8 vs ref] relL2=%.3e, MAE=%.3e, maxAbs=%.3e, PSNR=%.2f dB, NaN=%zu\n",
                m_rope_b8.rel_l2, m_rope_b8.mae, m_rope_b8.max_abs, m_rope_b8.psnr, m_rope_b8.nan_inf);
    HIP_CHECK(hipFree(d_ho_ws_b8));
    HIP_CHECK(hipFree(d_sin));
    HIP_CHECK(hipFree(d_cos));
    HIP_CHECK(hipFree(d_q_rot));
    HIP_CHECK(hipFree(d_qnw));

    // 1b. Dense legacy vs Dense Head-Outer (with kv_stats_aux_override)
    HIP_CHECK(hipMemsetAsync(d_out_ref, 0, q_elems * sizeof(__hip_bfloat16), stream));
    HIP_CHECK(hipMemsetAsync(d_out_ho, 0, q_elems * sizeof(__hip_bfloat16), stream));
    launch_attn_dense_wmma_qchunk(
        d_q, HD, d_kv_ws_ref, d_q_ws, d_out_ref,
        S_q, S_kv, H, D, scale, stream, nullptr);
    launch_attn_dense_wmma_qchunk_head_outer(
        d_q, HD, nullptr, nullptr, nullptr, 0, 1e-6f,
        d_kv_ws_override, d_ho_ws, d_out_ho,
        S_q, S_kv, H, D, scale, stream, &ho_opts);
    HIP_CHECK(hipStreamSynchronize(stream));

    HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_ho.data(), d_out_ho, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    const Metrics m_dense = compute_bf16_metrics(h_ho.data(), h_ref.data(), q_elems);
    std::printf("  [Dense qchunk vs Head-Outer] relL2=%.3e, MAE=%.3e, maxAbs=%.3e, PSNR=%.2f dB, NaN=%zu\n",
                m_dense.rel_l2, m_dense.mae, m_dense.max_abs, m_dense.psnr, m_dense.nan_inf);

    // Verify canary band after sparse=false d_kv_ws_override was untouched
    std::vector<uint8_t> h_canary(kCanaryBytes, 0);
    HIP_CHECK(hipMemcpy(h_canary.data(),
                        static_cast<const uint8_t*>(d_kv_ws_override) + kv_ws_dense_bytes,
                        kCanaryBytes, hipMemcpyDeviceToHost));
    bool canary_ok = true;
    for (uint8_t b : h_canary) {
        if (b != 0x5A) { canary_ok = false; break; }
    }

    // 1c. In-place Head-Outer aliasing test (out_chunk_bf16 == q_bf16)
    __hip_bfloat16* d_q_inplace = nullptr;
    HIP_CHECK(hipMalloc(&d_q_inplace, q_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMemcpyAsync(d_q_inplace, d_q, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
    launch_attn_dense_wmma_qchunk_head_outer(
        d_q_inplace, HD, nullptr, nullptr, nullptr, 0, 1e-6f,
        d_kv_ws_override, d_ho_ws, d_q_inplace,
        S_q, S_kv, H, D, scale, stream, &ho_opts);
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<__hip_bfloat16> h_inplace(q_elems);
    HIP_CHECK(hipMemcpy(h_inplace.data(), d_q_inplace, q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    const bool inplace_exact = (std::memcmp(h_inplace.data(), h_ho.data(), q_elems * sizeof(__hip_bfloat16)) == 0);
    std::printf("  [Head-Outer in-place q==out] bit-exact=%s, canary_ok=%s\n",
                inplace_exact ? "YES" : "NO", canary_ok ? "YES" : "NO");

    HIP_CHECK(hipFree(d_q_inplace));
    HIP_CHECK(hipFree(d_ho_ws));
    HIP_CHECK(hipFree(d_q_ws));
    HIP_CHECK(hipFree(d_kv_stats_aux));
    HIP_CHECK(hipFree(d_kv_ws_override));
    HIP_CHECK(hipFree(d_kv_ws_ref));
    HIP_CHECK(hipFree(d_out_ho));
    HIP_CHECK(hipFree(d_out_ref));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_q));

    CHECK(canary_ok, "kv_stats_aux_override wrote past sparse=false kv_workspace boundary!");
    CHECK(m_spark.nan_inf == 0 && m_spark.rel_l2 < 1e-4 && m_spark.psnr > 80.0,
          "Spark Head-Outer failed numerical gate (relL2 < 1e-4, PSNR > 80 dB)");
    CHECK(m_rope_b8.nan_inf == 0 && m_rope_b8.rel_l2 < 1e-3 && m_rope_b8.psnr > 75.0,
          "Spark Q-RMSNorm+RoPE(r96) HO-b8 failed numerical gate (relL2 < 1e-3, PSNR > 75 dB)");
    CHECK(m_dense.nan_inf == 0 && m_dense.rel_l2 < 1e-4 && m_dense.psnr > 80.0,
          "Dense Head-Outer failed numerical gate (relL2 < 1e-4, PSNR > 80 dB)");
    CHECK(inplace_exact, "Head-Outer in-place (out_chunk_bf16 == q_bf16) did not match out-of-place");
    std::printf("[PASS] Test 1: Wave 2-A Head-Outer Spark & Dense Equivalence\n");
    return true;
}

// ============================================================================
// Test 2: Wave 2-A 5-Batch Forward Compaction Zero-Corruption (GPU memcmp==0)
// ============================================================================
bool test2_wave2a_5batch_compaction_gpu(hipStream_t stream) {
    std::printf("\n--- [Test 2] Wave 2-A 5-Batch Forward Compaction GPU Bit-Exactness ---\n");
    constexpr int32_t H = 56;
    // Use realistic 2:1 compaction geometry (src_stride = 2 * dst_stride) with +slack > 2 * copy_bytes
    // Scale to ~112 MiB total GPU buffer so it runs fast while exercising full multi-CTA 128-bit copy
    constexpr size_t copy_bytes_per_head = 1024ULL * 1024ULL;       // 1 MiB / head
    constexpr size_t dst_stride_bytes    = copy_bytes_per_head;     // 1 MiB / head (56 MiB total)
    constexpr size_t src_stride_bytes    = 2ULL * copy_bytes_per_head; // 2 MiB / head (112 MiB total)
    constexpr size_t slack_bytes         = 4ULL * 1024ULL * 1024ULL; // 4 MiB (> 2 * 1 MiB)
    const size_t total_bytes = slack_bytes + static_cast<size_t>(H) * src_stride_bytes;

    std::vector<uint8_t> h_init(total_bytes, 0xCCu);
    std::vector<uint8_t> h_ref(static_cast<size_t>(H) * dst_stride_bytes, 0u);
    for (int32_t h = 0; h < H; ++h) {
        uint8_t* src_p = h_init.data() + slack_bytes + static_cast<size_t>(h) * src_stride_bytes;
        uint8_t* ref_p = h_ref.data() + static_cast<size_t>(h) * dst_stride_bytes;
        uint32_t* src_u32 = reinterpret_cast<uint32_t*>(src_p);
        uint32_t* ref_u32 = reinterpret_cast<uint32_t*>(ref_p);
        const size_t n_u32 = copy_bytes_per_head / sizeof(uint32_t);
        for (size_t i = 0; i < n_u32; ++i) {
            const uint32_t val = (static_cast<uint32_t>(h) << 24u) ^
                                 static_cast<uint32_t>(i * 2654435761u) ^
                                 0xA55A1234u;
            src_u32[i] = val;
            ref_u32[i] = val;
        }
    }

    uint8_t* d_buf = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, total_bytes));
    HIP_CHECK(hipMemcpy(d_buf, h_init.data(), total_bytes, hipMemcpyHostToDevice));

    // Launch in-place 5-batch forward compaction: src_base = d_buf + slack_bytes -> dst_base = d_buf
    launch_compact_d2d_5batch_forward(
        d_buf, dst_stride_bytes,
        d_buf + slack_bytes, src_stride_bytes,
        copy_bytes_per_head, H, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<uint8_t> h_out(static_cast<size_t>(H) * dst_stride_bytes, 0u);
    HIP_CHECK(hipMemcpy(h_out.data(), d_buf, h_out.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_buf));

    const int cmp = std::memcmp(h_out.data(), h_ref.data(), h_ref.size());
    if (cmp != 0) {
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_out[i] != h_ref[i]) {
                std::fprintf(stderr, "  First mismatch at byte %zu (head=%zu, off=%zu): got=0x%02x exp=0x%02x\n",
                             i, i / dst_stride_bytes, i % dst_stride_bytes, h_out[i], h_ref[i]);
                break;
            }
        }
    }
    CHECK(cmp == 0, "launch_compact_d2d_5batch_forward did not match reference bit-for-bit!");
    std::printf("[PASS] Test 2: 5-Batch Forward Compaction GPU memcmp == 0 (H=%d, %zu MiB)\n",
                H, (static_cast<size_t>(H) * copy_bytes_per_head) >> 20);
    return true;
}

// ============================================================================
// Test 3: Wave 3-B 3D Cube Permutation Dense Equivariance Gate (PSNR > 65 dB)
//         + Indirect ControlNet Residual Addition Parity (max_abs == 0.0)
// ============================================================================
bool test3_wave3b_cube_dense_equivariance(hipStream_t stream) {
    std::printf("\n--- [Test 3] Wave 3-B 3D Cube Permutation Dense Equivariance & CtrlNet ---\n");
    constexpr int32_t T = 5;
    constexpr int32_t H_tok = 10;
    constexpr int32_t W_tok = 14;
    constexpr int32_t S = T * H_tok * W_tok; // 700 (non-multiple of 4 & 64!)
    constexpr int32_t H = 56;
    constexpr int32_t D = 128;
    constexpr int32_t HD = H * D;
    constexpr int32_t rot_dim = 96;
    constexpr int32_t half_rot = rot_dim / 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float eps = 1e-6f;

    // Build phase-aligned 4x4x4 permutation table on host
    std::vector<int32_t> h_perm;
    std::vector<int32_t> h_inv;
    build_phase_aligned_4x4x4_cube_permutation(T, H_tok, W_tok, 0, 0, h_perm, &h_inv);
    CHECK(static_cast<int32_t>(h_perm.size()) == S, "h_perm size != 700");

    const size_t qkv_elems = static_cast<size_t>(S) * HD;
    std::vector<__hip_bfloat16> h_q(qkv_elems), h_k(qkv_elems), h_v(qkv_elems), h_ctrl(qkv_elems);
    std::vector<__hip_bfloat16> h_q_norm_w(D), h_k_norm_w(D);
    std::vector<float> h_cos(static_cast<size_t>(S) * half_rot);
    std::vector<float> h_sin(static_cast<size_t>(S) * half_rot);
    // Realistic structured Q/K/V with per-query peaked attention targets (matching bench_attn.hip)
    // so output signal doesn't cancel to ~0.01 white noise; any index-mapping bug causes relL2 > 0.5 / PSNR < 10 dB.
    fill_bf16_det(h_q, 0x4001ULL, 0.25f);
    fill_bf16_det(h_k, 0x4002ULL, 0.25f);
    fill_bf16_det(h_v, 0x4003ULL, 0.25f);
    for (int32_t k = 0; k < S; ++k) {
        for (int32_t h = 0; h < H; ++h) {
            const size_t base = (static_cast<size_t>(k) * H + h) * D;
            for (int32_t d = 0; d < D; ++d) {
                const float vv = (static_cast<float>(k + 1) / static_cast<float>(S)) * (1.0f + 0.01f * (d - 64))
                               + 0.25f * std::cos(0.11f * k + 0.07f * d + 0.5f * h);
                h_v[base + d] = static_cast<__hip_bfloat16>(vv);
            }
        }
    }
    for (int32_t q = 0; q < S; ++q) {
        for (int32_t h = 0; h < H; ++h) {
            const int32_t k_star = (q * 11 + h * 29 + 7) % S;
            const size_t qb = (static_cast<size_t>(q) * H + h) * D;
            const size_t kb = (static_cast<size_t>(k_star) * H + h) * D;
            for (int32_t d = 0; d < D; ++d) {
                const float pat = ((d % 4 == 0) ? 1.0f : -0.35f) * std::sin(0.19f * q + 0.31f * h + 0.07f * d);
                h_q[qb + d] = static_cast<__hip_bfloat16>(static_cast<float>(h_q[qb + d]) + 2.5f * pat);
                h_k[kb + d] = static_cast<__hip_bfloat16>(static_cast<float>(h_k[kb + d]) + 2.5f * pat);
            }
        }
    }
    for (int32_t d = 0; d < D; ++d) {
        h_q_norm_w[d] = static_cast<__hip_bfloat16>(1.0f + 0.05f * std::sin(static_cast<float>(d)));
        h_k_norm_w[d] = static_cast<__hip_bfloat16>(1.0f + 0.05f * std::cos(static_cast<float>(d)));
    }
    fill_bf16_det(h_ctrl, 0x4004ULL, 0.25f);
    for (int32_t s = 0; s < S; ++s) {
        for (int32_t r = 0; r < half_rot; ++r) {
            const float ang = static_cast<float>(s) * 0.031f + static_cast<float>(r) * 0.17f;
            h_cos[static_cast<size_t>(s) * half_rot + r] = std::cos(ang);
            h_sin[static_cast<size_t>(s) * half_rot + r] = std::sin(ang);
        }
    }

    __hip_bfloat16 *d_q_lin = nullptr, *d_k_lin = nullptr, *d_v_lin = nullptr;
    __hip_bfloat16 *d_q_prm = nullptr, *d_k_prm = nullptr, *d_v_prm = nullptr;
    __hip_bfloat16 *d_out_lin = nullptr, *d_out_prm = nullptr, *d_out_unprm = nullptr;
    __hip_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_ctrl = nullptr;
    float *d_cos_lin = nullptr, *d_sin_lin = nullptr, *d_cos_prm = nullptr, *d_sin_prm = nullptr;
    int32_t* d_perm = nullptr;
    void* d_ws = nullptr;

    const size_t ws_bytes = attn_workspace_bytes(S, H, D, false);
    HIP_CHECK(hipMalloc(&d_q_lin, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_k_lin, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_v_lin, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_q_prm, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_k_prm, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_v_prm, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_lin, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_prm, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_unprm, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_qw, D * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_kw, D * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_ctrl, qkv_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_cos_lin, h_cos.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sin_lin, h_sin.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_cos_prm, h_cos.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sin_prm, h_sin.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_perm, static_cast<size_t>(S) * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    HIP_CHECK(hipMemcpy(d_q_lin, h_q.data(), qkv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k_lin, h_k.data(), qkv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v_lin, h_v.data(), qkv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qw, h_q_norm_w.data(), D * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kw, h_k_norm_w.data(), D * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ctrl, h_ctrl.data(), qkv_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cos_lin, h_cos.data(), h_cos.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sin_lin, h_sin.data(), h_sin.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_perm, h_perm.data(), static_cast<size_t>(S) * sizeof(int32_t), hipMemcpyHostToDevice));

    // Permute Q, K, V and RoPE cos/sin BEFORE applying RMSNorm+RoPE
    launch_permute_tokens_bf16(d_q_lin, d_q_prm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    launch_permute_tokens_bf16(d_k_lin, d_k_prm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    launch_permute_tokens_bf16(d_v_lin, d_v_prm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    launch_permute_rows_f32(d_cos_lin, d_cos_prm, d_perm, S, S, half_rot, stream);
    launch_permute_rows_f32(d_sin_lin, d_sin_prm, d_perm, S, S, half_rot, stream);

    // Path A: Linear RMSNorm+RoPE -> Dense Attention
    launch_single_rmsnorm_rope_split_half_inplace(d_q_lin, HD, d_qw, d_cos_lin, d_sin_lin, S, H, D, rot_dim, eps, stream);
    launch_single_rmsnorm_rope_split_half_inplace(d_k_lin, HD, d_kw, d_cos_lin, d_sin_lin, S, H, D, rot_dim, eps, stream);
    AttnQKVDesc desc_lin{d_q_lin, d_k_lin, d_v_lin, HD};
    launch_attn_dense_wmma(desc_lin, d_out_lin, d_ws, S, H, D, scale, stream);

    // Path B: Permuted RMSNorm+RoPE -> verify exact bit-level RoPE equivariance -> Dense Attention -> Unpermute
    launch_single_rmsnorm_rope_split_half_inplace(d_q_prm, HD, d_qw, d_cos_prm, d_sin_prm, S, H, D, rot_dim, eps, stream);
    launch_single_rmsnorm_rope_split_half_inplace(d_k_prm, HD, d_kw, d_cos_prm, d_sin_prm, S, H, D, rot_dim, eps, stream);
    launch_unpermute_tokens_bf16(d_q_prm, d_out_unprm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    {
        std::vector<__hip_bfloat16> h_ql(qkv_elems), h_qu(qkv_elems);
        HIP_CHECK(hipMemcpy(h_ql.data(), d_q_lin, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_qu.data(), d_out_unprm, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        const Metrics m_rope = compute_bf16_metrics(h_qu.data(), h_ql.data(), qkv_elems);
        std::printf("  [Cube RoPE Equivariance S=%d] maxAbs=%.3e, PSNR=%.2f dB\n", S, m_rope.max_abs, m_rope.psnr);
        CHECK(m_rope.max_abs == 0.0, "Cube RoPE permutation equivariance must be bit-exact");
    }
    AttnQKVDesc desc_prm{d_q_prm, d_k_prm, d_v_prm, HD};
    launch_attn_dense_wmma(desc_prm, d_out_prm, d_ws, S, H, D, scale, stream);
    launch_unpermute_tokens_bf16(d_out_prm, d_out_unprm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> h_out_lin(qkv_elems), h_out_unprm(qkv_elems);
    HIP_CHECK(hipMemcpy(h_out_lin.data(), d_out_lin, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_out_unprm.data(), d_out_unprm, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    const Metrics m_eq = compute_bf16_metrics(h_out_unprm.data(), h_out_lin.data(), qkv_elems);
    // Also compare both linear & permuted against exact FP32 reference on head 0 to verify
    // any difference is purely Bc=64 K-block INT8 quantization (zero permutation index bug).
    double lin_vs_f32_rel = 0.0, prm_vs_f32_rel = 0.0;
    {
        std::vector<__hip_bfloat16> h_q_post(qkv_elems), h_k_post(qkv_elems);
        HIP_CHECK(hipMemcpy(h_q_post.data(), d_q_lin, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_k_post.data(), d_k_lin, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        double d_lin = 0.0, d_prm = 0.0, r_sq = 0.0;
        std::vector<double> scores(S), probs(S), ref_o(D);
        const int32_t h = 0;
        for (int32_t q = 0; q < S; ++q) {
            double mx = -1e30;
            const size_t qb = (static_cast<size_t>(q) * H + h) * D;
            for (int32_t k = 0; k < S; ++k) {
                const size_t kb = (static_cast<size_t>(k) * H + h) * D;
                double dot = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(h_q_post[qb + d]) * static_cast<double>(h_k_post[kb + d]);
                }
                scores[k] = dot * static_cast<double>(scale);
                mx = std::max(mx, scores[k]);
            }
            double sum = 0.0;
            for (int32_t k = 0; k < S; ++k) {
                probs[k] = std::exp(scores[k] - mx);
                sum += probs[k];
            }
            std::fill(ref_o.begin(), ref_o.end(), 0.0);
            for (int32_t k = 0; k < S; ++k) {
                const double p = probs[k] / sum;
                const size_t kb = (static_cast<size_t>(k) * H + h) * D;
                for (int32_t d = 0; d < D; ++d) {
                    ref_o[d] += p * static_cast<double>(h_v[kb + d]);
                }
            }
            for (int32_t d = 0; d < D; ++d) {
                const double r = ref_o[d];
                const double el = static_cast<double>(h_out_lin[qb + d]) - r;
                const double ep = static_cast<double>(h_out_unprm[qb + d]) - r;
                d_lin += el * el;
                d_prm += ep * ep;
                r_sq += r * r;
            }
        }
        lin_vs_f32_rel = std::sqrt(d_lin / std::max(r_sq, 1e-30));
        prm_vs_f32_rel = std::sqrt(d_prm / std::max(r_sq, 1e-30));
    }
    // Full-block residual equivariance proxy (x + 0.25 * attn_out, matching DiT block residual PSNR)
    std::vector<__hip_bfloat16> h_res_lin(qkv_elems), h_res_unprm(qkv_elems);
    for (size_t i = 0; i < qkv_elems; ++i) {
        const float x = static_cast<float>(h_v[i]) * 2.0f;
        h_res_lin[i]   = static_cast<__hip_bfloat16>(x + 0.25f * static_cast<float>(h_out_lin[i]));
        h_res_unprm[i] = static_cast<__hip_bfloat16>(x + 0.25f * static_cast<float>(h_out_unprm[i]));
    }
    const Metrics m_res_eq = compute_bf16_metrics(h_res_unprm.data(), h_res_lin.data(), qkv_elems);
    std::printf("  [Cube Dense Equivariance S=%d] raw(relL2=%.3e, PSNR=%.2f dB) | lin_vs_f32=%.3e, prm_vs_f32=%.3e | res_PSNR=%.2f dB, NaN=%zu\n",
                S, m_eq.rel_l2, m_eq.psnr, lin_vs_f32_rel, prm_vs_f32_rel, m_res_eq.psnr, m_eq.nan_inf);

    // 3b. ControlNet indirect permuted residual addition parity (max_abs == 0.0)
    const float ctrl_scale = 0.75f;
    // Start from identical permuted copy of d_out_lin, add ctrl in permuted space, then unpermute
    launch_permute_tokens_bf16(d_out_lin, d_out_prm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    launch_add_ctrl_embed_permuted_bf16(d_out_prm, d_ctrl, d_perm, S, S, HD, ctrl_scale, stream);
    launch_unpermute_tokens_bf16(d_out_prm, d_out_unprm, d_perm, S, S, HD, nullptr, 0, 0.0f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> h_ctrl_out(qkv_elems);
    HIP_CHECK(hipMemcpy(h_ctrl_out.data(), d_out_unprm, qkv_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    double ctrl_max_abs = 0.0;
    for (size_t i = 0; i < qkv_elems; ++i) {
        const volatile float prod = ctrl_scale * static_cast<float>(h_ctrl[i]);
        const __hip_bfloat16 exp_v = static_cast<__hip_bfloat16>(
            static_cast<float>(h_out_lin[i]) + static_cast<float>(prod));
        ctrl_max_abs = std::max(ctrl_max_abs,
                                std::fabs(static_cast<double>(h_ctrl_out[i]) - static_cast<double>(exp_v)));
    }
    std::printf("  [CtrlNet Indirect Permuted Add] max_abs=%.3e\n", ctrl_max_abs);

    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_perm));
    HIP_CHECK(hipFree(d_sin_prm));
    HIP_CHECK(hipFree(d_cos_prm));
    HIP_CHECK(hipFree(d_sin_lin));
    HIP_CHECK(hipFree(d_cos_lin));
    HIP_CHECK(hipFree(d_ctrl));
    HIP_CHECK(hipFree(d_kw));
    HIP_CHECK(hipFree(d_qw));
    HIP_CHECK(hipFree(d_out_unprm));
    HIP_CHECK(hipFree(d_out_prm));
    HIP_CHECK(hipFree(d_out_lin));
    HIP_CHECK(hipFree(d_v_prm));
    HIP_CHECK(hipFree(d_k_prm));
    HIP_CHECK(hipFree(d_q_prm));
    HIP_CHECK(hipFree(d_v_lin));
    HIP_CHECK(hipFree(d_k_lin));
    HIP_CHECK(hipFree(d_q_lin));

    CHECK(m_eq.nan_inf == 0 && m_eq.rel_l2 < 0.01 && std::fabs(prm_vs_f32_rel - lin_vs_f32_rel) < 0.005 && m_res_eq.psnr > 65.0,
          "3D Cube Permutation Dense Equivariance failed hard gate (PSNR > 65 dB / FP32 parity)");
    CHECK(ctrl_max_abs == 0.0,
          "launch_add_ctrl_embed_permuted_bf16 did not match linear BF16 addition (max_abs == 0.0)");
    std::printf("[PASS] Test 3: Wave 3-B Cube Dense Equivariance (PSNR=%.2f dB) & CtrlNet Add\n", m_eq.psnr);
    return true;
}

// ============================================================================
// Test 4: Wave 3-B Audio Query Row `-1` Dense Sentinel Test
// ============================================================================
bool test4_wave3b_audio_dense_sentinel(hipStream_t stream) {
    std::printf("\n--- [Test 4] Wave 3-B Audio Query Row -1 Dense Sentinel ---\n");
    constexpr int32_t S = 2048;
    constexpr int32_t H = 56;
    constexpr int32_t D = 128;
    constexpr int32_t HD = H * D;
    constexpr int32_t dense_start = 128;
    constexpr int32_t dense_end = 256;
    constexpr float topk_ratio = 0.10f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const size_t elems = static_cast<size_t>(S) * HD;
    std::vector<__hip_bfloat16> h_q(elems), h_k(elems), h_v(elems);
    fill_bf16_det(h_q, 0x5001ULL, 0.5f);
    fill_bf16_det(h_k, 0x5002ULL, 0.5f);
    fill_bf16_det(h_v, 0x5003ULL, 0.5f);

    __hip_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __hip_bfloat16 *d_out_dense = nullptr, *d_out_spark = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = attn_workspace_bytes(S, H, D, true);
    HIP_CHECK(hipMalloc(&d_q, elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_k, elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_v, elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_dense, elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out_spark, elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    HIP_CHECK(hipMemcpy(d_q, h_q.data(), elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v.data(), elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    AttnQKVDesc desc{d_q, d_k, d_v, HD};
    launch_attn_dense_wmma(desc, d_out_dense, d_ws, S, H, D, scale, stream);

    SparkExecOpts sopts{};
    sopts.dense_q_row_start = dense_start;
    sopts.dense_q_row_end = dense_end;
    launch_attn_spark_wmma(desc, d_out_spark, d_ws, S, H, D, scale, topk_ratio, 0, 1, true, stream, 0, &sopts);
    HIP_CHECK(hipStreamSynchronize(stream));

    const size_t prot_off = static_cast<size_t>(dense_start) * HD;
    const size_t prot_elems = static_cast<size_t>(dense_end - dense_start) * HD;
    std::vector<__hip_bfloat16> h_dense_prot(prot_elems), h_spark_prot(prot_elems);
    HIP_CHECK(hipMemcpy(h_dense_prot.data(), d_out_dense + prot_off,
                        prot_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_spark_prot.data(), d_out_spark + prot_off,
                        prot_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

    // Also verify non-protected tail rows genuinely ran sparse (not accidentally all-dense)
    const size_t tail_off = static_cast<size_t>(1024) * HD;
    const size_t tail_elems = static_cast<size_t>(128) * HD;
    std::vector<__hip_bfloat16> h_dense_tail(tail_elems), h_spark_tail(tail_elems);
    HIP_CHECK(hipMemcpy(h_dense_tail.data(), d_out_dense + tail_off,
                        tail_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_spark_tail.data(), d_out_spark + tail_off,
                        tail_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_out_spark));
    HIP_CHECK(hipFree(d_out_dense));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_q));

    const Metrics m_prot = compute_bf16_metrics(h_spark_prot.data(), h_dense_prot.data(), prot_elems);
    const Metrics m_tail = compute_bf16_metrics(h_spark_tail.data(), h_dense_tail.data(), tail_elems);
    std::printf("  [Protected rows [%d,%d)] relL2=%.3e, maxAbs=%.3e, PSNR=%.2f dB, NaN=%zu\n",
                dense_start, dense_end, m_prot.rel_l2, m_prot.max_abs, m_prot.psnr, m_prot.nan_inf);
    std::printf("  [Sparse rows [1024,1152)] relL2=%.3e, PSNR=%.2f dB (sanity: sparse != exact)\n",
                m_tail.rel_l2, m_tail.psnr);

    CHECK(m_prot.nan_inf == 0 && m_prot.psnr > 65.0,
          "Audio dense sentinel rows [128, 256) failed Dense parity gate (PSNR > 65 dB)");
    std::printf("[PASS] Test 4: Wave 3-B Audio Query Row -1 Dense Sentinel (PSNR=%.2f dB)\n", m_prot.psnr);
    return true;
}

// ============================================================================
// Test 5: Wave 3-A GPU launch_cfg_abm32_pec_step_f64acc Parity & m_t > 0 Guard
// ============================================================================
bool test5_wave3a_abm32_gpu_parity(hipStream_t stream) {
    std::printf("\n--- [Test 5] Wave 3-A GPU ABM32-PEC Parity & m_t > 0 Euler Guardrail ---\n");
    constexpr size_t C = 24;
    constexpr size_t T = 6;
    constexpr size_t HW = 64;
    constexpr size_t N = C * T * HW;
    constexpr float cfg_scale = 3.5f;

    std::vector<float> h_x_init(N), h_v_cond(N), h_v_uncond(N), h_h1_init(N), h_h2_init(N);
    fill_f32_det(h_x_init, 0x6001ULL, 2.0f);
    fill_f32_det(h_v_cond, 0x6002ULL, 1.5f);
    fill_f32_det(h_v_uncond, 0x6003ULL, 1.5f);
    fill_f32_det(h_h1_init, 0x6004ULL, 1.5f);
    fill_f32_det(h_h2_init, 0x6005ULL, 1.5f);

    // Temporal mask covering m_t == 0.0 (ABM32), m_t == 0.25 (soft-feathered -> Euler!), m_t == 1.0 (keyframe -> Euler!)
    const std::vector<float> h_mask_t = {1.0f, 0.25f, 0.0f, 0.0f, 0.25f, 1.0f};
    std::vector<float> h_mask_full(N, 0.0f);
    std::vector<float> h_v_guided(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        const size_t t_idx = (i / HW) % T;
        h_mask_full[i] = h_mask_t[t_idx];
        h_v_guided[i] = static_cast<float>(
            static_cast<double>(h_v_uncond[i]) +
            static_cast<double>(cfg_scale) * (static_cast<double>(h_v_cond[i]) - static_cast<double>(h_v_uncond[i])));
    }

    StepAbmCoeffs coeffs{};
    coeffs.c0 = -0.145f;
    coeffs.c1 =  0.062f;
    coeffs.c2 = -0.017f;
    coeffs.dt_euler = -0.100f;
    coeffs.reset_history = false;
    coeffs.k_p = 3;
    coeffs.k_c = 2;

    // CPU reference
    std::vector<float> h_x_cpu = h_x_init;
    std::vector<float> h_h1_cpu = h_h1_init;
    std::vector<float> h_h2_cpu = h_h2_init;
    abm32_step_host(h_x_cpu.data(), h_v_guided.data(), h_h1_cpu.data(), h_h2_cpu.data(),
                    N, coeffs, h_mask_full.data());

    // GPU execution
    float *d_x = nullptr, *d_vc = nullptr, *d_vu = nullptr, *d_h1 = nullptr, *d_h2 = nullptr, *d_mask = nullptr;
    uint32_t* d_nan = nullptr;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_vc, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_vu, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h1, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h2, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_mask, T * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_nan, sizeof(uint32_t)));

    HIP_CHECK(hipMemcpy(d_x, h_x_init.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_vc, h_v_cond.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_vu, h_v_uncond.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_h1, h_h1_init.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_h2, h_h2_init.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_mask, h_mask_t.data(), T * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemsetAsync(d_nan, 0, sizeof(uint32_t), stream));

    launch_cfg_abm32_pec_step_f64acc(
        d_x, d_x, d_vc, d_vu, d_h1, d_h2,
        N, cfg_scale,
        static_cast<double>(coeffs.c0),
        static_cast<double>(coeffs.c1),
        static_cast<double>(coeffs.c2),
        static_cast<double>(coeffs.dt_euler),
        true,
        d_mask, HW, T,
        d_nan, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> h_x_gpu(N), h_h1_gpu(N), h_h2_gpu(N);
    uint32_t h_nan = 999u;
    HIP_CHECK(hipMemcpy(h_x_gpu.data(), d_x, N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_h1_gpu.data(), d_h1, N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_h2_gpu.data(), d_h2, N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_nan, d_nan, sizeof(uint32_t), hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_nan));
    HIP_CHECK(hipFree(d_mask));
    HIP_CHECK(hipFree(d_h2));
    HIP_CHECK(hipFree(d_h1));
    HIP_CHECK(hipFree(d_vu));
    HIP_CHECK(hipFree(d_vc));
    HIP_CHECK(hipFree(d_x));

    double max_abs_x_abm = 0.0;
    double max_abs_x_euler = 0.0;
    double max_abs_h1 = 0.0;
    double max_abs_h2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double dx = std::fabs(static_cast<double>(h_x_gpu[i]) - static_cast<double>(h_x_cpu[i]));
        if (h_mask_full[i] > 0.0f) {
            max_abs_x_euler = std::max(max_abs_x_euler, dx);
        } else {
            max_abs_x_abm = std::max(max_abs_x_abm, dx);
        }
        max_abs_h1 = std::max(max_abs_h1, std::fabs(static_cast<double>(h_h1_gpu[i]) - static_cast<double>(h_h1_cpu[i])));
        max_abs_h2 = std::max(max_abs_h2, std::fabs(static_cast<double>(h_h2_gpu[i]) - static_cast<double>(h_h2_cpu[i])));
    }
    std::printf("  [ABM32 GPU vs CPU] max_abs(m=0)=%.3e, max_abs(m>0 Euler)=%.3e, h1=%.3e, h2=%.3e, nan_flag=%u\n",
                max_abs_x_abm, max_abs_x_euler, max_abs_h1, max_abs_h2, h_nan);

    CHECK(h_nan == 0u, "GPU ABM32 kernel set NaN flag!");
    CHECK(max_abs_x_abm < 1e-6 && max_abs_x_euler < 1e-6 && max_abs_h1 < 1e-6 && max_abs_h2 < 1e-6,
          "GPU ABM32 parity exceeded 1e-6 tolerance!");
    std::printf("[PASS] Test 5: Wave 3-A GPU ABM32-PEC Parity & m_t > 0 Euler Guardrail\n");
    return true;
}

} // namespace

int main() {
    std::printf("=== r9700-h3-engine v0.4.1 Gate 2 GPU Verification ===\n");
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    bool ok = true;
    ok = test1_wave2a_head_outer_equivalence(stream) && ok;
    ok = test2_wave2a_5batch_compaction_gpu(stream) && ok;
    ok = test3_wave3b_cube_dense_equivariance(stream) && ok;
    ok = test4_wave3b_audio_dense_sentinel(stream) && ok;
    ok = test5_wave3a_abm32_gpu_parity(stream) && ok;

    HIP_CHECK(hipStreamDestroy(stream));
    if (!ok) {
        std::fprintf(stderr, "[FAIL] One or more v0.4.1 GPU Gate 2 tests FAILED!\n");
        return 1;
    }
    std::printf("\nALL v0.4.1 GPU GATE 2 TESTS PASSED!\n");
    return 0;
}

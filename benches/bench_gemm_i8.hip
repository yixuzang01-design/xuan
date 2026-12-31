#include "r9700/kernels.hpp"
#include "r9700/lora_bypass.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/arena.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#if __has_include(<hipblaslt/hipblaslt.h>)
#define R9700_USE_HIPBLASLT 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-copy-with-user-provided-copy"
#include <hipblaslt/hipblaslt.h>
#pragma clang diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK(cmd)                                                              \
    do {                                                                            \
        hipError_t err__ = (cmd);                                                   \
        if (err__ != hipSuccess) {                                                  \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                         hipGetErrorString(err__));                                 \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

struct Metrics {
    double rel_l2 = 0.0;
    double mae = 0.0;
    double psnr = 0.0;
};

Metrics compute_bf16_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double diff_sq = 0.0, ref_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = __bfloat162float(pred[i]);
        double r = __bfloat162float(ref[i]);
        double d = std::abs(p - r);
        diff_sq += d * d;
        ref_sq += r * r;
        sum_abs += d;
        if (std::abs(r) > ref_max) ref_max = std::abs(r);
    }
    Metrics m;
    m.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae = sum_abs / static_cast<double>(n);
    double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

// Compact CPU reference ConvRot + INT8 quantizer for preparing compact test inputs
// (M=3 for adaln_proj, M=64 for out_proj & fc1) without linking T1 convrot_quant.hip.
void cpu_convrot_quant_ref(
    const __hip_bfloat16* x_bf16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    bool apply_silu,
    std::vector<int8_t>& out_q,
    std::vector<float>& out_scale)
{
    out_q.resize(static_cast<size_t>(rows) * cols);
    out_scale.resize(rows);
    auto h4 = [](float& a0, float& a1, float& a2, float& a3) {
        float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
        float s = t0 + t1 + t2 + t3;
        a0 = s - 2.0f * t3;
        a1 = s - 2.0f * t2;
        a2 = s - 2.0f * t1;
        a3 = s - 2.0f * t0;
    };

    std::vector<float> row_buf(cols);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            float v = __bfloat162float(x_bf16[static_cast<size_t>(r) * cols + c]);
            if (apply_silu) v = v / (1.0f + std::exp(-v));
            row_buf[c] = v;
        }
        for (int32_t g = 0; g < cols; g += group_size) {
            float* p = row_buf.data() + g;
            int stages = (group_size == 64) ? 3 : 4;
            int stride = 1;
            for (int st = 0; st < stages; ++st) {
                for (int base = 0; base < group_size; base += stride * 4) {
                    for (int j = 0; j < stride; ++j) {
                        h4(p[base + j], p[base + j + stride], p[base + j + 2 * stride], p[base + j + 3 * stride]);
                    }
                }
                stride *= 4;
            }
            float sc = (group_size == 64) ? 0.125f : 0.0625f;
            for (int i = 0; i < group_size; ++i) p[i] *= sc;
        }
        float mx = 0.0f;
        for (int32_t c = 0; c < cols; ++c) mx = std::max(mx, std::abs(row_buf[c]));
        float rs = std::max(mx / 127.0f, 1e-30f);
        out_scale[r] = rs;
        for (int32_t c = 0; c < cols; ++c) {
            float qf = std::nearbyint(row_buf[c] / rs);
            qf = std::min(std::max(qf, -127.0f), 127.0f);
            out_q[static_cast<size_t>(r) * cols + c] = static_cast<int8_t>(static_cast<int32_t>(qf));
        }
    }
}

void cpu_pack_tiled_a(
    const int8_t* src,
    int32_t M,
    int32_t K,
    std::vector<int8_t>& dst,
    bool preswizzle = false)
{
    const int32_t m_pad = r9700::kernels::tiled_a_padded_rows(M);
    const int32_t num_k_tiles = K / 64;
    dst.assign(static_cast<size_t>(m_pad) * K, 0);
    for (int32_t m = 0; m < M; ++m) {
        const int32_t mb = m / 128;
        const int32_t mi = m % 128;
        const int32_t x16 = (mi >> 2) & 3;
        const bool swap8 = ((mi >> 1) & 1) != 0;
        for (int32_t kb = 0; kb < num_k_tiles; ++kb) {
            const int8_t* row_src = src + static_cast<size_t>(m) * K + kb * 64;
            int8_t* row_dst =
                dst.data() + (static_cast<size_t>(mb) * num_k_tiles + kb) * (128 * 64) + mi * 64;
            if (!preswizzle) {
                std::memcpy(row_dst, row_src, 64);
            } else {
                for (int32_t c16 = 0; c16 < 4; ++c16) {
                    const int32_t pc16 = c16 ^ x16;
                    const int8_t* s16 = row_src + c16 * 16;
                    int8_t* d16 = row_dst + pc16 * 16;
                    if (swap8) {
                        std::memcpy(d16 + 0, s16 + 8, 8);
                        std::memcpy(d16 + 8, s16 + 0, 8);
                    } else {
                        std::memcpy(d16, s16, 16);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t pcg_hash_u32(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// High-entropy zero-mean Gaussian-like (Irwin-Hall) INT8 generator mimicking ConvRot/Hadamard activations
__global__ void fill_hadamard_int8_kernel(uint32_t* dst_u32, size_t n_u32, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_u32) return;
    uint32_t packed = 0u;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        uint32_t h = pcg_hash_u32(static_cast<uint32_t>(idx * 4u + lane) ^ seed);
        // Sum 4 uniform bytes in [0, 255] -> [0, 1020], mean 510; shift and scale to [-127, 127]
        int32_t s = static_cast<int32_t>((h & 0xFFu) + ((h >> 8) & 0xFFu) +
                                         ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu)) - 510;
        int32_t q = s >> 2; // [-127, 127], approx N(0, ~37^2)
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (lane * 8));
    }
    dst_u32[idx] = packed;
}

__global__ void fill_realistic_scales_kernel(float* scales, int32_t M) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= M) return;
    uint32_t h = pcg_hash_u32(static_cast<uint32_t>(idx) ^ 0x51A7E123u);
    float u = static_cast<float>(h & 0xFFFFu) * (1.0f / 65536.0f);
    scales[idx] = 0.008f + 0.012f * u;
}

struct DeviceLinearWeight {
    int8_t* d_raw = nullptr;
    int8_t* d_tiled = nullptr;
    int8_t* d_tiled_preswiz = nullptr;
    float* d_scale = nullptr;
    __hip_bfloat16* d_bias = nullptr;
    r9700::QuantWeightView view_raw{};
    r9700::QuantWeightView view_tiled{};
    r9700::QuantWeightView view_tiled_preswiz{};

    void load(const r9700::SafetensorsMmap& st,
              const std::string& w_key,
              const std::string& s_key,
              const std::string& b_key,
              int16_t group_size,
              bool build_tiled)
    {
        const auto& ew = st.at(w_key);
        const auto& es = st.at(s_key);
        int32_t N = static_cast<int32_t>(ew.shape[0]);
        int32_t K = static_cast<int32_t>(ew.shape[1]);

        HIP_CHECK(hipMalloc(&d_raw, ew.nbytes()));
        HIP_CHECK(hipMemcpy(d_raw, ew.host_ptr, ew.nbytes(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_scale, es.nbytes()));
        HIP_CHECK(hipMemcpy(d_scale, es.host_ptr, es.nbytes(), hipMemcpyHostToDevice));

        if (!b_key.empty() && st.has(b_key)) {
            const auto& eb = st.at(b_key);
            HIP_CHECK(hipMalloc(&d_bias, eb.nbytes()));
            HIP_CHECK(hipMemcpy(d_bias, eb.host_ptr, eb.nbytes(), hipMemcpyHostToDevice));
        }

        view_raw = r9700::QuantWeightView{d_raw, d_scale, d_bias, N, K, group_size, false, false};
        view_tiled = view_raw;
        view_tiled_preswiz = view_raw;
        if (build_tiled) {
            size_t tb = r9700::kernels::tiled_weight_i8_bytes(N, K);
            HIP_CHECK(hipMalloc(&d_tiled, tb));
            r9700::kernels::launch_repack_weight_i8_tiled(d_raw, d_tiled, N, K, nullptr, false);
            HIP_CHECK(hipMalloc(&d_tiled_preswiz, tb));
            r9700::kernels::launch_repack_weight_i8_tiled(d_raw, d_tiled_preswiz, N, K, nullptr, true);
            HIP_CHECK(hipDeviceSynchronize());
            view_tiled.qdata = d_tiled;
            view_tiled.weight_tiled = true;
            view_tiled.weight_preswizzled = false;
            view_tiled_preswiz.qdata = d_tiled_preswiz;
            view_tiled_preswiz.weight_tiled = true;
            view_tiled_preswiz.weight_preswizzled = true;
        }
    }

    void release() {
        if (d_raw) HIP_CHECK(hipFree(d_raw));
        if (d_tiled) HIP_CHECK(hipFree(d_tiled));
        if (d_tiled_preswiz) HIP_CHECK(hipFree(d_tiled_preswiz));
        if (d_scale) HIP_CHECK(hipFree(d_scale));
        if (d_bias) HIP_CHECK(hipFree(d_bias));
        d_raw = d_tiled = d_tiled_preswiz = nullptr;
        d_scale = nullptr;
        d_bias = nullptr;
    }
};

#ifdef R9700_USE_HIPBLASLT
void run_hipblaslt_i8_i32_probe(const DeviceLinearWeight& qkv_w, int32_t M) {
    hipblasLtHandle_t handle;
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
        std::printf("[hipBLASLt Probe] hipblasLtCreate failed, skipping.\n");
        return;
    }

    const int32_t N = qkv_w.view_raw.N;
    const int32_t K = qkv_w.view_raw.K;

    int8_t* d_a = nullptr;
    int32_t* d_c = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 32 * 1024 * 1024;
    HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * K));
    HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(M) * N * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
    HIP_CHECK(hipMemset(d_a, 1, static_cast<size_t>(M) * K));

    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t layA, layB, layC;
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32I, HIP_R_32I);
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    // Column-major view: C_col[N, M] = W_col[K, N]^T * A_col[K, M]
    hipblasLtMatrixLayoutCreate(&layA, HIP_R_8I, K, N, K);
    hipblasLtMatrixLayoutCreate(&layB, HIP_R_8I, K, M, K);
    hipblasLtMatrixLayoutCreate(&layC, HIP_R_32I, N, M, N);

    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    hipblasLtMatmulHeuristicResult_t heur[4];
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(handle, desc, layA, layB, layC, layC, pref, 4, heur, &returned);
    if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
        int32_t alpha = 1, beta = 0;
        for (int w = 0; w < 3; ++w) {
            hipblasLtMatmul(handle, desc, &alpha, qkv_w.d_raw, layA, d_a, layB, &beta, d_c, layC, d_c, layC, &heur[0].algo, d_ws, ws_bytes, nullptr);
        }
        HIP_CHECK(hipDeviceSynchronize());

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        std::vector<float> ts(10);
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipEventRecord(e0, nullptr));
            hipblasLtMatmul(handle, desc, &alpha, qkv_w.d_raw, layA, d_a, layB, &beta, d_c, layC, d_c, layC, &heur[0].algo, d_ws, ws_bytes, nullptr);
            HIP_CHECK(hipEventRecord(e1, nullptr));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[5];
        double tops = (2.0 * M * N * K) / (med * 1e9);
        double c_i32_gb = (static_cast<double>(M) * N * 4.0) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[hipBLASLt I8->I32 Probe] qkv_proj [M=%d, N=%d, K=%d]: Median=%.3f ms (%.1f TOPS), raw I32 buf=%.2f GiB (no fused row/col scale -> BF16)\n",
                    M, N, K, med, tops, c_i32_gb);
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
    } else {
        std::printf("[hipBLASLt I8->I32 Probe] No heuristic algo returned (status=%d, count=%d)\n", static_cast<int>(st), returned);
    }

    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(layA);
    hipblasLtMatrixLayoutDestroy(layB);
    hipblasLtMatrixLayoutDestroy(layC);
    hipblasLtMatmulDescDestroy(desc);
    hipblasLtDestroy(handle);
    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_c));
    HIP_CHECK(hipFree(d_a));
}
#endif

} // namespace

int main() {
    std::printf("=== T2 Bench & Verification: gfx1201 Native Wave32 WMMA INT8 GEMM + GEMV ===\n");

    r9700::SafetensorsMmap st_b0, st_model;
    std::string err;
    if (!st_b0.open("build/oracle_b0_s1024.safetensors", &err)) {
        std::fprintf(stderr, "[FAIL] open oracle_b0_s1024: %s\n", err.c_str());
        return 1;
    }
    const std::string model_path = r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
    if (!st_model.open(model_path, &err)) {
        std::fprintf(stderr, "[FAIL] open model: %s\n", err.c_str());
        return 1;
    }
    r9700::models::h3::H3Config cfg{};
    if (!r9700::models::h3::detect_h3_config(st_model, cfg, &err)) {
        std::fprintf(stderr, "[FAIL] detect_h3_config: %s\n", err.c_str());
        return 1;
    }
    const auto keys = r9700::models::h3::block_keys(0);

    DeviceLinearWeight w_adaln, w_qkv, w_out, w_fc1, w_fc2;
    w_adaln.load(st_model, keys.adaln_weight, keys.adaln_scale, keys.adaln_bias, 64, false);
    w_qkv.load(st_model, keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, 256, true);
    w_out.load(st_model, keys.out_weight, keys.out_scale, keys.out_bias, 256, true);
    w_fc1.load(st_model, keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, 256, true);
    w_fc2.load(st_model, keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, 256, true);

    bool all_pass = true;

    auto check_linear = [&](const char* name,
                            const int8_t* h_aq,
                            const float* h_as,
                            int32_t M,
                            const r9700::QuantWeightView& wv,
                            const std::string& w_key,
                            const std::string& s_key,
                            const std::string& b_key,
                            bool test_tiled_a,
                            const __hip_bfloat16* h_ref_ck,
                            const __hip_bfloat16* h_ref_deq,
                            int32_t M_deq,
                            bool a_preswizzled = false)
    {
        int8_t* d_a = nullptr;
        float* d_as = nullptr;
        __hip_bfloat16* d_out = nullptr;

        if (test_tiled_a) {
            std::vector<int8_t> h_tiled;
            cpu_pack_tiled_a(h_aq, M, wv.K, h_tiled, a_preswizzled);
            HIP_CHECK(hipMalloc(&d_a, h_tiled.size()));
            HIP_CHECK(hipMemcpy(d_a, h_tiled.data(), h_tiled.size(), hipMemcpyHostToDevice));
        } else {
            HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * wv.K));
            HIP_CHECK(hipMemcpy(d_a, h_aq, static_cast<size_t>(M) * wv.K, hipMemcpyHostToDevice));
        }
        HIP_CHECK(hipMalloc(&d_as, M * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_as, h_as, M * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(M) * wv.N * sizeof(__hip_bfloat16)));

        r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, M, test_tiled_a, nullptr,
                                            nullptr, a_preswizzled, 0);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out(static_cast<size_t>(M) * wv.N);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

        // Exact integer GEMM reference on the identical INT8 quantized input (first M_exact rows)
        const int32_t M_exact = std::min(M, 4);
        const auto* hw = static_cast<const int8_t*>(st_model.at(w_key).host_ptr);
        const auto* hws = static_cast<const float*>(st_model.at(s_key).host_ptr);
        const __hip_bfloat16* hb = (!b_key.empty() && st_model.has(b_key))
            ? static_cast<const __hip_bfloat16*>(st_model.at(b_key).host_ptr) : nullptr;
        std::vector<__hip_bfloat16> h_exact(static_cast<size_t>(M_exact) * wv.N);
        for (int32_t n = 0; n < wv.N; ++n) {
            const int8_t* w_row = hw + static_cast<size_t>(n) * wv.K;
            float ws = hws[n];
            float bz = hb ? __bfloat162float(hb[n]) : 0.0f;
            for (int32_t m = 0; m < M_exact; ++m) {
                const int8_t* a_row = h_aq + static_cast<size_t>(m) * wv.K;
                int32_t acc = 0;
                for (int32_t k = 0; k < wv.K; ++k) {
                    acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(w_row[k]);
                }
                h_exact[static_cast<size_t>(m) * wv.N + n] =
                    __float2bfloat16(static_cast<float>(acc) * (h_as[m] * ws) + bz);
            }
        }

        auto m_i8 = compute_bf16_metrics(h_out.data(), h_exact.data(), h_exact.size());
        auto m_ck = compute_bf16_metrics(h_out.data(), h_ref_ck, h_out.size());
        auto m_dq = compute_bf16_metrics(h_out.data(), h_ref_deq, static_cast<size_t>(M_deq) * wv.N);
        std::printf("[%-22s] vs_ExactI8: relL2=%.4e PSNR=%.1f dB | vs_DeqFP32: relL2=%.4e | vs_CK_BF16Act: relL2=%.4e\n",
                    name, m_i8.rel_l2, m_i8.psnr, m_dq.rel_l2, m_ck.rel_l2);
        if (m_i8.rel_l2 >= 3e-3 || m_dq.rel_l2 >= 1.5e-2) {
            all_pass = false;
        }

        HIP_CHECK(hipFree(d_a));
        HIP_CHECK(hipFree(d_as));
        HIP_CHECK(hipFree(d_out));
    };

    // 1. adaln_proj (M=3 GEMV)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("t_emb").host_ptr),
            3, 2688, 64, true, aq, as);
        check_linear("adaln_proj (M=3 GEMV)", aq.data(), as.data(), 3, w_adaln.view_raw,
                     keys.adaln_weight, keys.adaln_scale, keys.adaln_bias, false,
                     static_cast<const __hip_bfloat16*>(st_b0.at("adaln_raw").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("adaln_deq").host_ptr), 3);
    }

    // 2. qkv_proj (M=1024 WMMA, both untiled and tiled A+B)
    {
        const auto* aq = static_cast<const int8_t*>(st_b0.at("norm1_mod_q").host_ptr);
        const auto* as = static_cast<const float*>(st_b0.at("norm1_mod_scale").host_ptr);
        const auto* r_ck = static_cast<const __hip_bfloat16*>(st_b0.at("qkv_out").host_ptr);
        const auto* r_dq = static_cast<const __hip_bfloat16*>(st_b0.at("qkv_deq64").host_ptr);
        check_linear("qkv_proj (raw A+B)", aq, as, 1024, w_qkv.view_raw,
                     keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, false, r_ck, r_dq, 64);
        check_linear("qkv_proj (tiled A+B)", aq, as, 1024, w_qkv.view_tiled,
                     keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, true, r_ck, r_dq, 64);
        check_linear("qkv_proj (preswiz A+B)", aq, as, 1024, w_qkv.view_tiled_preswiz,
                     keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, true, r_ck, r_dq, 64, true);
    }

    // 3. out_proj (M=64 WMMA)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("attn_dense_out").host_ptr),
            64, 7168, 256, false, aq, as);
        check_linear("out_proj (tiled A+B)", aq.data(), as.data(), 64, w_out.view_tiled,
                     keys.out_weight, keys.out_scale, keys.out_bias, true,
                     static_cast<const __hip_bfloat16*>(st_b0.at("out_ck64").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("out_deq64").host_ptr), 64);
    }

    // 4. mlp.fc1 (M=64 WMMA, tiled + preswizzled + paired SwiGLU parity)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("h2_mod64").host_ptr),
            64, 5376, 256, false, aq, as);
        check_linear("mlp.fc1 (tiled A+B)", aq.data(), as.data(), 64, w_fc1.view_tiled,
                     keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, true,
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_out").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_deq64").host_ptr), 64);
        check_linear("mlp.fc1 (preswiz A+B)", aq.data(), as.data(), 64, w_fc1.view_tiled_preswiz,
                     keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, true,
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_out").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_deq64").host_ptr), 64, true);
    }

    // 5. mlp.fc2 (M=1024 WMMA)
    {
        const auto* aq = static_cast<const int8_t*>(st_b0.at("swiglu_q").host_ptr);
        const auto* as = static_cast<const float*>(st_b0.at("swiglu_scale").host_ptr);
        const auto* r_ck = static_cast<const __hip_bfloat16*>(st_b0.at("mlp_out").host_ptr);
        const auto* r_dq = static_cast<const __hip_bfloat16*>(st_b0.at("fc2_deq64").host_ptr);
        check_linear("mlp.fc2 (tiled A+B)", aq, as, 1024, w_fc2.view_tiled,
                     keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, true, r_ck, r_dq, 64);
        check_linear("mlp.fc2 (preswiz A+B)", aq, as, 1024, w_fc2.view_tiled_preswiz,
                     keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, true, r_ck, r_dq, 64, true);
    }

    // 6. R1-3b: launch_gemm_i8_paired_swiglu_bf16 numerical parity vs w_fc1 + SwiGLU
    {
        auto check_paired_swiglu = [&](const char* name,
                                       const int8_t* h_aq,
                                       const float* h_as,
                                       int32_t M,
                                       const r9700::QuantWeightView& wv,
                                       bool test_tiled_a,
                                       bool a_preswizzled,
                                       int64_t out_row_stride_elems,
                                       bool interleaved_gate_up = false)
        {
            const int32_t F = wv.N / 2;
            const int64_t ldc = (out_row_stride_elems > 0) ? out_row_stride_elems : static_cast<int64_t>(F);
            int8_t* d_a = nullptr;
            float* d_as = nullptr;
            __hip_bfloat16* d_fc1 = nullptr;
            __hip_bfloat16* d_mid = nullptr;

            if (test_tiled_a) {
                std::vector<int8_t> h_tiled;
                cpu_pack_tiled_a(h_aq, M, wv.K, h_tiled, a_preswizzled);
                HIP_CHECK(hipMalloc(&d_a, h_tiled.size()));
                HIP_CHECK(hipMemcpy(d_a, h_tiled.data(), h_tiled.size(), hipMemcpyHostToDevice));
            } else {
                HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * wv.K));
                HIP_CHECK(hipMemcpy(d_a, h_aq, static_cast<size_t>(M) * wv.K, hipMemcpyHostToDevice));
            }
            HIP_CHECK(hipMalloc(&d_as, static_cast<size_t>(M) * sizeof(float)));
            HIP_CHECK(hipMemcpy(d_as, h_as, static_cast<size_t>(M) * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMalloc(&d_fc1, static_cast<size_t>(M) * wv.N * sizeof(__hip_bfloat16)));
            HIP_CHECK(hipMalloc(&d_mid, static_cast<size_t>(M) * static_cast<size_t>(ldc) * sizeof(__hip_bfloat16)));
            HIP_CHECK(hipMemset(d_mid, 0, static_cast<size_t>(M) * static_cast<size_t>(ldc) * sizeof(__hip_bfloat16)));

            // Reference 1: separate w_fc1 GEMM -> BF16 -> SwiGLU on host
            const r9700::QuantWeightView& ref_wv = interleaved_gate_up ? w_fc1.view_tiled_preswiz : wv;
            r9700::kernels::launch_gemm_i8_bf16(d_a, ref_wv, d_as, d_fc1, M, test_tiled_a, nullptr,
                                                nullptr, a_preswizzled, 0);
            // Target: fused paired Gate+Up GEMM + SwiGLU
            r9700::kernels::launch_gemm_i8_paired_swiglu_bf16(
                d_a, wv, d_as, d_mid, M, test_tiled_a, nullptr, a_preswizzled, out_row_stride_elems,
                interleaved_gate_up);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> h_fc1(static_cast<size_t>(M) * wv.N);
            std::vector<__hip_bfloat16> h_mid_strided(static_cast<size_t>(M) * static_cast<size_t>(ldc));
            HIP_CHECK(hipMemcpy(h_fc1.data(), d_fc1, h_fc1.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_mid_strided.data(), d_mid, h_mid_strided.size() * sizeof(__hip_bfloat16),
                                hipMemcpyDeviceToHost));

            std::vector<__hip_bfloat16> h_mid(static_cast<size_t>(M) * F);
            std::vector<__hip_bfloat16> h_ref_sep(static_cast<size_t>(M) * F);
            for (int32_t m = 0; m < M; ++m) {
                const __hip_bfloat16* fc1_row = h_fc1.data() + static_cast<size_t>(m) * wv.N;
                const __hip_bfloat16* mid_row = h_mid_strided.data() + static_cast<size_t>(m) * static_cast<size_t>(ldc);
                for (int32_t f = 0; f < F; ++f) {
                    h_mid[static_cast<size_t>(m) * F + f] = mid_row[f];
                    float g = __bfloat162float(fc1_row[f]);
                    float u = __bfloat162float(fc1_row[f + F]);
                    float silu = (g < -80.0f) ? 0.0f : (g / (1.0f + std::exp(-g)));
                    h_ref_sep[static_cast<size_t>(m) * F + f] = __float2bfloat16(silu * u);
                }
            }

            // Reference 2: exact CPU INT8 GEMM -> BF16 -> SwiGLU (first M_exact rows)
            const int32_t M_exact = std::min(M, 4);
            const auto* hw = static_cast<const int8_t*>(st_model.at(keys.fc1_weight).host_ptr);
            const auto* hws = static_cast<const float*>(st_model.at(keys.fc1_scale).host_ptr);
            const __hip_bfloat16* hb = (!keys.fc1_bias.empty() && st_model.has(keys.fc1_bias))
                ? static_cast<const __hip_bfloat16*>(st_model.at(keys.fc1_bias).host_ptr) : nullptr;
            std::vector<__hip_bfloat16> h_exact(static_cast<size_t>(M_exact) * F);
            for (int32_t f = 0; f < F; ++f) {
                const int8_t* wg_row = hw + static_cast<size_t>(f) * wv.K;
                const int8_t* wu_row = hw + static_cast<size_t>(f + F) * wv.K;
                const float wsg = hws[f];
                const float wsu = hws[f + F];
                const float bzg = hb ? __bfloat162float(hb[f]) : 0.0f;
                const float bzu = hb ? __bfloat162float(hb[f + F]) : 0.0f;
                for (int32_t m = 0; m < M_exact; ++m) {
                    const int8_t* a_row = h_aq + static_cast<size_t>(m) * wv.K;
                    int32_t acc_g = 0;
                    int32_t acc_u = 0;
                    for (int32_t k = 0; k < wv.K; ++k) {
                        const int32_t av = static_cast<int32_t>(a_row[k]);
                        acc_g += av * static_cast<int32_t>(wg_row[k]);
                        acc_u += av * static_cast<int32_t>(wu_row[k]);
                    }
                    float g = __bfloat162float(__float2bfloat16(static_cast<float>(acc_g) * (h_as[m] * wsg) + bzg));
                    float u = __bfloat162float(__float2bfloat16(static_cast<float>(acc_u) * (h_as[m] * wsu) + bzu));
                    float silu = (g < -80.0f) ? 0.0f : (g / (1.0f + std::exp(-g)));
                    h_exact[static_cast<size_t>(m) * F + f] = __float2bfloat16(silu * u);
                }
            }

            auto m_sep = compute_bf16_metrics(h_mid.data(), h_ref_sep.data(), h_mid.size());
            auto m_i8  = compute_bf16_metrics(h_mid.data(), h_exact.data(), h_exact.size());
            std::printf("[%-30s] vs_SepFc1SwiGLU: relL2=%.4e PSNR=%.1f dB | vs_ExactI8: relL2=%.4e PSNR=%.1f dB\n",
                        name, m_sep.rel_l2, m_sep.psnr, m_i8.rel_l2, m_i8.psnr);
            if (m_sep.rel_l2 >= 3e-3 || m_i8.rel_l2 >= 3e-3) {
                all_pass = false;
            }

            HIP_CHECK(hipFree(d_a));
            HIP_CHECK(hipFree(d_as));
            HIP_CHECK(hipFree(d_fc1));
            HIP_CHECK(hipFree(d_mid));
        };

        std::vector<int8_t> aq64; std::vector<float> as64;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("h2_mod64").host_ptr),
            64, 5376, 256, false, aq64, as64);
        check_paired_swiglu("paired_swiglu (raw, M=64)", aq64.data(), as64.data(), 64,
                            w_fc1.view_raw, false, false, 0);
        check_paired_swiglu("paired_swiglu (tiled, M=64)", aq64.data(), as64.data(), 64,
                            w_fc1.view_tiled, true, false, 0);
        check_paired_swiglu("paired_swiglu (preswiz, M=64)", aq64.data(), as64.data(), 64,
                            w_fc1.view_tiled_preswiz, true, true, 0);
        check_paired_swiglu("paired_swiglu (fallback M=4)", aq64.data(), as64.data(), 4,
                            w_fc1.view_tiled_preswiz, true, true, 14464);

        // Multi-tile M=1024 parity + padded out_row_stride_elems=14464 (uses real [1024, 5376] quantized input)
        const auto* aq1024 = static_cast<const int8_t*>(st_b0.at("norm1_mod_q").host_ptr);
        const auto* as1024 = static_cast<const float*>(st_b0.at("norm1_mod_scale").host_ptr);
        check_paired_swiglu("paired_swiglu (M=1024,ld=14464)", aq1024, as1024, 1024,
                            w_fc1.view_tiled_preswiz, true, true, 14464);

        // W0-A: 64-col interleaved [Gate_64, Up_64] PairedSwiGLU parity (direct repack + in-place toggle)
        int8_t* d_fc1_ilv = nullptr;
        float* d_fc1_scale_ilv = nullptr;
        __hip_bfloat16* d_fc1_bias_ilv = nullptr;
        const size_t fc1_tb = r9700::kernels::tiled_weight_i8_bytes(w_fc1.view_raw.N, w_fc1.view_raw.K);
        const size_t fc1_sb = static_cast<size_t>(w_fc1.view_raw.N) * sizeof(float);
        const size_t fc1_bb = static_cast<size_t>(w_fc1.view_raw.N) * sizeof(__hip_bfloat16);
        HIP_CHECK(hipMalloc(&d_fc1_ilv, fc1_tb));
        HIP_CHECK(hipMalloc(&d_fc1_scale_ilv, fc1_sb));
        HIP_CHECK(hipMemcpy(d_fc1_scale_ilv, w_fc1.d_scale, fc1_sb, hipMemcpyDeviceToDevice));
        if (w_fc1.d_bias) {
            HIP_CHECK(hipMalloc(&d_fc1_bias_ilv, fc1_bb));
            HIP_CHECK(hipMemcpy(d_fc1_bias_ilv, w_fc1.d_bias, fc1_bb, hipMemcpyDeviceToDevice));
        }
        HIP_CHECK(hipMemcpy(d_fc1_ilv, w_fc1.d_tiled_preswiz, fc1_tb, hipMemcpyDeviceToDevice));
        r9700::kernels::launch_interleave_btiled_gate_up_64_inplace(
            d_fc1_ilv, w_fc1.view_raw.N, w_fc1.view_raw.K, /*inverse=*/false, nullptr,
            d_fc1_scale_ilv, d_fc1_bias_ilv);
        HIP_CHECK(hipDeviceSynchronize());

        // Verify direct repack matches zero-scratch in-place permutation bit-for-bit
        int8_t* d_fc1_dir = nullptr;
        HIP_CHECK(hipMalloc(&d_fc1_dir, fc1_tb));
        r9700::kernels::launch_repack_weight_i8_paired_interleaved(
            w_fc1.d_raw, d_fc1_dir, w_fc1.view_raw.N, w_fc1.view_raw.K, nullptr, true);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int8_t> h_ilv_dir(fc1_tb), h_ilv_inp(fc1_tb);
        HIP_CHECK(hipMemcpy(h_ilv_dir.data(), d_fc1_dir, fc1_tb, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_ilv_inp.data(), d_fc1_ilv, fc1_tb, hipMemcpyDeviceToHost));
        if (std::memcmp(h_ilv_dir.data(), h_ilv_inp.data(), fc1_tb) != 0) {
            std::fprintf(stderr, "[FAIL] in-place Gate/Up 64-col interleave mismatch vs direct repack!\n");
            all_pass = false;
        } else {
            std::printf("[paired_swiglu_ilv in-place   ] bit-exact match vs direct repack (%.2f MiB)\n",
                        static_cast<double>(fc1_tb) / (1024.0 * 1024.0));
        }
        HIP_CHECK(hipFree(d_fc1_dir));

        r9700::QuantWeightView fc1_ilv_view = w_fc1.view_tiled_preswiz;
        fc1_ilv_view.qdata = d_fc1_ilv;
        fc1_ilv_view.scale = d_fc1_scale_ilv;
        fc1_ilv_view.bias  = d_fc1_bias_ilv;
        check_paired_swiglu("paired_swiglu_ilv (M=64)", aq64.data(), as64.data(), 64,
                            fc1_ilv_view, true, true, 0, true);
        check_paired_swiglu("paired_swiglu_ilv (fb M=4)", aq64.data(), as64.data(), 4,
                            fc1_ilv_view, true, true, 14464, true);
        check_paired_swiglu("paired_swiglu_ilv (M=1024)", aq1024, as1024, 1024,
                            fc1_ilv_view, true, true, 14464, true);

        // PairedSwiGLU + Retired-LDS Multi-LoRA Stage 2 parity + latency check
        {
            const int32_t F = w_fc1.view_raw.N >> 1;
            const int32_t K = w_fc1.view_raw.K;
            constexpr int32_t R_pad = 32;
            auto check_paired_swiglu_lora = [&](const char* name,
                                                const int8_t* h_aq,
                                                const float* h_as,
                                                int32_t M,
                                                const r9700::QuantWeightView& wv,
                                                int64_t out_stride,
                                                bool interleaved,
                                                bool nt_store,
                                                bool bench_latency) {
                const int64_t ldc = (out_stride > 0) ? out_stride : static_cast<int64_t>(F);
                std::vector<int8_t> h_tiled;
                cpu_pack_tiled_a(h_aq, M, K, h_tiled, true);
                int8_t* d_a = nullptr;
                float* d_as = nullptr;
                __hip_bfloat16* d_tmp = nullptr;
                __hip_bfloat16* d_b = nullptr;
                __hip_bfloat16* d_fc1_ref = nullptr;
                __hip_bfloat16* d_mid = nullptr;
                HIP_CHECK(hipMalloc(&d_a, h_tiled.size()));
                HIP_CHECK(hipMemcpy(d_a, h_tiled.data(), h_tiled.size(), hipMemcpyHostToDevice));
                HIP_CHECK(hipMalloc(&d_as, static_cast<size_t>(M) * sizeof(float)));
                HIP_CHECK(hipMemcpy(d_as, h_as, static_cast<size_t>(M) * sizeof(float), hipMemcpyHostToDevice));

                std::vector<__hip_bfloat16> h_tmp(static_cast<size_t>(M) * R_pad);
                std::vector<__hip_bfloat16> h_b(static_cast<size_t>(2 * F) * R_pad);
                for (size_t i = 0; i < h_tmp.size(); ++i) {
                    float v = 0.25f * std::sin(static_cast<float>((i * 17u + 3u) % 997u) * 0.13f);
                    h_tmp[i] = __float2bfloat16(v);
                }
                for (size_t i = 0; i < h_b.size(); ++i) {
                    float v = 0.20f * std::cos(static_cast<float>((i * 31u + 7u) % 1009u) * 0.17f);
                    h_b[i] = __float2bfloat16(v);
                }
                HIP_CHECK(hipMalloc(&d_tmp, h_tmp.size() * sizeof(__hip_bfloat16)));
                HIP_CHECK(hipMemcpy(d_tmp, h_tmp.data(), h_tmp.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
                HIP_CHECK(hipMalloc(&d_b, h_b.size() * sizeof(__hip_bfloat16)));
                HIP_CHECK(hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
                HIP_CHECK(hipMalloc(&d_fc1_ref, static_cast<size_t>(M) * (2 * F) * sizeof(__hip_bfloat16)));
                HIP_CHECK(hipMalloc(&d_mid, static_cast<size_t>(M) * static_cast<size_t>(ldc) * sizeof(__hip_bfloat16)));
                HIP_CHECK(hipMemset(d_mid, 0, static_cast<size_t>(M) * static_cast<size_t>(ldc) * sizeof(__hip_bfloat16)));

                r9700::kernels::GemmFusedLoraDesc ref_lora{d_tmp, d_b, R_pad};
                r9700::kernels::PairedSwiGluLoraDesc paired_lora{
                    d_tmp, d_b, d_b + static_cast<size_t>(F) * R_pad, R_pad};

                r9700::kernels::launch_gemm_i8_bf16_lora(
                    d_a, w_fc1.view_tiled_preswiz, d_as, d_fc1_ref, M, true, nullptr,
                    nullptr, true, 0, &ref_lora, nullptr);
                r9700::kernels::launch_gemm_i8_paired_swiglu_bf16_lora(
                    d_a, wv, d_as, d_mid, M, true, nullptr,
                    true, out_stride, interleaved, nullptr, nt_store, &paired_lora);
                HIP_CHECK(hipDeviceSynchronize());

                std::vector<__hip_bfloat16> h_fc1(static_cast<size_t>(M) * (2 * F));
                std::vector<__hip_bfloat16> h_mid_strided(static_cast<size_t>(M) * static_cast<size_t>(ldc));
                HIP_CHECK(hipMemcpy(h_fc1.data(), d_fc1_ref, h_fc1.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_mid_strided.data(), d_mid, h_mid_strided.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

                double diff_sq = 0.0, pred_sq = 0.0, ref_sq = 0.0, dot = 0.0;
                size_t nan_cnt = 0;
                for (int32_t m = 0; m < M; ++m) {
                    for (int32_t f = 0; f < F; ++f) {
                        const float g = __bfloat162float(h_fc1[static_cast<size_t>(m) * (2 * F) + f]);
                        const float u = __bfloat162float(h_fc1[static_cast<size_t>(m) * (2 * F) + F + f]);
                        const float rf = __bfloat162float(__float2bfloat16((g / (1.0f + std::exp(-g))) * u));
                        const float pf = __bfloat162float(h_mid_strided[static_cast<size_t>(m) * static_cast<size_t>(ldc) + f]);
                        if (!std::isfinite(pf) || !std::isfinite(rf)) {
                            ++nan_cnt;
                            continue;
                        }
                        const double p = static_cast<double>(pf);
                        const double r = static_cast<double>(rf);
                        const double d = p - r;
                        diff_sq += d * d;
                        pred_sq += p * p;
                        ref_sq += r * r;
                        dot += p * r;
                    }
                }
                const double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
                const double cos_sim = dot / std::max(std::sqrt(pred_sq * ref_sq), 1e-30);
                std::printf("[%-30s] vs_GemmLora+SwiGLU: relL2=%.4e cos=%.6f NaN=%zu\n",
                            name, rel_l2, cos_sim, nan_cnt);
                if (nan_cnt != 0 || rel_l2 >= 5e-3 || cos_sim <= 0.9999) {
                    all_pass = false;
                }

                if (bench_latency) {
                    hipEvent_t e0, e1;
                    HIP_CHECK(hipEventCreate(&e0));
                    HIP_CHECK(hipEventCreate(&e1));
                    auto time_med = [&](auto&& fn) -> double {
                        for (int w = 0; w < 3; ++w) fn();
                        HIP_CHECK(hipDeviceSynchronize());
                        std::vector<float> ts(11);
                        for (int i = 0; i < 11; ++i) {
                            HIP_CHECK(hipEventRecord(e0, nullptr));
                            fn();
                            HIP_CHECK(hipEventRecord(e1, nullptr));
                            HIP_CHECK(hipEventSynchronize(e1));
                            HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
                        }
                        std::sort(ts.begin(), ts.end());
                        return static_cast<double>(ts[5]);
                    };
                    const double ms_nolora = time_med([&]() {
                        r9700::kernels::launch_gemm_i8_paired_swiglu_bf16(
                            d_a, wv, d_as, d_mid, M, true, nullptr,
                            true, out_stride, interleaved, nullptr, nt_store);
                    });
                    const double ms_lora = time_med([&]() {
                        r9700::kernels::launch_gemm_i8_paired_swiglu_bf16_lora(
                            d_a, wv, d_as, d_mid, M, true, nullptr,
                            true, out_stride, interleaved, nullptr, nt_store, &paired_lora);
                    });
                    const double ms_sep = time_med([&]() {
                        r9700::kernels::launch_gemm_i8_bf16_lora(
                            d_a, w_fc1.view_tiled_preswiz, d_as, d_fc1_ref, M, true, nullptr,
                            nullptr, true, 0, &ref_lora, nullptr);
                    });
                    std::printf("[PERF %-25s] PairedNoLoRA=%.3f ms  PairedLoRA(R=%d)=%.3f ms (+%.3f ms)  SepGemmLoRA=%.3f ms\n",
                                name, ms_nolora, R_pad, ms_lora, ms_lora - ms_nolora, ms_sep);
                    HIP_CHECK(hipEventDestroy(e0));
                    HIP_CHECK(hipEventDestroy(e1));
                }

                HIP_CHECK(hipFree(d_a));
                HIP_CHECK(hipFree(d_as));
                HIP_CHECK(hipFree(d_tmp));
                HIP_CHECK(hipFree(d_b));
                HIP_CHECK(hipFree(d_fc1_ref));
                HIP_CHECK(hipFree(d_mid));
            };

            check_paired_swiglu_lora("paired_lora (M=1024,non-ilv)", aq1024, as1024, 1024,
                                     w_fc1.view_tiled_preswiz, 14464, false, false, false);
            check_paired_swiglu_lora("paired_lora (M=1024,ilv,nt)", aq1024, as1024, 1024,
                                     fc1_ilv_view, 14464, true, true, true);
            check_paired_swiglu_lora("paired_lora (fb M=4,ilv)", aq64.data(), as64.data(), 4,
                                     fc1_ilv_view, 14464, true, false, false);
        }

        HIP_CHECK(hipFree(d_fc1_ilv));
        HIP_CHECK(hipFree(d_fc1_scale_ilv));
        if (d_fc1_bias_ilv) HIP_CHECK(hipFree(d_fc1_bias_ilv));
    }

    // Benchmark adaln_proj GEMV (M=3)
    {
        int8_t* d_a = nullptr;
        float* d_as = nullptr;
        __hip_bfloat16* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_a, 3 * 2688));
        HIP_CHECK(hipMalloc(&d_as, 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_out, 3 * 96768 * sizeof(__hip_bfloat16)));
        HIP_CHECK(hipMemset(d_a, 1, 3 * 2688));
        HIP_CHECK(hipMemset(d_as, 0, 3 * sizeof(float)));

        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        r9700::GraphRunner gr;
        gr.begin_capture(st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_adaln.view_raw, d_as, d_out, 3, false, st);
        gr.end_capture_and_instantiate(st);

        for (int w = 0; w < 4; ++w) gr.launch(st);
        HIP_CHECK(hipStreamSynchronize(st));

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        std::vector<float> ts(15);
        for (int i = 0; i < 15; ++i) {
            HIP_CHECK(hipEventRecord(e0, st));
            gr.launch(st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[7], p90 = ts[13];
        double bw_gbs = (static_cast<double>(96768) * 2688.0) / (med * 1e6);
        std::printf("[PERF adaln_proj M=3] Median=%.3f ms  P90=%.3f ms  EffBW=%.1f GB/s  (Gate <= 1.2 ms)\n",
                    med, p90, bw_gbs);
        if (med > 1.2) all_pass = false;

        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(st));
        HIP_CHECK(hipFree(d_a));
        HIP_CHECK(hipFree(d_as));
        HIP_CHECK(hipFree(d_out));
    }

#ifdef R9700_USE_HIPBLASLT
    run_hipblaslt_i8_i32_probe(w_qkv, 21504);
#endif

    // Benchmark 4 Large GEMMs at S=21504 (Workload A) and S=77824 (Workload B)
    auto bench_4_gemms = [&](const char* label, int32_t S_bench, double gate_ms) {
        const int32_t m_pad = r9700::kernels::tiled_a_padded_rows(S_bench);
        constexpr int64_t kFc1PaddedStride = 28800;
        r9700::StaticArena arena;
        size_t need =
            static_cast<size_t>(m_pad) * 14336 +                        // max A_i8 (K=14336)
            static_cast<size_t>(S_bench) * sizeof(float) +              // a_scale
            static_cast<size_t>(S_bench) * kFc1PaddedStride * 2 +       // max out_bf16 (ldc=28800)
            16 * 1024 * 1024;
        if (!arena.init(need)) {
            std::fprintf(stderr, "[FAIL] StaticArena init failed for S=%d\n", S_bench);
            std::exit(1);
        }
        auto* d_a   = static_cast<int8_t*>(arena.alloc(static_cast<size_t>(m_pad) * 14336));
        auto* d_as  = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * sizeof(float)));
        auto* d_out = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * kFc1PaddedStride * 2));
        HIP_CHECK(hipMemset(d_a, 1, static_cast<size_t>(m_pad) * 14336));
        HIP_CHECK(hipMemset(d_as, 0, static_cast<size_t>(S_bench) * sizeof(float)));

        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));

        auto bench_single = [&](const char* op_name, const r9700::QuantWeightView& wv, bool a_tiled, int64_t ldc = 0) {
            for (int w = 0; w < 3; ++w) {
                r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, S_bench, a_tiled, st,
                                                    nullptr, wv.weight_preswizzled, ldc);
            }
            HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> ts(11);
            for (int i = 0; i < 11; ++i) {
                HIP_CHECK(hipEventRecord(e0, st));
                r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, S_bench, a_tiled, st,
                                                    nullptr, wv.weight_preswizzled, ldc);
                HIP_CHECK(hipEventRecord(e1, st));
                HIP_CHECK(hipEventSynchronize(e1));
                HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[5];
            double tops = (2.0 * S_bench * wv.N * wv.K) / (med * 1e9);
            std::printf("  [%-10s S=%d a_tiled=%d pw=%d ld=%lld] [M=%d, N=%d, K=%d] Median=%.3f ms (%.1f TOPS)\n",
                        op_name, S_bench, a_tiled ? 1 : 0, wv.weight_preswizzled ? 1 : 0,
                        static_cast<long long>(ldc), S_bench, wv.N, wv.K, med, tops);
            return med;
        };

        std::printf("--- %s (S=%d) Individual GEMMs (preswiz + fc1 ldc=28800) ---\n", label, S_bench);
        bench_single("qkv_proj", w_qkv.view_tiled_preswiz, true, 0);
        bench_single("out_proj", w_out.view_tiled_preswiz, true, 0);
        bench_single("mlp.fc1",  w_fc1.view_tiled_preswiz, true, kFc1PaddedStride);
        bench_single("mlp.fc2",  w_fc2.view_tiled_preswiz, true, 0);

        // Full 4-GEMM HIP Graph replay (10+ hot iterations)
        r9700::GraphRunner gr;
        gr.begin_capture(st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_qkv.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_out.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc1.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, kFc1PaddedStride);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc2.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        gr.end_capture_and_instantiate(st);

        for (int w = 0; w < 3; ++w) gr.launch(st);
        HIP_CHECK(hipStreamSynchronize(st));

        std::vector<float> gts(11);
        for (int i = 0; i < 11; ++i) {
            HIP_CHECK(hipEventRecord(e0, st));
            gr.launch(st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&gts[i], e0, e1));
        }
        std::sort(gts.begin(), gts.end());
        double med = gts[5], p90 = gts[9];
        double total_ops = 2.0 * S_bench * (
            static_cast<double>(w_qkv.view_tiled.N) * w_qkv.view_tiled.K +
            static_cast<double>(w_out.view_tiled.N) * w_out.view_tiled.K +
            static_cast<double>(w_fc1.view_tiled.N) * w_fc1.view_tiled.K +
            static_cast<double>(w_fc2.view_tiled.N) * w_fc2.view_tiled.K);
        double avg_tops = total_ops / (med * 1e9);
        std::printf("[PERF %s S=%d 4-GEMM Graph] Median=%.3f ms  P90=%.3f ms  Avg=%.1f TOPS  (Gate <= %.1f ms)\n",
                    label, S_bench, med, p90, avg_tops, gate_ms);
        if (med > gate_ms) all_pass = false;

        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(st));
    };

    bench_4_gemms("Workload-A", 21504, 95.0);
    bench_4_gemms("Workload-B", 77824, 310.0);

    // High-entropy Hadamard-distributed INT8 benchmark report (preswizzle=true + paired fc1+SwiGLU)
    auto bench_high_entropy = [&](const char* label, int32_t S_bench) {
        const int32_t m_pad = r9700::kernels::tiled_a_padded_rows(S_bench);
        r9700::StaticArena arena;
        const size_t a_bytes = static_cast<size_t>(m_pad) * 14336;
        constexpr int64_t kFc1PaddedStride = 28800;
        const size_t need =
            a_bytes +
            static_cast<size_t>(S_bench) * sizeof(float) +
            static_cast<size_t>(S_bench) * kFc1PaddedStride * sizeof(__hip_bfloat16) +
            16 * 1024 * 1024;
        if (!arena.init(need)) {
            std::fprintf(stderr, "[FAIL] StaticArena init failed for high-entropy S=%d\n", S_bench);
            std::exit(1);
        }
        auto* d_a   = static_cast<int8_t*>(arena.alloc(a_bytes));
        auto* d_as  = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * sizeof(float)));
        auto* d_out = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * kFc1PaddedStride * sizeof(__hip_bfloat16)));

        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        const size_t n_u32 = a_bytes / 4;
        fill_hadamard_int8_kernel<<<static_cast<uint32_t>((n_u32 + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<uint32_t*>(d_a), n_u32, 20261221u ^ static_cast<uint32_t>(S_bench));
        fill_realistic_scales_kernel<<<static_cast<uint32_t>((S_bench + 255) / 256), 256, 0, st>>>(d_as, S_bench);
        HIP_CHECK(hipStreamSynchronize(st));

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));

        auto bench_op = [&](const char* op_name, int32_t N_ops, int32_t K_ops, auto&& launch_fn) {
            for (int w = 0; w < 3; ++w) launch_fn(st);
            HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> ts(11);
            for (int i = 0; i < 11; ++i) {
                HIP_CHECK(hipEventRecord(e0, st));
                launch_fn(st);
                HIP_CHECK(hipEventRecord(e1, st));
                HIP_CHECK(hipEventSynchronize(e1));
                HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[5], p90 = ts[9];
            double tops = (2.0 * S_bench * N_ops * K_ops) / (med * 1e9);
            std::printf("  [HiEnt %-15s S=%d] [M=%d, N=%d, K=%d] Median=%.3f ms  P90=%.3f ms (%.1f TOPS)\n",
                        op_name, S_bench, S_bench, N_ops, K_ops, med, p90, tops);
            return med;
        };

        std::printf("--- %s (S=%d) High-Entropy Hadamard INT8 (preswizzle=1 + Paired SwiGLU) ---\n",
                    label, S_bench);
        bench_op("qkv_proj(pw)", w_qkv.view_tiled_preswiz.N, w_qkv.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_bf16(d_a, w_qkv.view_tiled_preswiz, d_as, d_out, S_bench, true, s, nullptr, true, 0);
        });
        bench_op("out_proj(pw)", w_out.view_tiled_preswiz.N, w_out.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_bf16(d_a, w_out.view_tiled_preswiz, d_as, d_out, S_bench, true, s, nullptr, true, 0);
        });
        bench_op("mlp.fc1(pw)", w_fc1.view_tiled_preswiz.N, w_fc1.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc1.view_tiled_preswiz, d_as, d_out, S_bench, true, s, nullptr, true, kFc1PaddedStride);
        });
        bench_op("fc1+swiglu(pw)", w_fc1.view_tiled_preswiz.N, w_fc1.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_paired_swiglu_bf16(
                d_a, w_fc1.view_tiled_preswiz, d_as, d_out, S_bench, true, s, true, 14464, false);
        });
        bench_op("fc1+swiglu(ilv)", w_fc1.view_tiled_preswiz.N, w_fc1.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_paired_swiglu_bf16(
                d_a, w_fc1.view_tiled_preswiz, d_as, d_out, S_bench, true, s, true, 14464, true);
        });
        bench_op("mlp.fc2(pw)", w_fc2.view_tiled_preswiz.N, w_fc2.view_tiled_preswiz.K, [&](hipStream_t s) {
            r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc2.view_tiled_preswiz, d_as, d_out, S_bench, true, s, nullptr, true, 0);
        });

        // Full 4-GEMM HIP Graph with preswizzle + fused paired fc1+SwiGLU
        r9700::GraphRunner gr;
        gr.begin_capture(st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_qkv.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_out.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        r9700::kernels::launch_gemm_i8_paired_swiglu_bf16(d_a, w_fc1.view_tiled_preswiz, d_as, d_out, S_bench, true, st, true, 14464);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc2.view_tiled_preswiz, d_as, d_out, S_bench, true, st, nullptr, true, 0);
        gr.end_capture_and_instantiate(st);

        for (int w = 0; w < 3; ++w) gr.launch(st);
        HIP_CHECK(hipStreamSynchronize(st));
        std::vector<float> gts(11);
        for (int i = 0; i < 11; ++i) {
            HIP_CHECK(hipEventRecord(e0, st));
            gr.launch(st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&gts[i], e0, e1));
        }
        std::sort(gts.begin(), gts.end());
        double med = gts[5], p90 = gts[9];
        double total_ops = 2.0 * S_bench * (
            static_cast<double>(w_qkv.view_tiled_preswiz.N) * w_qkv.view_tiled_preswiz.K +
            static_cast<double>(w_out.view_tiled_preswiz.N) * w_out.view_tiled_preswiz.K +
            static_cast<double>(w_fc1.view_tiled_preswiz.N) * w_fc1.view_tiled_preswiz.K +
            static_cast<double>(w_fc2.view_tiled_preswiz.N) * w_fc2.view_tiled_preswiz.K);
        double avg_tops = total_ops / (med * 1e9);
        std::printf("[PERF-HiEnt %s S=%d 4-GEMM(pw+PairedSwiGLU) Graph] Median=%.3f ms  P90=%.3f ms  Avg=%.1f TOPS\n",
                    label, S_bench, med, p90, avg_tops);

        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(st));
    };

    bench_high_entropy("Workload-A", 21504);
    bench_high_entropy("Workload-B", 77824);

    w_adaln.release();
    w_qkv.release();
    w_out.release();
    w_fc1.release();
    w_fc2.release();

    if (!all_pass) {
        std::fprintf(stderr, "[FAIL] T2 bench_gemm_i8 did NOT pass all gates!\n");
        return 1;
    }
    std::printf("[PASS] T2 bench_gemm_i8 passed ALL numerical & performance gates!\n");
    return 0;
}

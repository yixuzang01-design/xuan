#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/lora_bypass.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_lora_fold.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace r9700;
using namespace r9700::models::h3;

namespace {

#define CHECK_HIP(expr)                                                     \
    do {                                                                    \
        hipError_t _e = (expr);                                             \
        if (_e != hipSuccess) {                                             \
            std::fprintf(stderr, "[FAIL] HIP %s at line %d: %s\n",          \
                         #expr, __LINE__, hipGetErrorString(_e));           \
            return 1;                                                       \
        }                                                                   \
    } while (0)

float bf2f(__hip_bfloat16 b) { return __bfloat162float(b); }
__hip_bfloat16 f2bf(float f) { return __float2bfloat16(f); }

struct ErrStats {
    double rel_l2 = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
    int non_finite = 0;
};

ErrStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0, ne = 0.0, mabs = 0.0;
    int nf = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = got[i], r = ref[i];
        if (!std::isfinite(g)) { ++nf; continue; }
        dot += g * r; ng += g * g; nr += r * r;
        const double d = std::abs(g - r);
        ne += d * d;
        if (d > mabs) mabs = d;
    }
    ErrStats s;
    s.rel_l2 = std::sqrt(ne / (nr + 1e-30));
    s.cos_sim = dot / (std::sqrt(ng * nr) + 1e-30);
    s.max_abs = mabs;
    s.non_finite = nf;
    return s;
}

int test_lora_bypass_kernels(hipStream_t stream) {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int32_t M = 131, K = 256, N = 192, R = 48;
    const int32_t n_segs = 2;
    const ModSegment h_segs[2] = {{0, 64, 0}, {64, M, 1}};

    std::vector<__hip_bfloat16> h_x(M * K), h_fc1(M * 2 * K), h_a(R * K), h_b(N * R);
    std::vector<__hip_bfloat16> h_nw(K), h_sh(2 * K), h_sc(2 * K), h_gate(2 * N);
    std::vector<__hip_bfloat16> h_y0(M * N);
    std::vector<float> h_rscale(R);
    for (auto& v : h_x) v = f2bf(nd(rng));
    for (auto& v : h_fc1) v = f2bf(nd(rng));
    for (auto& v : h_a) v = f2bf(nd(rng) * 0.1f);
    for (auto& v : h_b) v = f2bf(nd(rng) * 0.1f);
    for (auto& v : h_nw) v = f2bf(1.0f + nd(rng) * 0.1f);
    for (auto& v : h_sh) v = f2bf(nd(rng) * 0.1f);
    for (auto& v : h_sc) v = f2bf(nd(rng) * 0.1f);
    for (auto& v : h_gate) v = f2bf(0.5f + nd(rng) * 0.2f);
    for (auto& v : h_y0) v = f2bf(nd(rng));
    for (int r = 0; r < R; ++r) h_rscale[r] = (r < 16) ? 0.55f : ((r < 32) ? 0.55f : 0.30f);

    __hip_bfloat16 *d_x = nullptr, *d_fc1 = nullptr, *d_a = nullptr, *d_b = nullptr;
    __hip_bfloat16 *d_nw = nullptr, *d_sh = nullptr, *d_sc = nullptr, *d_gate = nullptr;
    __hip_bfloat16 *d_y = nullptr, *d_tmp = nullptr;
    float *d_rscale = nullptr, *d_irms = nullptr;
    ModSegment* d_segs = nullptr;
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
    CHECK_HIP(hipMalloc(&d_fc1, h_fc1.size() * 2));
    CHECK_HIP(hipMalloc(&d_a, h_a.size() * 2));
    CHECK_HIP(hipMalloc(&d_b, h_b.size() * 2));
    CHECK_HIP(hipMalloc(&d_nw, h_nw.size() * 2));
    CHECK_HIP(hipMalloc(&d_sh, h_sh.size() * 2));
    CHECK_HIP(hipMalloc(&d_sc, h_sc.size() * 2));
    CHECK_HIP(hipMalloc(&d_gate, h_gate.size() * 2));
    CHECK_HIP(hipMalloc(&d_y, h_y0.size() * 2));
    CHECK_HIP(hipMalloc(&d_tmp, static_cast<size_t>(M) * R * 2));
    CHECK_HIP(hipMalloc(&d_rscale, R * 4));
    CHECK_HIP(hipMalloc(&d_irms, M * 4));
    CHECK_HIP(hipMalloc(&d_segs, sizeof(h_segs)));

    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_fc1, h_fc1.data(), h_fc1.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sh, h_sh.data(), h_sh.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_rscale, h_rscale.data(), R * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_segs, h_segs, sizeof(h_segs), hipMemcpyHostToDevice));

    kernels::LoraBypassView lv{d_a, d_b, d_rscale, N, K, R};
    std::vector<__hip_bfloat16> h_y_got(M * N);
    std::vector<float> got_f(M * N), ref_f(M * N);

    auto cpu_bypass = [&](const std::vector<float>& in_mat, bool use_gate) {
        std::vector<float> tmp(M * R, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += in_mat[m * K + k] * bf2f(h_a[r * K + k]);
                }
                tmp[m * R + r] = acc * h_rscale[r];
            }
        }
        for (int m = 0; m < M; ++m) {
            const int mr = (m < 64) ? 0 : 1;
            for (int n = 0; n < N; ++n) {
                float d = 0.0f;
                for (int r = 0; r < R; ++r) d += tmp[m * R + r] * bf2f(h_b[n * R + r]);
                if (use_gate) d *= bf2f(h_gate[mr * N + n]);
                ref_f[m * N + n] = bf2f(h_y0[m * N + n]) + d;
            }
        }
    };

    // 1. Plain + GatedRes
    CHECK_HIP(hipMemcpy(d_y, h_y0.data(), h_y0.size() * 2, hipMemcpyHostToDevice));
    kernels::GemmFusedGatedResidualDesc gres{d_y, d_gate, d_segs, n_segs, 0};
    kernels::launch_lora_bypass_plain_bf16(d_x, lv, d_tmp, nullptr, M, stream, 0, 0, &gres);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(h_y_got.data(), d_y, h_y_got.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> in_plain(M * K);
    for (size_t i = 0; i < in_plain.size(); ++i) in_plain[i] = bf2f(h_x[i]);
    cpu_bypass(in_plain, true);
    for (size_t i = 0; i < got_f.size(); ++i) got_f[i] = bf2f(h_y_got[i]);
    auto e1 = compare_vec(got_f, ref_f);
    std::printf("[1] LoRA Bypass Plain+GatedRes: relL2=%.3e cos=%.7f non_finite=%d\n", e1.rel_l2, e1.cos_sim, e1.non_finite);
    if (e1.non_finite != 0 || e1.rel_l2 > 1e-2) return 1;

    // 2. RMSNorm+Mod
    CHECK_HIP(hipMemcpy(d_y, h_y0.data(), h_y0.size() * 2, hipMemcpyHostToDevice));
    kernels::launch_lora_bypass_rmsnorm_mod_bf16(
        d_x, d_nw, d_sh, d_sc, d_segs, n_segs, lv, d_irms, d_tmp, d_y, M, 1e-6f, stream, 0, 0);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(h_y_got.data(), d_y, h_y_got.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> in_norm(M * K);
    for (int m = 0; m < M; ++m) {
        const int mr = (m < 64) ? 0 : 1;
        double sq = 0.0;
        for (int k = 0; k < K; ++k) { double v = bf2f(h_x[m * K + k]); sq += v * v; }
        float irms = 1.0f / std::sqrt(static_cast<float>(sq / K) + 1e-6f);
        for (int k = 0; k < K; ++k) {
            float xn = bf2f(h_x[m * K + k]) * irms * bf2f(h_nw[k]);
            in_norm[m * K + k] = xn * (1.0f + bf2f(h_sc[mr * K + k])) + bf2f(h_sh[mr * K + k]);
        }
    }
    cpu_bypass(in_norm, false);
    for (size_t i = 0; i < got_f.size(); ++i) got_f[i] = bf2f(h_y_got[i]);
    auto e2 = compare_vec(got_f, ref_f);
    std::printf("[2] LoRA Bypass RMSNorm+Mod:    relL2=%.3e cos=%.7f non_finite=%d\n", e2.rel_l2, e2.cos_sim, e2.non_finite);
    if (e2.non_finite != 0 || e2.rel_l2 > 1e-2) return 1;

    // 3. SwiGLU + GatedRes
    CHECK_HIP(hipMemcpy(d_y, h_y0.data(), h_y0.size() * 2, hipMemcpyHostToDevice));
    kernels::launch_lora_bypass_swiglu_bf16(d_fc1, lv, d_tmp, nullptr, M, stream, 2 * K, 0, &gres);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(h_y_got.data(), d_y, h_y_got.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> in_sw(M * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float g = bf2f(h_fc1[m * 2 * K + k]);
            float u = bf2f(h_fc1[m * 2 * K + K + k]);
            in_sw[m * K + k] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    cpu_bypass(in_sw, true);
    for (size_t i = 0; i < got_f.size(); ++i) got_f[i] = bf2f(h_y_got[i]);
    auto e3 = compare_vec(got_f, ref_f);
    std::printf("[3] LoRA Bypass SwiGLU+Gated:   relL2=%.3e cos=%.7f non_finite=%d\n", e3.rel_l2, e3.cos_sim, e3.non_finite);
    if (e3.non_finite != 0 || e3.rel_l2 > 1e-2) return 1;

    (void)hipFree(d_x); (void)hipFree(d_fc1); (void)hipFree(d_a); (void)hipFree(d_b);
    (void)hipFree(d_nw); (void)hipFree(d_sh); (void)hipFree(d_sc); (void)hipFree(d_gate);
    (void)hipFree(d_y); (void)hipFree(d_tmp); (void)hipFree(d_rscale); (void)hipFree(d_irms); (void)hipFree(d_segs);
    return 0;
}

int test_bf16_gemm_k16_and_nan(hipStream_t stream) {
    kernels::BlasLtContext blas;
    std::string err;
    if (!blas.init(32ull * 1024ull * 1024ull, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] BlasLt init: %s\n", err.c_str());
        return 1;
    }
    const int32_t M = 128, N = 256, K = 16;
    std::vector<__hip_bfloat16> h_a(M * K), h_b(K * N);
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = f2bf(0.05f * static_cast<float>((i % 7) - 3));
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = f2bf(0.05f * static_cast<float>((i % 5) - 2));

    __hip_bfloat16 *d_a = nullptr, *d_b = nullptr;
    float* d_c = nullptr;
    CHECK_HIP(hipMalloc(&d_a, h_a.size() * 2));
    CHECK_HIP(hipMalloc(&d_b, h_b.size() * 2));
    CHECK_HIP(hipMalloc(&d_c, M * N * 4));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));

    // First call with beta=1.0 on zeros, then second call with beta=0.0 on NaN-filled C
    CHECK_HIP(hipMemset(d_c, 0, M * N * 4));
    if (!blas.gemm_bf16_to_f32(d_a, d_b, false, d_c, M, N, K, 1.0f, 1.0f, stream, &err)) return 1;
    std::vector<float> h_nan(M * N, std::numeric_limits<float>::quiet_NaN());
    CHECK_HIP(hipMemcpy(d_c, h_nan.data(), M * N * 4, hipMemcpyHostToDevice));
    if (!blas.gemm_bf16_to_f32(d_a, d_b, false, d_c, M, N, K, 0.5f, 0.0f, stream, &err)) return 1;
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> h_got(M * N), h_ref(M * N, 0.0f);
    CHECK_HIP(hipMemcpy(h_got.data(), d_c, M * N * 4, hipMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += bf2f(h_a[m * K + k]) * bf2f(h_b[k * N + n]);
            h_ref[m * N + n] = 0.5f * acc;
        }
    }
    auto e = compare_vec(h_got, h_ref);
    std::printf("[4] BlasLt K=16 beta=0 on NaN:  relL2=%.3e cos=%.7f non_finite=%d\n", e.rel_l2, e.cos_sim, e.non_finite);
    (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
    if (e.non_finite != 0 || e.rel_l2 > 1e-4) return 1;
    return 0;
}

int test_alpha_dtypes_and_dora(hipStream_t stream) {
    const std::string tmp_dir = "/tmp/r9700_test_v031_alpha";
    std::filesystem::create_directories(tmp_dir);
    const int32_t N = 16, K = 16, R = 4;
    std::vector<__hip_bfloat16> h_a(R * K, f2bf(0.25f));
    std::vector<__hip_bfloat16> h_b(N * R, f2bf(0.50f));
    std::vector<__hip_bfloat16> h_w0(N * K, f2bf(0.0f));
    __hip_bfloat16* d_w = nullptr;
    CHECK_HIP(hipMalloc(&d_w, N * K * 2));
    kernels::BlasLtContext blas;
    std::string err;
    if (!blas.init(4ull * 1024ull * 1024ull, nullptr, &err)) return 1;

    auto run_alpha = [&](const std::string& name, DType adt, const void* aptr, float expected_alpha) -> bool {
        SafetensorsWriter wr;
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.lora_A.weight", DType::BF16, {R, K}, h_a.data(), h_a.size() * 2);
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.lora_B.weight", DType::BF16, {N, R}, h_b.data(), h_b.size() * 2);
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.alpha", adt, {}, aptr, dtype_bytes(adt));
        const std::string path = tmp_dir + "/" + name + ".safetensors";
        if (!wr.write_to_file(path, &err)) return false;
        SafetensorsMmap st;
        if (!st.open(path, &err)) return false;
        CHECK_HIP(hipMemcpy(d_w, h_w0.data(), N * K * 2, hipMemcpyHostToDevice));
        if (!H3LoRAFolder::fold_bf16_weight_inplace(st, blas, "blocks.0.attn.out_proj", d_w, N, K, 1.0f, stream, &err)) {
            std::fprintf(stderr, "[FAIL] alpha %s: %s\n", name.c_str(), err.c_str());
            return false;
        }
        std::vector<__hip_bfloat16> got(N * K);
        CHECK_HIP(hipMemcpy(got.data(), d_w, N * K * 2, hipMemcpyDeviceToHost));
        const float expect_val = (expected_alpha / R) * (R * 0.25f * 0.50f);
        const float got_val = bf2f(got[0]);
        if (std::abs(got_val - expect_val) > 1e-2f) {
            std::fprintf(stderr, "[FAIL] alpha %s: got=%.5f expect=%.5f\n", name.c_str(), got_val, expect_val);
            return false;
        }
        return true;
    };

    __half af16 = __float2half(2.0f);
    int32_t ai32 = 2;
    int64_t ai64 = 2;
    if (!run_alpha("f16", DType::F16, &af16, 2.0f)) return 1;
    if (!run_alpha("i32", DType::I32, &ai32, 2.0f)) return 1;
    if (!run_alpha("i64", DType::I64, &ai64, 2.0f)) return 1;

    // DoRA rejection test
    {
        SafetensorsWriter wr;
        std::vector<float> ds(N, 1.0f);
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.lora_A.weight", DType::BF16, {R, K}, h_a.data(), h_a.size() * 2);
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.lora_B.weight", DType::BF16, {N, R}, h_b.data(), h_b.size() * 2);
        wr.add_tensor("diffusion_model.blocks.0.attn.out_proj.dora_scale", DType::F32, {N}, ds.data(), ds.size() * 4);
        const std::string path = tmp_dir + "/dora.safetensors";
        if (!wr.write_to_file(path, &err)) return 1;
        SafetensorsMmap st;
        if (!st.open(path, &err)) return 1;
        std::string derr;
        if (H3LoRAFolder::fold_bf16_weight_inplace(st, blas, "blocks.0.attn.out_proj", d_w, N, K, 1.0f, stream, &derr)) {
            std::fprintf(stderr, "[FAIL] DoRA was not rejected!\n");
            return 1;
        }
        std::printf("[5] .alpha (F16/I32/I64) + DoRA reject: PASS (%s)\n", derr.c_str());
    }
    (void)hipFree(d_w);
    std::filesystem::remove_all(tmp_dir);
    return 0;
}

int test_real_h3_block0_bypass_vs_fold(hipStream_t stream) {
    const std::filesystem::path models_dir(default_models_dir());
    const std::string model_path =
        (models_dir / "diffusion_models" / "minimax_h3_ref2va_int8_convrot.safetensors").string();
    const std::vector<H3LoraSpec> loras = {
        {(models_dir / "loras" / "Bunny_weapon_combatV1.safetensors").string(), 0.55f, false},
        {(models_dir / "loras" / "H3_Fight_Flow_V2.safetensors").string(), 0.55f, false},
        {(models_dir / "loras" / "Motion_Repair_V2.safetensors").string(), 0.30f, false},
    };
    std::error_code ec;
    const bool require_real = (std::getenv("H3_REQUIRE_REAL_MODELS") != nullptr &&
                               std::string(std::getenv("H3_REQUIRE_REAL_MODELS")) == "1");
    if (!std::filesystem::exists(model_path, ec) ||
        !std::filesystem::exists(loras[0].path, ec) ||
        !std::filesystem::exists(loras[1].path, ec) ||
        !std::filesystem::exists(loras[2].path, ec)) {
        if (require_real) {
            std::fprintf(stderr, "[FAIL] H3_REQUIRE_REAL_MODELS=1 but real model/LoRA files missing under %s\n",
                         models_dir.c_str());
            return 1;
        }
        std::printf("[6] Real H3 blocks.0.out_proj 3-LoRA bypass: [SKIP] (real models not present under %s)\n",
                    models_dir.c_str());
        return 0;
    }
    std::string err;
    std::vector<H3LoraSpec> inp, byp;
    if (!H3LoRAFolder::partition_loras_for_bypass(loras, inp, byp, &err)) {
        std::fprintf(stderr, "[FAIL] partition: %s\n", err.c_str());
        return 1;
    }
    if (!inp.empty() || byp.size() != 3) {
        std::fprintf(stderr, "[FAIL] expected 0 inplace / 3 bypass, got %zu / %zu\n", inp.size(), byp.size());
        return 1;
    }

    SafetensorsMmap st_m;
    if (!st_m.open(model_path, &err)) {
        std::fprintf(stderr, "[FAIL] open model: %s\n", err.c_str());
        return 1;
    }
    H3Config cfg{};
    if (!detect_h3_config(st_m, cfg, &err)) return 1;

    StaticArena w_arena, s_arena, byp_arena;
    if (!w_arena.init(1024ull * 1024ull * 1024ull) || !s_arena.init(1024ull * 1024ull * 1024ull)) return 1;
    H3DiTBlock blk;
    if (!blk.load_weights(st_m, cfg, 0, w_arena, s_arena, stream, &err, false, nullptr, nullptr, true)) return 1;
    CHECK_HIP(hipStreamSynchronize(stream));

    H3Config cfg1 = cfg;
    cfg1.num_layers = 1;
    std::vector<H3BlockLoraBypass> tables;
    if (!H3LoRAFolder::build_block_bypass_tables(byp, cfg1, byp_arena, tables, stream, &err)) {
        std::fprintf(stderr, "[FAIL] build_block_bypass_tables: %s\n", err.c_str());
        return 1;
    }
    const auto& out_w = blk.out_weight();
    const auto& out_l = tables[0].out;
    const int32_t M = 64, N = out_w.N, K = out_w.K;

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__hip_bfloat16> h_x(M * K);
    for (auto& v : h_x) v = f2bf(nd(rng));

    __hip_bfloat16 *d_x = nullptr, *d_y_base = nullptr, *d_y_byp = nullptr, *d_tmp = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xs = nullptr;
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
    CHECK_HIP(hipMalloc(&d_y_base, M * N * 2));
    CHECK_HIP(hipMalloc(&d_y_byp, M * N * 2));
    CHECK_HIP(hipMalloc(&d_tmp, static_cast<size_t>(M) * out_l.R * 2));
    CHECK_HIP(hipMalloc(&d_xq, static_cast<size_t>(kernels::tiled_a_padded_rows(M)) * K));
    CHECK_HIP(hipMalloc(&d_xs, M * 4));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));

    kernels::launch_convrot_quant_i8(d_x, d_xq, d_xs, M, K, out_w.convrot_group, false, true, stream, 0, out_w.weight_preswizzled);
    kernels::launch_gemm_i8_bf16(d_xq, out_w, d_xs, d_y_base, M, true, stream, nullptr, out_w.weight_preswizzled);
    CHECK_HIP(hipMemcpyAsync(d_y_byp, d_y_base, M * N * 2, hipMemcpyDeviceToDevice, stream));
    kernels::launch_lora_bypass_plain_bf16(d_x, out_l, d_tmp, d_y_byp, M, stream);
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> h_yb(M * N), h_yl(M * N);
    CHECK_HIP(hipMemcpy(h_yb.data(), d_y_base, M * N * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_yl.data(), d_y_byp, M * N * 2, hipMemcpyDeviceToHost));

    // Compute exact CPU FP32 LoRA delta y_delta = sum_i s_i ((x @ A_i^T) @ B_i^T)
    std::vector<float> cpu_delta(M * N, 0.0f);
    for (const auto& ls : byp) {
        SafetensorsMmap sl;
        if (!sl.open(ls.path, &err)) return 1;
        const auto& ea = sl.at("diffusion_model.blocks.0.attn.out_proj.lora_A.weight");
        const auto& eb = sl.at("diffusion_model.blocks.0.attn.out_proj.lora_B.weight");
        const auto* pa = static_cast<const __hip_bfloat16*>(ea.host_ptr);
        const auto* pb = static_cast<const __hip_bfloat16*>(eb.host_ptr);
        const int32_t R = static_cast<int32_t>(ea.shape[0]);
        std::vector<float> t(M * R, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += bf2f(h_x[m * K + k]) * bf2f(pa[r * K + k]);
                t[m * R + r] = acc * ls.strength;
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) acc += t[m * R + r] * bf2f(pb[n * R + r]);
                cpu_delta[m * N + n] += acc;
            }
        }
    }

    std::vector<float> gpu_delta(M * N);
    for (size_t i = 0; i < gpu_delta.size(); ++i) gpu_delta[i] = bf2f(h_yl[i]) - bf2f(h_yb[i]);
    // Note: gpu_delta has BF16 addition rounding against y_base (~O(10)), so also check pure delta on zero y!
    CHECK_HIP(hipMemsetAsync(d_y_byp, 0, M * N * 2, stream));
    kernels::launch_lora_bypass_plain_bf16(d_x, out_l, d_tmp, d_y_byp, M, stream);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(h_yl.data(), d_y_byp, M * N * 2, hipMemcpyDeviceToHost));
    std::vector<float> pure_delta(M * N);
    for (size_t i = 0; i < pure_delta.size(); ++i) pure_delta[i] = bf2f(h_yl[i]);
    auto e_pure = compare_vec(pure_delta, cpu_delta);
    auto e_add  = compare_vec(gpu_delta, cpu_delta);
    std::printf("[6] Real H3 blocks.0.out_proj 3-LoRA bypass: pure_relL2=%.4f pure_cos=%.6f | add_cos=%.6f (was SR fold relL2=6.4253 cos=0.1523)\n",
                e_pure.rel_l2, e_pure.cos_sim, e_add.cos_sim);

    // [7] W1-A Hadamard-rotated INT8 Stage 1 + Retired-LDS Fused Stage 2 numerical gate
    if (!out_l.rot_i8_active()) {
        std::fprintf(stderr, "[FAIL] out_l.rot_i8_active() is false!\n");
        return 1;
    }
    __hip_bfloat16 *d_lora_tmp = nullptr, *d_y_rot = nullptr;
    CHECK_HIP(hipMalloc(&d_lora_tmp, static_cast<size_t>(M) * out_l.R_pad * sizeof(__hip_bfloat16)));
    CHECK_HIP(hipMalloc(&d_y_rot, static_cast<size_t>(M) * N * sizeof(__hip_bfloat16)));
    kernels::launch_lora_stage1_rot_i8(
        d_xq, d_xs, out_l, d_lora_tmp, M, /*a_tiled=*/true, stream, out_w.weight_preswizzled);
    const kernels::GemmFusedLoraDesc ldesc{d_lora_tmp, out_l.b_pad_bf16, out_l.R_pad};
    kernels::launch_gemm_i8_bf16_lora(
        d_xq, out_w, d_xs, d_y_rot, M, /*a_tiled=*/true, stream, nullptr, out_w.weight_preswizzled, 0, &ldesc);
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<__hip_bfloat16> h_yrot(M * N);
    CHECK_HIP(hipMemcpy(h_yrot.data(), d_y_rot, M * N * 2, hipMemcpyDeviceToHost));
    std::vector<float> y_ref_f(M * N), y_rot_f(M * N), rot_delta_f(M * N);
    for (size_t i = 0; i < y_ref_f.size(); ++i) {
        y_ref_f[i] = bf2f(h_yb[i]) + cpu_delta[i];
        y_rot_f[i] = bf2f(h_yrot[i]);
        rot_delta_f[i] = bf2f(h_yrot[i]) - bf2f(h_yb[i]);
    }
    auto e_rot_tot = compare_vec(y_rot_f, y_ref_f);
    (void)rot_delta_f;
    // Also verify pure W1-A Stage1+Stage2 delta with zeroed base scale (eliminates O(10) y_base BF16 rounding floor)
    QuantWeightView zero_w = out_w;
    float* d_zero_sc = nullptr;
    CHECK_HIP(hipMalloc(&d_zero_sc, static_cast<size_t>(N) * sizeof(float)));
    CHECK_HIP(hipMemsetAsync(d_zero_sc, 0, static_cast<size_t>(N) * sizeof(float), stream));
    zero_w.scale = d_zero_sc;
    zero_w.bias = nullptr;
    kernels::launch_gemm_i8_bf16_lora(
        d_xq, zero_w, d_xs, d_y_rot, M, /*a_tiled=*/true, stream, nullptr, out_w.weight_preswizzled, 0, &ldesc);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(h_yrot.data(), d_y_rot, M * N * 2, hipMemcpyDeviceToHost));
    std::vector<float> pure_rot_delta(M * N);
    for (size_t i = 0; i < pure_rot_delta.size(); ++i) pure_rot_delta[i] = bf2f(h_yrot[i]);
    auto e_rot_pure = compare_vec(pure_rot_delta, cpu_delta);
    (void)hipFree(d_zero_sc);
    std::printf("[7] W1-A Hadamard-INT8 Stage1+FusedStage2 (R=%d, R_pad=%d): total_relL2=%.5f total_cos=%.6f | pure_delta_relL2=%.5f pure_delta_cos=%.6f\n",
                out_l.R, out_l.R_pad, e_rot_tot.rel_l2, e_rot_tot.cos_sim, e_rot_pure.rel_l2, e_rot_pure.cos_sim);
    (void)hipFree(d_lora_tmp); (void)hipFree(d_y_rot);

    (void)hipFree(d_x); (void)hipFree(d_y_base); (void)hipFree(d_y_byp); (void)hipFree(d_tmp);
    (void)hipFree(d_xq); (void)hipFree(d_xs);
    if (e_pure.non_finite != 0 || e_pure.rel_l2 > 0.02 || e_pure.cos_sim < 0.999) return 1;
    if (e_rot_tot.non_finite != 0 || e_rot_tot.rel_l2 > 0.005 || e_rot_tot.cos_sim < 0.9999) return 1;
    if (e_rot_pure.non_finite != 0 || e_rot_pure.rel_l2 > 0.03 || e_rot_pure.cos_sim < 0.999) return 1;
    return 0;
}

} // namespace

int main() {
    hipStream_t stream = nullptr;
    CHECK_HIP(hipSetDevice(0));
    CHECK_HIP(hipStreamCreate(&stream));
    if (test_lora_bypass_kernels(stream) != 0) return 1;
    if (test_bf16_gemm_k16_and_nan(stream) != 0) return 1;
    if (test_alpha_dtypes_and_dora(stream) != 0) return 1;
    if (test_real_h3_block0_bypass_vs_fold(stream) != 0) return 1;
    (void)hipStreamDestroy(stream);
    std::printf("=== test_lora_bypass_v031: ALL GATES PASSED ===\n");
    return 0;
}

#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_controlnet_gpu.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_sampler.hpp"
#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/paths.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

using namespace r9700;
using namespace r9700::models::h3;

inline std::string default_controlnet_path() {
    return r9700::default_models_dir() + "/model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors";
}

struct BenchOptions {
    std::string model_path = default_controlnet_path();
    int32_t seq_len = 23168; // 544p 124f 3-Ref default
    int32_t t_lat = 37;
    int32_t h_lat = 34;
    int32_t w_lat = 60;
    int32_t c_ctrl = 24;     // 24 (depth/canny/pose/tile) or 49 (inpaint)
    int32_t steps = 25;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    float start_pct = 0.0f;
    float end_pct = 0.40f;
    float strength = 0.70f;
    float spark_topk = 0.20f;
    int32_t warmup = 2;
    int32_t iters = 5;
    bool check_graph = true;
    bool run_dense = true;
    bool run_spark = true;
};

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --model <path>        ControlNet Union 2.0 safetensors (default: <models_dir>/model_patches/...)\n"
        "  --seq-len <S>         Packed multimodal token length (default: 23168)\n"
        "  --t-lat <T>           Control video latent T (default: 37)\n"
        "  --h-lat <H>           Control video latent H (default: 34)\n"
        "  --w-lat <W>           Control video latent W (default: 60)\n"
        "  --c-ctrl <24|49>      Control latent channels (default: 24)\n"
        "  --steps <N>           Sampling step count (default: 25)\n"
        "  --start <F>           ControlNet start percent (default: 0.0)\n"
        "  --end <F>             ControlNet end percent (default: 0.40)\n"
        "  --strength <F>        ControlNet strength (default: 0.70)\n"
        "  --topk <F>            Spark topk ratio (default: 0.20)\n"
        "  --warmup <N>          Warmup iterations (default: 2)\n"
        "  --iters <N>           Timed iterations (default: 5)\n"
        "  --no-graph            Skip HIP Graph capture benchmark\n"
        "  --no-dense            Skip Dense attention benchmark\n"
        "  --no-spark            Skip Spark attention benchmark\n",
        argv0);
}

bool parse_args(int argc, char** argv, BenchOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model") {
            opts.model_path = need_val("--model");
        } else if (arg == "--seq-len") {
            opts.seq_len = std::atoi(need_val("--seq-len"));
        } else if (arg == "--t-lat") {
            opts.t_lat = std::atoi(need_val("--t-lat"));
        } else if (arg == "--h-lat") {
            opts.h_lat = std::atoi(need_val("--h-lat"));
        } else if (arg == "--w-lat") {
            opts.w_lat = std::atoi(need_val("--w-lat"));
        } else if (arg == "--c-ctrl") {
            opts.c_ctrl = std::atoi(need_val("--c-ctrl"));
        } else if (arg == "--steps") {
            opts.steps = std::atoi(need_val("--steps"));
        } else if (arg == "--start") {
            opts.start_pct = std::strtof(need_val("--start"), nullptr);
        } else if (arg == "--end") {
            opts.end_pct = std::strtof(need_val("--end"), nullptr);
        } else if (arg == "--strength") {
            opts.strength = std::strtof(need_val("--strength"), nullptr);
        } else if (arg == "--topk") {
            opts.spark_topk = std::strtof(need_val("--topk"), nullptr);
        } else if (arg == "--warmup") {
            opts.warmup = std::atoi(need_val("--warmup"));
        } else if (arg == "--iters") {
            opts.iters = std::atoi(need_val("--iters"));
        } else if (arg == "--no-graph") {
            opts.check_graph = false;
        } else if (arg == "--no-dense") {
            opts.run_dense = false;
        } else if (arg == "--no-spark") {
            opts.run_spark = false;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

double percentile_sorted(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

struct RelMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double audio_max_abs = 0.0;
};

RelMetrics compare_bf16_and_audio_mask(
    const std::vector<__hip_bfloat16>& a,
    const std::vector<__hip_bfloat16>& b,
    const std::vector<__hip_bfloat16>& orig_h,
    int32_t hidden,
    const std::vector<H3SegmentDesc>& segs)
{
    RelMetrics m{};
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(static_cast<float>(a[i]));
        const double vb = static_cast<double>(static_cast<float>(b[i]));
        const double d = va - vb;
        m.max_abs = std::max(m.max_abs, std::abs(d));
        num += d * d;
        den += vb * vb;
    }
    m.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;

    for (const auto& s : segs) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::RefAudio || kind == H3SegmentKind::Audio) {
            const size_t beg = static_cast<size_t>(s.start) * static_cast<size_t>(hidden);
            const size_t end = static_cast<size_t>(s.stop) * static_cast<size_t>(hidden);
            for (size_t i = beg; i < end; ++i) {
                const double va = static_cast<double>(static_cast<float>(a[i]));
                const double vo = static_cast<double>(static_cast<float>(orig_h[i]));
                m.audio_max_abs = std::max(m.audio_max_abs, std::abs(va - vo));
            }
        }
    }
    return m;
}

size_t align256_bench(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

bool allocate_standalone_block_ws(
    const H3Config& cfg,
    StaticArena& act_arena,
    int32_t max_s,
    int32_t max_m,
    H3BlockWorkspace& ws,
    std::string* err)
{
    ws = H3BlockWorkspace{};
    ws.max_s = max_s;
    ws.max_m = max_m;
    const int32_t resolved_chunk = H3DiTBlock::resolve_mlp_chunk_tokens(max_s, 0);
    const int32_t chunk_s = (resolved_chunk <= 0 || resolved_chunk >= max_s) ? max_s : resolved_chunk;
    ws.mlp_chunk_tokens = chunk_s;
    ws.chunked_attn = (max_s > H3DiTBlock::kLongSeqAttnThreshold);
    const int32_t attn_chunk = ws.chunked_attn ? std::min(max_s, H3DiTBlock::kLongSeqAttnChunkRows) : max_s;
    const int32_t scale_rows = ws.chunked_attn ? std::max(attn_chunk, chunk_s) : max_s;

    const size_t hidden = static_cast<size_t>(cfg.hidden_size);
    const size_t inner = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t ffn = static_cast<size_t>(cfg.ffn_size);

    const size_t act_scale_bytes = align256_bench(static_cast<size_t>(scale_rows) * sizeof(float));
    size_t act_q_bytes = 0;
    size_t kv_ws_bytes = 0;
    size_t q_ws_bytes = 0;
    size_t attn_ws_bytes = 0;
    size_t qkv_bytes = 0;
    size_t fc1_bytes = 0;
    size_t proj_bytes = 0;
    size_t slab0_bytes = 0;
    size_t slab1_bytes = 0;

    if (ws.chunked_attn) {
        act_q_bytes = align256_bench(std::max(
            static_cast<size_t>(kernels::tiled_a_padded_rows(attn_chunk)) * std::max(hidden, inner),
            static_cast<size_t>(kernels::tiled_a_padded_rows(chunk_s)) * ffn));
        kv_ws_bytes = align256_bench(kernels::attn_kv_workspace_bytes(max_s, cfg.num_heads, cfg.head_dim, true));
        q_ws_bytes = align256_bench(kernels::attn_q_chunk_workspace_bytes(attn_chunk, max_s, cfg.num_heads, cfg.head_dim, true));
        qkv_bytes = align256_bench(static_cast<size_t>(attn_chunk) * 3ULL * inner * sizeof(__hip_bfloat16));
        fc1_bytes = align256_bench(static_cast<size_t>(chunk_s) * 2ULL * ffn * sizeof(__hip_bfloat16));
        proj_bytes = align256_bench(static_cast<size_t>(attn_chunk) * hidden * sizeof(__hip_bfloat16));
        slab0_bytes = align256_bench(std::max({
            kv_ws_bytes + qkv_bytes + std::max(q_ws_bytes, act_q_bytes),
            fc1_bytes + act_q_bytes,
            proj_bytes + act_q_bytes
        }));
        slab1_bytes = align256_bench(static_cast<size_t>(attn_chunk) * std::max(inner, hidden) * sizeof(__hip_bfloat16));
    } else {
        act_q_bytes = align256_bench(std::max(
            static_cast<size_t>(kernels::tiled_a_padded_rows(max_s)) * std::max(hidden, inner),
            static_cast<size_t>(kernels::tiled_a_padded_rows(chunk_s)) * ffn));
        qkv_bytes = align256_bench(static_cast<size_t>(max_s) * 3ULL * inner * sizeof(__hip_bfloat16));
        attn_ws_bytes = align256_bench(kernels::attn_workspace_bytes(max_s, cfg.num_heads, cfg.head_dim, true));
        fc1_bytes = align256_bench(static_cast<size_t>(chunk_s) * 2ULL * ffn * sizeof(__hip_bfloat16));
        proj_bytes = align256_bench(static_cast<size_t>(max_s) * hidden * sizeof(__hip_bfloat16));
        slab0_bytes = align256_bench(std::max({
            qkv_bytes + std::max(attn_ws_bytes, act_q_bytes),
            fc1_bytes + act_q_bytes,
            proj_bytes + act_q_bytes
        }));
        slab1_bytes = align256_bench(static_cast<size_t>(max_s) * std::max(inner, hidden) * sizeof(__hip_bfloat16));
    }

    ws.act_scale_f32 = static_cast<float*>(act_arena.alloc(act_scale_bytes, 256));
    auto* slab0 = static_cast<uint8_t*>(act_arena.alloc(slab0_bytes, 256));
    if (slab0) {
        if (ws.chunked_attn) {
            ws.attn_workspace = slab0;
            ws.qkv_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0 + kv_ws_bytes);
            ws.proj_out_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.fc1_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.act_q_i8 = reinterpret_cast<int8_t*>(slab0 + slab0_bytes - act_q_bytes);
        } else {
            ws.qkv_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.attn_workspace = slab0 + qkv_bytes;
            ws.proj_out_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.fc1_bf16 = reinterpret_cast<__hip_bfloat16*>(slab0);
            ws.act_q_i8 = reinterpret_cast<int8_t*>(slab0 + slab0_bytes - act_q_bytes);
        }
    }
    ws.attn_out_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(slab1_bytes, 256));
    ws.mlp_out_bf16 = ws.attn_out_bf16;
    if (!ws.act_scale_f32 || !slab0 || !ws.attn_out_bf16) {
        if (err) *err = "act_arena OOM in allocate_standalone_block_ws";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    BenchOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    const int32_t h_pad = ((opts.h_lat + 1) / 2) * 2;
    const int32_t w_pad = ((opts.w_lat + 1) / 2) * 2;
    const int32_t n_vid = opts.t_lat * (h_pad / 2) * (w_pad / 2);
    if (opts.seq_len < n_vid + 128) {
        opts.seq_len = n_vid + 512;
    }

    // Construct realistic multimodal layout: Text | CondVideo (ref_img) | RefAudio | Audio | Video
    const int32_t non_vid = opts.seq_len - n_vid;
    const int32_t n_text = std::max<int32_t>(32, non_vid / 8);
    const int32_t n_aud = std::max<int32_t>(32, non_vid / 6);
    const int32_t n_ref_aud = std::max<int32_t>(16, non_vid / 16);
    const int32_t n_cond_vid = std::max<int32_t>(0, non_vid - n_text - n_aud - n_ref_aud);

    std::vector<H3SegmentDesc> segments;
    int32_t cur = 0;
    segments.push_back(H3SegmentDesc{cur, cur + n_text, static_cast<int32_t>(H3SegmentKind::Text), 0});
    cur += n_text;
    if (n_cond_vid > 0) {
        segments.push_back(H3SegmentDesc{cur, cur + n_cond_vid, static_cast<int32_t>(H3SegmentKind::CondVideo), 0});
        cur += n_cond_vid;
    }
    segments.push_back(H3SegmentDesc{cur, cur + n_ref_aud, static_cast<int32_t>(H3SegmentKind::RefAudio), 0});
    cur += n_ref_aud;
    segments.push_back(H3SegmentDesc{cur, cur + n_aud, static_cast<int32_t>(H3SegmentKind::Audio), 0});
    cur += n_aud;
    const int32_t video_start = cur;
    segments.push_back(H3SegmentDesc{cur, cur + n_vid, static_cast<int32_t>(H3SegmentKind::Video), 0});
    cur += n_vid;
    const int32_t S = cur;
    const int32_t spark_sink_kv1 = (video_start + 63) / 64;

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("========================================================================\n");
    std::printf("H3ControlNetGpu RDNA4 Benchmark (%s, gfx=%s)\n", prop.name, prop.gcnArchName);
    std::printf("  model: %s\n", opts.model_path.c_str());
    std::printf("  S=%d (text=%d cond_vid=%d ref_aud=%d aud=%d vid=%d) C_ctrl=%d T=%d H=%d W=%d\n",
                S, n_text, n_cond_vid, n_ref_aud, n_aud, n_vid,
                opts.c_ctrl, opts.t_lat, opts.h_lat, opts.w_lat);
    std::printf("  steps=%d start=%.2f end=%.2f strength=%.2f topk=%.2f\n",
                opts.steps, opts.start_pct, opts.end_pct, opts.strength, opts.spark_topk);
    std::printf("========================================================================\n");

    // Build exact DiscreteFlow schedule & active-step mask
    const std::vector<float> sigmas_v = build_simple_sigmas(opts.steps, 1.0f, opts.shift_v);
    const H3TimestepSchedule sched = collect_unique_timesteps(
        sigmas_v, opts.shift_v, opts.shift_a, /*lock_audio=*/false,
        /*has_visual_cond=*/(n_cond_vid > 0), /*has_audio_cond=*/true);
    const std::vector<uint8_t> active_steps = compute_controlnet_active_steps(
        sigmas_v, opts.shift_v, opts.start_pct, opts.end_pct, opts.strength);
    const int32_t M_all = static_cast<int32_t>(sched.unique_t.size());

    hipStream_t compute_stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));

    kernels::BlasLtContext blas;
    std::string err;
    if (!blas.init(64ULL << 20, nullptr, &err)) {
        std::fprintf(stderr, "BlasLtContext::init failed: %s\n", err.c_str());
        return 1;
    }

    // Deterministic host inputs
    std::mt19937 rng(7788);
    std::normal_distribution<float> ndist(0.0f, 0.25f);

    constexpr int32_t kTimeEmbedDim = 2688;
    std::vector<__hip_bfloat16> h_t_emb(static_cast<size_t>(M_all) * kTimeEmbedDim);
    for (auto& v : h_t_emb) v = static_cast<__hip_bfloat16>(ndist(rng));

    StaticArena temb_arena;
    if (!temb_arena.init(h_t_emb.size() * sizeof(__hip_bfloat16) + 4096ULL)) {
        std::fprintf(stderr, "Failed allocating temb_arena\n");
        return 1;
    }
    auto* d_t_emb_all = static_cast<__hip_bfloat16*>(
        temb_arena.alloc(h_t_emb.size() * sizeof(__hip_bfloat16), 256));
    PinnedStagingBuffer io_stage;
    if (!io_stage.h2d(d_t_emb_all, h_t_emb.data(), h_t_emb.size() * sizeof(__hip_bfloat16), compute_stream)) {
        std::fprintf(stderr, "Failed uploading d_t_emb_all\n");
        return 1;
    }

    // -------------------------------------------------------------------------
    // 1. Stage 1: Active-step AdaLN Precomputation + 2-slot Weight Staging
    // -------------------------------------------------------------------------
    H3ControlNetGpu cn;
    if (!cn.load_and_precompute_adaln(
            opts.model_path, opts.strength, sched, active_steps,
            d_t_emb_all, M_all, blas, compute_stream, &err)) {
        std::fprintf(stderr, "H3ControlNetGpu::load_and_precompute_adaln failed: %s\n", err.c_str());
        return 1;
    }
    if (!cn.enabled()) {
        std::printf("ControlNet short-circuited (strength==0 or 0 active steps). Done.\n");
        return 0;
    }

    const auto& st = cn.stats();
    std::printf("[1. Active AdaLN & Weight Staging]\n");
    std::printf("  active_steps=%d/%d  M_ctrl=%d/%d  adaln_precomp=%.2f ms  adaln_vram=%.2f MiB\n",
                st.active_step_count, opts.steps, st.unique_active_t_count, M_all,
                st.adaln_precomp_ms, static_cast<double>(st.adaln_table_bytes) / (1024.0 * 1024.0));
    std::printf("  resident_vram=%.2f MiB  slots_vram=%.2f MiB  pinned_host=%.2f MiB (full_pinned=%d)  stage_time=%.2f ms\n",
                static_cast<double>(st.resident_weight_bytes) / (1024.0 * 1024.0),
                static_cast<double>(st.slot_vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(st.pinned_host_bytes) / (1024.0 * 1024.0),
                st.pinned_blocks_mode ? 1 : 0,
                st.weight_stage_ms);

    // -------------------------------------------------------------------------
    // 2. Stage 2: One-time control_proj_in Embed & Branch Init
    // -------------------------------------------------------------------------
    const size_t lat_numel = static_cast<size_t>(opts.c_ctrl) * static_cast<size_t>(opts.t_lat) *
                             static_cast<size_t>(opts.h_lat) * static_cast<size_t>(opts.w_lat);
    std::vector<float> h_ctrl_lat(lat_numel);
    for (auto& v : h_ctrl_lat) v = ndist(rng);

    if (!cn.init_control_embed(blas, h_ctrl_lat.data(), opts.c_ctrl,
                               opts.t_lat, opts.h_lat, opts.w_lat, compute_stream, &err)) {
        std::fprintf(stderr, "init_control_embed failed: %s\n", err.c_str());
        return 1;
    }
    if (!cn.init_branch(/*is_uncond=*/false, S, segments,
                        static_cast<int32_t>(segments.size()),
                        nullptr, nullptr, 0, 0, 0, 0, compute_stream, &err)) {
        std::fprintf(stderr, "init_branch failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[2. Stem Precompute & Branch Init]\n");
    std::printf("  embed_precomp=%.2f ms  embed_vram=%.2f MiB  n_vid=%d\n",
                cn.stats().embed_precomp_ms,
                static_cast<double>(cn.stats().embed_vram_bytes) / (1024.0 * 1024.0),
                cn.video_tokens());

    // Allocate shared H3BlockWorkspace matching base H3DiTBlock (zero extra scratch)
    H3Config cfg{};
    cfg.hidden_size = cn.hidden_size();
    cfg.num_layers = 50;
    cfg.num_heads = cn.num_heads();
    cfg.head_dim = cn.head_dim();
    cfg.ffn_size = cn.ffn_size();
    cfg.rot_dim = cn.rot_dim();
    cfg.adaln_in_dim = kTimeEmbedDim;
    cfg.adaln_out_features = 3 * 6 * cn.hidden_size();
    cfg.norm_eps = 1e-6f;
    cfg.qk_norm_eps = 1e-6f;

    const int32_t hidden = cfg.hidden_size;
    const int32_t half_rot = cfg.rot_dim / 2;
    const size_t ws_bytes = H3DiTBlock::workspace_bytes(cfg, S, M_all, 0, /*alloc_adaln_ws=*/false);
    const size_t h_bytes = static_cast<size_t>(S) * static_cast<size_t>(hidden) * sizeof(__hip_bfloat16);
    const size_t rope_bytes = static_cast<size_t>(S) * static_cast<size_t>(half_rot) * sizeof(float);

    StaticArena act_arena;
    if (!act_arena.init(ws_bytes + 2ULL * h_bytes + 2ULL * rope_bytes + (16ULL << 20))) {
        std::fprintf(stderr, "Failed allocating act_arena\n");
        return 1;
    }
    H3BlockWorkspace shared_ws{};
    if (!allocate_standalone_block_ws(cfg, act_arena, S, M_all, shared_ws, &err)) {
        std::fprintf(stderr, "allocate_standalone_block_ws failed: %s\n", err.c_str());
        return 1;
    }
    auto* d_h_orig = static_cast<__hip_bfloat16*>(act_arena.alloc(h_bytes, 256));
    auto* d_h_work = static_cast<__hip_bfloat16*>(act_arena.alloc(h_bytes, 256));
    auto* d_cos = static_cast<float*>(act_arena.alloc(rope_bytes, 256));
    auto* d_sin = static_cast<float*>(act_arena.alloc(rope_bytes, 256));
    if (!d_h_orig || !d_h_work || !d_cos || !d_sin) {
        std::fprintf(stderr, "act_arena sub-alloc failed\n");
        return 1;
    }

    std::vector<__hip_bfloat16> h_init(static_cast<size_t>(S) * static_cast<size_t>(hidden));
    for (auto& v : h_init) v = static_cast<__hip_bfloat16>(ndist(rng));
    std::vector<float> h_cos(static_cast<size_t>(S) * static_cast<size_t>(half_rot));
    std::vector<float> h_sin(static_cast<size_t>(S) * static_cast<size_t>(half_rot));
    for (size_t i = 0; i < h_cos.size(); ++i) {
        const float ang = ndist(rng);
        h_cos[i] = std::cos(ang);
        h_sin[i] = std::sin(ang);
    }
    if (!io_stage.h2d(d_h_orig, h_init.data(), h_bytes, compute_stream) ||
        !io_stage.h2d(d_cos, h_cos.data(), rope_bytes, compute_stream) ||
        !io_stage.h2d(d_sin, h_sin.data(), rope_bytes, compute_stream)) {
        std::fprintf(stderr, "Failed uploading synthetic activations/RoPE\n");
        return 1;
    }

    // Build step-0 ModSegments matching H3Model::fill_step_mod_segments
    const auto& sm0 = sched.step_maps[0];
    std::vector<ModSegment> base_mod_segs(segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& s = segments[i];
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        int32_t t_idx = sm0.idx_v;
        int32_t tag = 0; // 0=visual, 1=text, 2=audio
        switch (kind) {
            case H3SegmentKind::Text:      t_idx = sm0.idx_v; tag = 1; break;
            case H3SegmentKind::CondVideo: t_idx = (sm0.idx_vcond >= 0) ? sm0.idx_vcond : sm0.idx_v; tag = 0; break;
            case H3SegmentKind::RefAudio:  t_idx = (sm0.idx_acond >= 0) ? sm0.idx_acond : sm0.idx_a; tag = 2; break;
            case H3SegmentKind::Audio:     t_idx = sm0.idx_a; tag = 2; break;
            case H3SegmentKind::Video:     t_idx = sm0.idx_v; tag = 0; break;
        }
        base_mod_segs[i] = ModSegment{s.start, s.stop, t_idx * 3 + tag};
    }
    if (!cn.prepare_step_segments(false, base_mod_segs.data(), static_cast<int32_t>(base_mod_segs.size()),
                                  compute_stream, &err)) {
        std::fprintf(stderr, "prepare_step_segments failed: %s\n", err.c_str());
        return 1;
    }
    HIP_CHECK(hipStreamSynchronize(compute_stream));

    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    // -------------------------------------------------------------------------
    // 3. Measure 2-Slot Async PCIe Gen5 H2D Bandwidth & Overlapped Stall
    // -------------------------------------------------------------------------
    {
        // Unoverlapped single-block H2D via preload_block0
        std::vector<double> dma_samples;
        for (int i = 0; i < 5; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!cn.preload_block0(compute_stream, &err)) {
                std::fprintf(stderr, "preload_block0 failed: %s\n", err.c_str());
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();
            dma_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double med_dma_ms = percentile_sorted(dma_samples, 0.50);
        const double blk_gb = static_cast<double>(cn.block_layout().total_bytes) / 1e9;
        std::printf("[3. 2-Slot Async PCIe Gen5 Streaming]\n");
        std::printf("  block_packet=%.2f MiB  H2D_median=%.2f ms (%.2f GB/s)\n",
                    static_cast<double>(cn.block_layout().total_bytes) / (1024.0 * 1024.0),
                    med_dma_ms, (med_dma_ms > 0.0) ? (blk_gb / (med_dma_ms * 1e-3)) : 0.0);
    }

    auto run_all_blocks_once = [&](bool use_spark, std::vector<double>* per_blk_ms) -> bool {
        HIP_CHECK(hipMemcpyAsync(d_h_work, d_h_orig, h_bytes, hipMemcpyDeviceToDevice, compute_stream));
        if (!cn.before_block0(false, d_h_work, shared_ws, blas, compute_stream, &err)) {
            return false;
        }
        if (per_blk_ms) {
            per_blk_ms->assign(static_cast<size_t>(cn.num_blocks()), 0.0);
        }
        for (int32_t k = 0; k < cn.num_blocks(); ++k) {
            hipEvent_t e_pre = nullptr, e_post = nullptr;
            if (per_blk_ms) {
                HIP_CHECK(hipEventCreate(&e_pre));
                HIP_CHECK(hipEventCreate(&e_post));
                HIP_CHECK(hipEventRecord(e_pre, compute_stream));
            }
            if (!cn.after_block(k, false, d_h_work, d_cos, d_sin, shared_ws, blas,
                                use_spark, opts.spark_topk, 0, spark_sink_kv1, compute_stream, &err)) {
                if (e_pre) (void)hipEventDestroy(e_pre);
                if (e_post) (void)hipEventDestroy(e_post);
                return false;
            }
            if (per_blk_ms) {
                HIP_CHECK(hipEventRecord(e_post, compute_stream));
                HIP_CHECK(hipEventSynchronize(e_post));
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, e_pre, e_post));
                (*per_blk_ms)[static_cast<size_t>(k)] = static_cast<double>(ms);
                HIP_CHECK(hipEventDestroy(e_pre));
                HIP_CHECK(hipEventDestroy(e_post));
            }
        }
        if (!cn.join_dma_on_compute_stream(compute_stream, &err)) {
            return false;
        }
        return true;
    };

    auto bench_mode = [&](const char* label, bool use_spark) -> bool {
        for (int i = 0; i < opts.warmup; ++i) {
            if (!run_all_blocks_once(use_spark, nullptr)) {
                std::fprintf(stderr, "%s warmup failed: %s\n", label, err.c_str());
                return false;
            }
            HIP_CHECK(hipStreamSynchronize(compute_stream));
        }

        // Per-block breakdown to verify exposed H2D stall (< 0.5 ms/blk):
        // block 0 is preloaded (0 H2D wait) with identical FLOPs to blocks 1..9.
        std::vector<double> blk_ms;
        if (!run_all_blocks_once(use_spark, &blk_ms)) {
            std::fprintf(stderr, "%s per-block stall probe failed: %s\n", label, err.c_str());
            return false;
        }
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        double blk0_ms = blk_ms.empty() ? 0.0 : blk_ms[0];
        std::vector<double> blk1n_ms;
        if (blk_ms.size() > 1) {
            blk1n_ms.assign(blk_ms.begin() + 1, blk_ms.end());
        }
        const double blk1n_med = percentile_sorted(blk1n_ms, 0.50);
        const double exposed_stall_ms = std::max(0.0, blk1n_med - blk0_ms);

        std::vector<double> step_ms;
        step_ms.reserve(static_cast<size_t>(opts.iters));
        for (int i = 0; i < opts.iters; ++i) {
            HIP_CHECK(hipEventRecord(ev0, compute_stream));
            if (!run_all_blocks_once(use_spark, nullptr)) {
                std::fprintf(stderr, "%s iter failed: %s\n", label, err.c_str());
                return false;
            }
            HIP_CHECK(hipEventRecord(ev1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            step_ms.push_back(static_cast<double>(ms));
        }

        const double med = percentile_sorted(step_ms, 0.50);
        const double p90 = percentile_sorted(step_ms, 0.90);
        std::printf("[4. %s Eager (before_block0 + 10x after_block)]\n", label);
        std::printf("  10-block median=%.2f ms (%.2f ms/blk)  P90=%.2f ms  "
                    "blk0=%.2f ms  blk1..9_med=%.2f ms  exposed_h2d_stall=%.3f ms/blk\n",
                    med, med / static_cast<double>(cn.num_blocks()), p90,
                    blk0_ms, blk1n_med, exposed_stall_ms);

        // Verify audio-row masking & cross-stream HIP Graph capture parity
        std::vector<__hip_bfloat16> h_eager(h_init.size());
        if (!io_stage.d2h(h_eager.data(), d_h_work, h_bytes, compute_stream)) {
            std::fprintf(stderr, "d2h eager output failed\n");
            return false;
        }

        if (opts.check_graph && cn.supports_graph_capture()) {
            if (!cn.preload_block0(compute_stream, &err)) {
                std::fprintf(stderr, "preload_block0 before graph failed: %s\n", err.c_str());
                return false;
            }
            GraphRunner graph;
            if (!graph.begin_capture(compute_stream)) {
                std::fprintf(stderr, "%s GraphRunner::begin_capture failed\n", label);
                return false;
            }
            if (!run_all_blocks_once(use_spark, nullptr)) {
                (void)graph.end_capture_and_instantiate(compute_stream);
                graph.reset();
                std::fprintf(stderr, "%s graph capture body failed: %s\n", label, err.c_str());
                return false;
            }
            if (!graph.end_capture_and_instantiate(compute_stream)) {
                std::fprintf(stderr, "%s GraphRunner::end_capture_and_instantiate failed\n", label);
                return false;
            }

            // Warmup & time graph replay
            if (!graph.launch(compute_stream)) {
                std::fprintf(stderr, "%s graph warmup launch failed\n", label);
                return false;
            }
            HIP_CHECK(hipStreamSynchronize(compute_stream));

            std::vector<double> g_ms;
            g_ms.reserve(static_cast<size_t>(opts.iters));
            for (int i = 0; i < opts.iters; ++i) {
                HIP_CHECK(hipEventRecord(ev0, compute_stream));
                if (!graph.launch(compute_stream)) {
                    std::fprintf(stderr, "%s graph launch failed\n", label);
                    return false;
                }
                HIP_CHECK(hipEventRecord(ev1, compute_stream));
                HIP_CHECK(hipEventSynchronize(ev1));
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
                g_ms.push_back(static_cast<double>(ms));
            }

            std::vector<__hip_bfloat16> h_graph(h_init.size());
            if (!io_stage.d2h(h_graph.data(), d_h_work, h_bytes, compute_stream)) {
                std::fprintf(stderr, "d2h graph output failed\n");
                return false;
            }
            const RelMetrics rm = compare_bf16_and_audio_mask(h_graph, h_eager, h_init, hidden, segments);
            const double g_med = percentile_sorted(g_ms, 0.50);
            const double g_p90 = percentile_sorted(g_ms, 0.90);
            std::printf("  [%s HIP Graph] median=%.2f ms (%.2f ms/blk)  P90=%.2f ms  "
                        "eager_vs_graph_relL2=%.3e  audio_mask_max_abs=%.3e\n",
                        label, g_med, g_med / static_cast<double>(cn.num_blocks()),
                        g_p90, rm.rel_l2, rm.audio_max_abs);
            if (rm.audio_max_abs != 0.0) {
                std::fprintf(stderr, "ERROR: audio rows modified (audio_mask_max_abs=%.6g)!\n", rm.audio_max_abs);
                return false;
            }
            if (rm.rel_l2 > 1e-3) {
                std::fprintf(stderr, "ERROR: HIP Graph output mismatch (relL2=%.6g)!\n", rm.rel_l2);
                return false;
            }
        }
        return true;
    };

    if (opts.run_dense && !bench_mode("Dense", /*use_spark=*/false)) return 1;
    if (opts.run_spark && !bench_mode("Spark", /*use_spark=*/true)) return 1;

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("========================================================================\n");
    std::printf("VRAM used: %.2f MiB / %.2f MiB\n",
                static_cast<double>(total_b - free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::printf("PASS\n");

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    cn.release();
    io_stage.release();
    act_arena.release();
    temb_arena.release();
    blas.release();
    HIP_CHECK(hipStreamDestroy(compute_stream));
    return 0;
}

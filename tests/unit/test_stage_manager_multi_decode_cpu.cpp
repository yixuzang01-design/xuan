#include "app/h3_multi_decode.hpp"
#include "app/h3_stage_manager.hpp"
#include "app/h3_twopass_orchestrator.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_latent_relay.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace r9700::app;
using namespace r9700::models::h3;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

void test_stage_manager_hotswap_and_lru() {
    uint64_t mock_base = 512ULL << 20;
    uint64_t mock_used = mock_base;
    int64_t mock_pf = 0;
    int teardown_calls = 0;

    StageResidencyPolicy pol{};
    pol.allow_dit_image_residency = true;
    pol.allow_dit_video_residency = true;
    pol.cond_lru_capacity = 3;
    pol.max_post_free_leak_mib = 0;

    StageTeardownHooks hooks{};
    hooks.sync_device = [](std::string*) { return true; };
    hooks.release_vmm_blocks = [&]() {
        ++teardown_calls;
        mock_used = mock_base;
    };
    hooks.query_vram_used_bytes = [&]() { return mock_used; };
    hooks.query_vram_baseline_bytes = [&]() { return mock_base; };
    hooks.query_pf_count = [&]() { return mock_pf; };

    H3StageManager mgr(pol, hooks);
    StageTransitionRecord rec{};
    std::string err;

    // IDLE -> DIT_VIDEO
    CHECK(mgr.transition_to(ActiveStage::DIT_VIDEO, "video_dit.st", &rec, &err), "enter DIT_VIDEO");
    CHECK(!rec.resident_hit, "first enter is not resident hit");
    CHECK(mgr.current_stage() == ActiveStage::DIT_VIDEO, "stage == DIT_VIDEO");
    mock_used = mock_base + (20ULL << 30);

    // Same-model DIT_VIDEO -> resident hit (0 teardowns)
    CHECK(mgr.transition_to(ActiveStage::DIT_VIDEO, "video_dit.st", &rec, &err), "resident hit DIT_VIDEO");
    CHECK(rec.resident_hit, "resident_hit expected");
    CHECK(teardown_calls == 0, "no teardown on resident hit");

    // Hot-swap DIT_VIDEO -> DIT_IMAGE must teardown with 0 MiB leak
    CHECK(mgr.transition_to(ActiveStage::DIT_IMAGE, "image_dit.st", &rec, &err), "hotswap to DIT_IMAGE");
    CHECK(!rec.resident_hit, "hotswap is not resident hit");
    CHECK(teardown_calls == 1, "one teardown on hotswap");
    CHECK(rec.vmm_post_free_mib == 0, "vmm_post_free_mib == 0");
    CHECK(mgr.current_stage() == ActiveStage::DIT_IMAGE, "stage == DIT_IMAGE");

    // Resident hit on DIT_IMAGE
    CHECK(mgr.transition_to(ActiveStage::DIT_IMAGE, "image_dit.st", &rec, &err), "resident hit DIT_IMAGE");
    CHECK(rec.resident_hit, "DIT_IMAGE resident hit");
    CHECK(mgr.resident_hits() == 2, "total resident hits == 2");

    // 4 KiB KFD jitter must floor to 0 MiB (no false leak alarm)
    hooks.release_vmm_blocks = [&]() {
        ++teardown_calls;
        mock_used = mock_base + 4096ULL;
    };
    mgr.set_hooks(hooks);
    CHECK(mgr.transition_to(ActiveStage::DIT_VIDEO, "video_dit.st", &rec, &err), "4 KiB jitter floors to 0 MiB and succeeds");
    CHECK(rec.vmm_post_free_mib == 0, "4 KiB jitter floors to 0 MiB");

    // Leak detection must reject transition when post_free > max_post_free_leak_mib
    hooks.release_vmm_blocks = [&]() {
        ++teardown_calls;
        mock_used = mock_base + (64ULL << 20); // 64 MiB leak!
    };
    mgr.set_hooks(hooks);
    CHECK(!mgr.transition_to(ActiveStage::VAE_IMAGE, "vae", &rec, &err), "leak must fail transition");
    CHECK(rec.vmm_post_free_mib == 64, "reported 64 MiB leak");

    // Cond LRU capacity == 3
    mgr.record_cond_cache_access("k1");
    mgr.record_cond_cache_access("k2");
    mgr.record_cond_cache_access("k3");
    mgr.record_cond_cache_access("k1"); // promote k1
    mgr.record_cond_cache_access("k4"); // evicts k2
    CHECK(mgr.cond_cache_size() == 3, "LRU size capped at 3");
    CHECK(mgr.has_cond_cache_key("k1"), "k1 retained");
    CHECK(!mgr.has_cond_cache_key("k2"), "k2 evicted");
    CHECK(mgr.has_cond_cache_key("k4"), "k4 present");

    const std::string js = mgr.status_json();
    CHECK(js.find("\"active_stage\"") != std::string::npos, "status_json has active_stage");
}

void test_multi_decode_stitch_and_exit2() {
    const fs::path tmp_dir = fs::temp_directory_path() / "r9700_v051_multi_dec_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int32_t vc = 24, vh = 4, vw = 6, ac = 32, ast = 2;
    // Exact MiniMax-H3 {1,4,4,4,4} period-5 grid:
    //   seg0: vt=12 (39 px, 65 aud), seg1: vt=22 (73 px, 122 aud), overlap K=7 (22 px, 37 aud)
    //   stitched 2-seg: vt=27 (90 px, 150 aud, 0.000 ms drift)
    //   stitched 4-seg (12+22+22+22, K=7): vt=57 (192 px, 320 aud, 0.000 ms drift)
    const int32_t t0 = 12;
    const int32_t t1 = 22;
    const int32_t k_ov = 7;
    const int32_t a0 = relay_audio_latents_for_video_span(t0, 24, 40);
    const int32_t a1 = relay_audio_latents_for_video_span(t1, 24, 40);
    const int32_t a_ov = relay_audio_latents_for_video_span(k_ov, 24, 40);
    CHECK(relay_pixel_frames_h3(t0) == 39 && a0 == 65, "vt=12 -> 39px/65a");
    CHECK(relay_pixel_frames_h3(t1) == 73 && a1 == 122, "vt=22 -> 73px/122a");
    CHECK(relay_pixel_frames_h3(37) == 124 && relay_audio_latents_for_video_span(37, 24, 40) == 207, "vt=37 -> 124px/207a");
    CHECK(a_ov == 37, "K_lat=7 -> 37a");

    std::vector<float> v0(static_cast<size_t>(vc) * t0 * vh * vw, 1.0f);
    std::vector<float> au0(static_cast<size_t>(ac) * ast * a0, 0.25f);
    std::vector<float> v1(static_cast<size_t>(vc) * t1 * vh * vw, 2.0f);
    std::vector<float> au1(static_cast<size_t>(ac) * ast * a1, 0.75f);
    std::vector<float> v_bad(static_cast<size_t>(vc) * t1 * (vh + 2) * vw, 2.0f);

    H3LatentV2Metadata m0{};
    m0.fps = 24; m0.aud_hz = 40; m0.pixel_frames = relay_pixel_frames_h3(t0);
    m0.overlap_k_lat = 0; m0.overlap_aud_lat = 0; m0.segment_index = 0;

    H3LatentV2Metadata m1{};
    m1.fps = 24; m1.aud_hz = 40; m1.pixel_frames = relay_pixel_frames_h3(t1);
    m1.overlap_k_lat = k_ov; m1.overlap_aud_lat = a_ov; m1.segment_index = 1;

    const std::string p0 = (tmp_dir / "seg0.latent").string();
    const std::string p1 = (tmp_dir / "seg1.latent").string();
    const std::string pbad = (tmp_dir / "seg_bad.latent").string();
    std::string err;
    CHECK(write_latent_container_v2(p0, v0.data(), {vc, t0, vh, vw}, au0.data(), {ac, ast, a0}, m0, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg0");
    CHECK(write_latent_container_v2(p1, v1.data(), {vc, t1, vh, vw}, au1.data(), {ac, ast, a1}, m1, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg1");
    CHECK(write_latent_container_v2(pbad, v_bad.data(), {vc, t1, vh + 2, vw}, au1.data(), {ac, ast, a1}, m1, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg_bad");

    // Valid 2-segment decode via mock hooks (chunk_t <= 7 enforced, exact H3 pixel emission)
    MultiDecodeRequest req{};
    req.segment_paths = {p0, p1};
    req.output_mp4_path = (tmp_dir / "out.mp4").string();
    req.temporal_chunk_latents = 7;

    int chunks_seen = 0;
    int max_chunk_t_seen = 0;
    int32_t emitted_px_sum = 0;
    bool contiguous_px = true;
    MultiDecodeHooks hooks{};
    hooks.decode_video_chunk = [&](const MultiDecodeVideoChunk& ch, std::string*) {
        ++chunks_seen;
        if (ch.chunk_t > max_chunk_t_seen) max_chunk_t_seen = ch.chunk_t;
        if (ch.emit_pixel_start != emitted_px_sum || ch.emit_pixel_count <= 0) contiguous_px = false;
        emitted_px_sum += ch.emit_pixel_count;
        return ch.chunk_t <= kMultiDecodeMaxTemporalChunkLatents;
    };
    MultiDecodeResult res{};
    const int rc = execute_multi_segment_decode(req, hooks, &res);
    CHECK(rc == 0, "valid 2-segment decode returns 0");
    CHECK(res.total_vid_latents == 27, "stitched video latent count == 27");
    CHECK(res.total_pixel_frames == 90, "stitched pixel frames == 90");
    CHECK(res.total_aud_latents == 150, "stitched audio latent count == 150");
    CHECK(std::fabs(res.av_drift_ms) < 1e-6, "AV phase drift == 0.0 ms");
    CHECK(chunks_seen >= 2 && max_chunk_t_seen <= 7, "causal temporal chunking <= 7 latents");
    CHECK(contiguous_px && emitted_px_sum == res.total_pixel_frames, "emitted_px == total_pixel_frames without duplication");

    // Valid 4-segment decode: 12 + 22 + 22 + 22 with K=7 => vt=57, 192px, 320a, 0.0ms drift
    MultiDecodeRequest req4 = req;
    req4.segment_paths = {p0, p1, p1, p1};
    chunks_seen = 0;
    max_chunk_t_seen = 0;
    emitted_px_sum = 0;
    contiguous_px = true;
    MultiDecodeResult res4{};
    const int rc4 = execute_multi_segment_decode(req4, hooks, &res4);
    CHECK(rc4 == 0, "valid 4-segment decode returns 0");
    CHECK(res4.total_vid_latents == 57, "4-seg stitched video latent count == 57");
    CHECK(res4.total_pixel_frames == 192, "4-seg stitched pixel frames == 192");
    CHECK(res4.total_aud_latents == 320, "4-seg stitched audio latent count == 320");
    CHECK(std::fabs(res4.av_drift_ms) < 1e-6, "4-seg AV phase drift == 0.0 ms");
    CHECK(chunks_seen >= 2 && max_chunk_t_seen <= 7, "4-seg causal temporal chunking <= 7 latents");
    CHECK(contiguous_px && emitted_px_sum == res4.total_pixel_frames, "4-seg emitted_px == total_pixel_frames");

    // Mismatched resolution MUST exit with Exit Code 2 BEFORE invoking any decode hook
    MultiDecodeRequest bad_req = req;
    bad_req.segment_paths = {p0, pbad};
    int bad_hook_calls = 0;
    hooks.decode_video_chunk = [&](const MultiDecodeVideoChunk&, std::string*) {
        ++bad_hook_calls;
        return true;
    };
    MultiDecodeResult bad_res{};
    const int bad_rc = execute_multi_segment_decode(bad_req, hooks, &bad_res);
    CHECK(bad_rc == kLatentCompatMismatchExitCode, "mismatched segment exits with Exit Code 2");
    CHECK(bad_hook_calls == 0, "no GPU/decode hook invoked on mismatch");

    fs::remove_all(tmp_dir, ec);
}

void test_from_latent_transposed_shape_guard() {
    const fs::path tmp_dir = fs::temp_directory_path() / "r9700_v052_from_latent_shape_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Save a portrait 544x960 B1 latent ([1, 24, 2, 60, 34]) with identical numel to landscape 960x544 ([1, 24, 2, 34, 60])
    const std::string lat_path = (tmp_dir / "portrait_544x960.latent.safetensors").string();
    H3TwoPassLatentBundle b{};
    b.meta.mode = "t2va";
    b.meta.width = 544;
    b.meta.height = 960;
    b.meta.frames = 5;
    b.meta.text_tokens = 4;
    b.meta.text_dim = 16;
    b.meta.b1_video_shape = {1, 24, 2, 60, 34};
    b.meta.b1_audio_shape = {1, 32, 2, 8};
    b.b1_video_latent.assign(24u * 2u * 60u * 34u, 0.1f);
    b.b1_audio_latent.assign(32u * 2u * 8u, 0.0f);
    b.text_embed.assign(4u * 16u, 0.2f);
    std::string err;
    CHECK(H3CondIO::save_twopass_latent_bundle(lat_path, b, &err), "save portrait 544x960 bundle");

    // Plan a landscape 960x544 -> 1920x1088 two-pass --from-latent run
    ParityCliRequest req{};
    req.mode = H3GenerationMode::T2VA;
    req.mode_explicit = true;
    req.prompt = "shape mismatch test";
    req.width = 960;
    req.height = 544;
    req.width_explicit = true;
    req.height_explicit = true;
    req.frames = 5;
    req.frames_explicit = true;
    req.twopass = true;
    req.pass2_width = 1920;
    req.pass2_height = 1088;
    req.from_latent_path = lat_path;

    TwoPassBackendHooks hooks{};
    hooks.run_dit_pass = [](const FullModeExecutionPlan&, const DitPassInvokeContext&, DitPassResult&, std::string*) { return true; };
    hooks.run_upscaler_3d = [](const FullModeExecutionPlan&, const Upscale3DInvokeContext&, std::vector<float>&, std::string*) { return true; };
    hooks.run_vae_mux = [](const FullModeExecutionPlan&, const VaeMuxInvokeContext&, std::string*) { return true; };

    TwoPassExecutionResult out{};
    err.clear();
    CHECK(!execute_parity_pipeline(req, hooks, out, &err), "960x544 plan must reject equal-product 544x960 --from-latent");
    CHECK(err.find("b1_video_shape") != std::string::npos, "error reports per-axis b1_video_shape mismatch");

    fs::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_stage_manager_hotswap_and_lru();
    test_multi_decode_stitch_and_exit2();
    test_from_latent_transposed_shape_guard();
    if (g_failures == 0) {
        std::printf("[PASS] test_stage_manager_multi_decode_cpu: all tests passed (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_stage_manager_multi_decode_cpu: %d failure(s)\n", g_failures);
    return 1;
}

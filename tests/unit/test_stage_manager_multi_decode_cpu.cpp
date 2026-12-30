#include "app/h3_multi_decode.hpp"
#include "app/h3_stage_manager.hpp"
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
    const int32_t t0 = 10; // pixel_frames = 1 + 4*9 = 37, aud = 60
    const int32_t t1 = 10; // overlap k=4 => stitched T = 16, aud = 100, exact 0.0ms drift
    const int32_t a0 = relay_audio_latents_for_video_span(t0, 24, 40);
    const int32_t a1 = relay_audio_latents_for_video_span(t1, 24, 40);

    std::vector<float> v0(static_cast<size_t>(vc) * t0 * vh * vw, 1.0f);
    std::vector<float> au0(static_cast<size_t>(ac) * ast * a0, 0.25f);
    std::vector<float> v1(static_cast<size_t>(vc) * t1 * vh * vw, 2.0f);
    std::vector<float> au1(static_cast<size_t>(ac) * ast * a1, 0.75f);
    std::vector<float> v_bad(static_cast<size_t>(vc) * t1 * (vh + 2) * vw, 2.0f);

    H3LatentV2Metadata m0{};
    m0.fps = 24; m0.aud_hz = 40; m0.pixel_frames = relay_pixel_frames_4x(t0);
    m0.overlap_k_lat = 0; m0.overlap_aud_lat = 0; m0.segment_index = 0;

    H3LatentV2Metadata m1{};
    m1.fps = 24; m1.aud_hz = 40; m1.pixel_frames = relay_pixel_frames_4x(t1);
    m1.overlap_k_lat = 4; m1.overlap_aud_lat = relay_audio_latents_for_video_span(4, 24, 40); m1.segment_index = 1;

    const std::string p0 = (tmp_dir / "seg0.latent").string();
    const std::string p1 = (tmp_dir / "seg1.latent").string();
    const std::string pbad = (tmp_dir / "seg_bad.latent").string();
    std::string err;
    CHECK(write_latent_container_v2(p0, v0.data(), {vc, t0, vh, vw}, au0.data(), {ac, ast, a0}, m0, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg0");
    CHECK(write_latent_container_v2(p1, v1.data(), {vc, t1, vh, vw}, au1.data(), {ac, ast, a1}, m1, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg1");
    CHECK(write_latent_container_v2(pbad, v_bad.data(), {vc, t1, vh + 2, vw}, au1.data(), {ac, ast, a1}, m1, LatentPayloadDType::BF16, LatentPayloadDType::F32, &err), "write seg_bad");

    // Valid multi-segment decode via mock hooks (chunk_t <= 17 enforced)
    MultiDecodeRequest req{};
    req.segment_paths = {p0, p1};
    req.output_mp4_path = (tmp_dir / "out.mp4").string();
    req.temporal_chunk_latents = 7;

    int chunks_seen = 0;
    int max_chunk_t_seen = 0;
    MultiDecodeHooks hooks{};
    hooks.decode_video_chunk = [&](const MultiDecodeVideoChunk& ch, std::string*) {
        ++chunks_seen;
        if (ch.chunk_t > max_chunk_t_seen) max_chunk_t_seen = ch.chunk_t;
        return ch.chunk_t <= kMultiDecodeMaxTemporalChunkLatents;
    };
    MultiDecodeResult res{};
    const int rc = execute_multi_segment_decode(req, hooks, &res);
    CHECK(rc == 0, "valid multi-segment decode returns 0");
    CHECK(res.total_vid_latents == (t0 + t1 - 4), "stitched video latent count == 16");
    CHECK(res.total_aud_latents == (a0 + a1 - m1.overlap_aud_lat), "stitched audio latent count == 100");
    CHECK(std::fabs(res.av_drift_ms) < 1e-6, "AV phase drift == 0.0 ms");
    CHECK(chunks_seen >= 2 && max_chunk_t_seen <= 7, "causal temporal chunking <= 7 latents");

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

} // namespace

int main() {
    test_stage_manager_hotswap_and_lru();
    test_multi_decode_stitch_and_exit2();
    if (g_failures == 0) {
        std::printf("[PASS] test_stage_manager_multi_decode_cpu: all tests passed (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_stage_manager_multi_decode_cpu: %d failure(s)\n", g_failures);
    return 1;
}

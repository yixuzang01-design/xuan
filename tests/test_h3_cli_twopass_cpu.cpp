#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include "app/h3_parity_cli_args.hpp"
#include "app/h3_twopass_orchestrator.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace r9700::app;
using namespace r9700::models::h3;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg)     \
                      << std::endl;                                                     \
            return false;                                                               \
        }                                                                               \
    } while (0)

struct MockBackendState {
    std::vector<DitPassInvokeContext> dit_calls;
    Upscale3DInvokeContext last_upscale{};
    VaeMuxInvokeContext last_mux{};
    int32_t stage_a_calls = 0;
    int32_t upscale_calls = 0;
    int32_t mux_calls = 0;
    int32_t ref_video_enc_calls = 0;
    int32_t ref_audio_enc_calls = 0;
    uint64_t simulated_delta_mib = 12;
    bool force_silent_ref_video = false;
    bool fail_dit_b1 = false;
    std::filesystem::path scratch_dir;
};

TwoPassBackendHooks make_mock_hooks(MockBackendState& st) {
    TwoPassBackendHooks h{};
    h.run_stage_a = [&](const FullModeExecutionPlan& plan, StageACondArtifacts& cond, std::string*) -> bool {
        ++st.stage_a_calls;
        cond.text_embed.assign(static_cast<size_t>(cond.text_tokens * 64), 0.125f);
        if (plan.validated.cfg_plan.enabled) {
            cond.neg_text_embed.assign(static_cast<size_t>(cond.neg_text_tokens * 64), -0.0625f);
        }
        return true;
    };
    h.encode_ref_video_cpu = [&](const std::string& path, int32_t tw, int32_t th, int32_t max_f,
                                 bool single_img, EncodedRefVideoPayload& out, std::string*) -> bool {
        ++st.ref_video_enc_calls;
        int32_t vt = single_img ? 1 : temporal_shape(max_f).video_latent_t;
        int32_t lh = tw > 0 ? (th / 16) : 1, lw = tw > 0 ? (tw / 16) : 1;
        out.video_shape = {1, 24, vt, lh, lw};
        size_t n = static_cast<size_t>(24 * vt * lh * lw);
        float base = static_cast<float>((path.size() % 11) + 1) * 0.25f;
        out.video_latent.assign(n, base);
        out.has_audio = !single_img && !st.force_silent_ref_video;
        if (out.has_audio) {
            int32_t at = temporal_shape(max_f).audio_latent_t;
            out.audio_shape = {1, 32, 2, at};
            out.audio_latent.assign(static_cast<size_t>(64 * at), 0.15f);
        } else {
            out.audio_shape = {1, 32, 2, 0};
            out.audio_latent.clear();
        }
        return true;
    };
    h.encode_ref_audio_cpu = [&](const std::string&, int32_t target_at,
                                 EncodedRefAudioPayload& out, std::string*) -> bool {
        ++st.ref_audio_enc_calls;
        int32_t at = std::max<int32_t>(1, target_at);
        out.audio_shape = {1, 32, 2, at};
        out.audio_latent.resize(static_cast<size_t>(64 * at));
        for (size_t i = 0; i < out.audio_latent.size(); ++i) {
            out.audio_latent[i] = 0.5f + 0.001f * static_cast<float>(i % 97);
        }
        return true;
    };
    h.run_dit_pass = [&](const FullModeExecutionPlan&, const DitPassInvokeContext& ctx,
                         DitPassResult& out_res, std::string* err) -> bool {
        st.dit_calls.push_back(ctx);
        if (st.fail_dit_b1 && ctx.pass_index == 1) {
            if (err) *err = "simulated Stage B1 error";
            return false;
        }
        float lora_gain = 1.0f;
        for (const auto& l : ctx.active_loras) lora_gain += 0.1f * l.strength;
        auto vel_fn = [&](const H3DualPassStepPlan& sp, bool is_uncond, const float* vx, const float* ax,
                          float* ov, float* oa, std::string*) -> bool {
            float bias = is_uncond ? -0.05f : (0.10f * lora_gain);
            for (size_t i = 0; i < ctx.video_numel; ++i) ov[i] = -0.35f * vx[i] + bias;
            for (size_t i = 0; i < ctx.audio_numel; ++i) {
                oa[i] = sp.lock_audio ? 0.0f : (-0.25f * ax[i] + bias);
            }
            return true;
        };
        return run_cpu_euler_dit_pass(ctx, vel_fn, out_res, err);
    };
    h.run_upscaler_3d = [&](const FullModeExecutionPlan&, const Upscale3DInvokeContext& ctx,
                            std::vector<float>& out_up, std::string*) -> bool {
        ++st.upscale_calls;
        st.last_upscale = ctx;
        int64_t T = ctx.input_shape[2], H = ctx.input_shape[3], W = ctx.input_shape[4];
        int64_t H2 = ctx.target_shape[3], W2 = ctx.target_shape[4];
        out_up.resize(static_cast<size_t>(24 * T * H2 * W2));
        for (int64_t c = 0; c < 24; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t y = 0; y < H2; ++y) {
                    for (int64_t x = 0; x < W2; ++x) {
                        size_t si = static_cast<size_t>(((c * T + t) * H + (y / 2)) * W + (x / 2));
                        size_t di = static_cast<size_t>(((c * T + t) * H2 + y) * W2 + x);
                        out_up[di] = ctx.input_video_latent[si];
                    }
                }
            }
        }
        return true;
    };
    h.run_vae_mux = [&](const FullModeExecutionPlan&, const VaeMuxInvokeContext& ctx, std::string*) -> bool {
        ++st.mux_calls;
        st.last_mux = ctx;
        std::ofstream ofs(ctx.out_path, std::ios::binary);
        const char kHeader[] = "MOCK_MP4_OK";
        ofs.write(kHeader, sizeof(kHeader) - 1);
        return ofs.good();
    };
    h.release_stage_vmm = [&](H3PipelineStageId, const std::string&, uint64_t* out_delta, std::string*) -> bool {
        if (out_delta) *out_delta = st.simulated_delta_mib;
        return true;
    };
    return h;
}

// [1] T2VA arbitrary 32-aligned WxH (832x480) + 17k+5 lengths (5s=124, 10s=243, 15s=362)
bool test_1_t2va_resolutions_and_durations(const std::filesystem::path& dir) {
    for (int32_t frames : {124, 243, 362, 56}) {
        std::string out_mp4 = (dir / ("t2va_" + std::to_string(frames) + ".mp4")).string();
        std::vector<std::string> args = {
            "--mode", "t2va", "--width", "832", "--height", "480",
            "--frames", std::to_string(frames), "--steps", "6",
            "--shift-v", "12.0", "--shift-a", "3.0",
            "--prompt", "cinematic ocean waves with thunder", "--out", out_mp4
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), err);
        CHECK_TRUE(plan.validated.mode == H3GenerationMode::T2VA, "mode T2VA");
        CHECK_TRUE(plan.validated.aligned_width == 832 && plan.validated.aligned_height == 480, "832x480 canvas");
        CHECK_TRUE(plan.validated.temporal.frame_count == frames, "exact 17k+5 frames");

        MockBackendState st{};
        TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline_plan(plan, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(res.completed && !res.is_twopass, "single-pass completed");
        CHECK_TRUE((res.stage_order == std::vector<std::string>{"A", "B1", "D"}), "A->B1->D order");
        CHECK_TRUE((res.vmm_release_order == std::vector<std::string>{"A", "B1", "D"}), "VMM release order");
    }
    std::cout << "[PASS 1] T2VA 832x480 + 17k+5 (124/243/362/56) CLI & Orchestration PASSED!\n";
    return true;
}

// [2] Ref2VA (3 images + --ref-image-size int & match/max + Server JSON parity)
bool test_2_ref2va_3pics_and_server_json(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "ref2va_3pic.mp4").string();
    std::vector<std::string> args = {
        "--mode", "ref2va", "--width", "960", "--height", "544", "--frames", "124", "--steps", "4",
        "--ref-image", "a.png", "--ref-image", "b.png", "--ref-image", "c.png",
        "--ref-image-size", "1024",
        "--prompt", "<Picture 1> talks with <Picture 2> inside <Picture 3>",
        "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    CHECK_TRUE(req.ref_images.size() == 3 && req.ref_image_size_px == 1024, "3 ref images + 1024 size");
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.stage_a.mm_bundle.video_metas.size() == 3, "3 packed picture metas");
    CHECK_TRUE(res.stage_a.mm_bundle.canonical_tag_prefix == "<Picture 1><Picture 2><Picture 3>", "canonical tags");

    std::string json_req = R"({"mode":"ref2va","width":960,"height":544,"frames":5,"steps":4,"ref_image_size":"match","ref_images":["p1.png","p2.png"],"prompt":"<Picture 1> and <Picture 2>","out_path":")" + out_mp4 + "\"}";
    FullModeExecutionPlan jplan{};
    CHECK_TRUE(parse_and_plan_server_parity_json(json_req, jplan, &err), err);
    std::string plan_json = format_parity_plan_json(jplan);
    CHECK_TRUE(plan_json.find("\"mode\":\"ref2va\"") != std::string::npos && plan_json.find("\"refs_count\":2") != std::string::npos, "format_parity_plan_json");
    std::cout << "[PASS 2] Ref2VA (3 images + --ref-image-size 1024/match) + Server JSON PASSED!\n";
    return true;
}

// [3] Complete Two-Pass: Stage A -> B1(544p,20 steps) -> C(3D 2x->1088p) -> B2(4-step Turbo LoRA, denoise=0.50, lock_audio=true) -> D
bool test_3_full_twopass_b1_c_b2_d(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "twopass_1088p.mp4").string();
    std::vector<std::string> args = {
        "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
        "--steps", "20", "--twopass",
        "--lora", "style_cinematic_bf16.safetensors:0.8",
        "--pass2-lora", "h3_1088p_4step_turbo_bf16.safetensors:1.0",
        "--pass2-steps", "4", "--pass2-denoise", "0.50",
        "--prompt", "cyberpunk neon street in rain", "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);

    const std::vector<std::string> kExpected5 = {"A", "B1", "C", "B2", "D"};
    CHECK_TRUE(res.completed && res.is_twopass, "twopass completed");
    CHECK_TRUE(res.stage_order == kExpected5, "exact A->B1->C->B2->D order");
    CHECK_TRUE(res.vmm_release_order == kExpected5, "all 5 VMM releases triggered");
    CHECK_TRUE(res.stage_metrics.size() == 5 && res.max_post_free_delta_mib <= 32, "5 metrics + delta<=32");
    CHECK_TRUE(st.dit_calls.size() == 2 && st.upscale_calls == 1 && st.mux_calls == 1, "hook counts");
    CHECK_TRUE(st.dit_calls[0].width == 960 && st.dit_calls[0].height == 544 && st.dit_calls[0].schedule_cfg.steps == 20, "B1 544p 20 steps");
    CHECK_TRUE(st.dit_calls[1].width == 1920 && st.dit_calls[1].height == 1088, "B2 1088p");
    CHECK_TRUE(st.dit_calls[1].schedule_cfg.steps == 4 && std::fabs(st.dit_calls[1].schedule_cfg.denoise - 0.50f) < 1e-6f, "B2 4 steps denoise=0.50");
    CHECK_TRUE(st.dit_calls[1].schedule_cfg.lock_audio && st.dit_calls[1].lora_refolded_from_prev_pass, "B2 lock_audio + Turbo LoRA refold");
    CHECK_TRUE(st.dit_calls[1].active_loras.size() == 1 && st.dit_calls[1].active_loras[0].is_turbo, "Turbo LoRA active in B2");
    CHECK_TRUE(res.b2_audio_bit_exact_locked, "b2_audio_bit_exact_locked flag");
    CHECK_TRUE(res.b1_audio_latent.size() == res.b2_audio_latent.size() &&
               std::memcmp(res.b1_audio_latent.data(), res.b2_audio_latent.data(), res.b1_audio_latent.size() * sizeof(float)) == 0,
               "audio latent bit-exact across Stage B2");
    CHECK_TRUE(st.last_mux.width == 1920 && st.last_mux.height == 1088 && st.last_mux.audio_locked_from_b1, "Stage D 1088p mux");
    std::cout << "[PASS 3] Full Two-Pass (A->B1->C->B2 1088p Turbo LoRA denoise=0.50 lock_audio->D) PASSED!\n";
    return true;
}

// [4] FL2VA (--first-frame + --last-frame + multiple --guide reinjection)
bool test_4_fl2va_first_last_and_guides(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "fl2va_out.mp4").string();
    std::vector<std::string> args = {
        "--mode", "fl2va", "--width", "640", "--height", "384", "--frames", "39", "--steps", "5",
        "--first-frame", "first.png", "--last-frame", "last.png",
        "--guide", "17:mid_a.png:1.0", "--guide", "25:mid_b.png:0.75",
        "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.stage_a.resolved_video_guides.size() == 4, "4 resolved guides");
    const auto& g0 = res.stage_a.resolved_video_guides[0];
    const auto& g1 = res.stage_a.resolved_video_guides[1];
    size_t frame_elems = static_cast<size_t>(24 * (384 / 16) * (640 / 16));
    int32_t vt = res.plan.validated.temporal.video_latent_t;
    for (int32_t c = 0; c < 24; ++c) {
        size_t first_off = static_cast<size_t>(c * vt + 0) * (frame_elems / 24);
        size_t last_off = static_cast<size_t>(c * vt + (vt - 1)) * (frame_elems / 24);
        size_t g_ch_off = static_cast<size_t>(c) * (frame_elems / 24);
        CHECK_TRUE(std::fabs(res.b1_video_latent[first_off] - g0.clean_latent[g_ch_off]) < 1e-6f, "first-frame anchored");
        CHECK_TRUE(std::fabs(res.b1_video_latent[last_off] - g1.clean_latent[g_ch_off]) < 1e-6f, "last-frame anchored");
    }
    std::cout << "[PASS 4] FL2VA (--first-frame + --last-frame + multi --guide reinjection) PASSED!\n";
    return true;
}

// [5] RV2V (--ref-video) & [6] External Voiceover Lip-Sync (--ref-audio + --lock-audio)
bool test_5_and_6_rv2v_and_locked_ref_audio(const std::filesystem::path& dir) {
    std::string err;
    {
        std::string out_rv = (dir / "rv2v.mp4").string();
        std::vector<std::string> args = {
            "--mode", "ref2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "4",
            "--ref-video", "dance_drive.mp4", "--prompt", "character mirrors <Video 1>", "--out", out_rv
        };
        ParityCliRequest req{};
        CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
        MockBackendState st{}; TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(st.ref_video_enc_calls == 1 && res.stage_a.mm_bundle.video_metas.size() == 1, "RV2V packed video");

        MockBackendState silent_st{};
        silent_st.force_silent_ref_video = true;
        TwoPassExecutionResult silent_res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(silent_st), silent_res, &err), err);
        CHECK_TRUE(silent_res.stage_a.mm_bundle.audio_metas.empty(), "silent ref_video must not synthesize CondAudio");
        CHECK_TRUE(silent_res.stage_a.mm_bundle.video_metas.size() == 1, "silent ref_video still packs video");
        CHECK_TRUE(silent_res.stage_a.mm_bundle.ordered_items.size() == 1 &&
                   silent_res.stage_a.mm_bundle.ordered_items[0].comfy_kind == H3ComfySegmentKind::Cond,
                   "silent ref_video emits standalone Cond item");
    }
    {
        std::string out_lip = (dir / "lipsync.mp4").string();
        std::vector<std::string> args = {
            "--mode", "ref2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "5",
            "--ref-image", "actor.png", "--ref-audio", "voiceover.flac", "--lock-audio",
            "--prompt", "<Picture 1> speaks <Audio 1>", "--out", out_lip
        };
        ParityCliRequest req{};
        CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
        MockBackendState st{}; TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(st.ref_audio_enc_calls == 1 && !res.stage_a.locked_ref_audio_latent.empty(), "ref-audio encoded");
        CHECK_TRUE(std::memcmp(res.b1_audio_latent.data(), res.stage_a.locked_ref_audio_latent.data(),
                               res.b1_audio_latent.size() * sizeof(float)) == 0, "voiceover track locked bit-exact");
    }
    std::cout << "[PASS 5 & 6] RV2V (--ref-video) + External Voiceover (--ref-audio --lock-audio) PASSED!\n";
    return true;
}

// [7] Multi-LoRA + CFG=3.0 dual-pass + Invalid canvas/frames/guide/INT4/VMM-leak rejections
bool test_7_multilora_cfg_and_rejections(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "cfg_lora.mp4").string();
    std::vector<std::string> args = {
        "--mode", "t2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "5",
        "--lora", "lora_a_bf16.safetensors:0.7", "--lora", "lora_b_fp16.safetensors:-0.35",
        "--cfg", "3.0", "--negative-prompt", "blurry, distorted", "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    CHECK_TRUE(req.loras.size() == 2 && std::fabs(req.loras[1].strength + 0.35f) < 1e-6f, "2 LoRAs parsed");
    MockBackendState st{}; TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.b1_model_evals == 10, "CFG=3.0 dual-pass ran 2*5=10 model evals");

    FullModeExecutionPlan img_plan{};
    CHECK_TRUE(parse_and_plan_parity_cli(std::vector<std::string>{"--mode", "h3_image", "--width", "1024", "--height", "1024", "--steps", "8"}, img_plan, &err), err);
    CHECK_TRUE(img_plan.validated.mode == H3GenerationMode::H3Image && img_plan.validated.temporal.audio_latent_t == 0, "h3_image mode");

    FullModeExecutionPlan bad_plan{};
    auto reject_cli = [&](std::vector<std::string> bad_args) { return !parse_and_plan_parity_cli(bad_args, bad_plan, &err); };
    CHECK_TRUE(reject_cli({"--width", "830", "--height", "480", "--frames", "124"}), "reject non-32 width");
    CHECK_TRUE(reject_cli({"--width", "832", "--height", "480", "--frames", "100"}), "reject non-17k+5 frames");
    CHECK_TRUE(reject_cli({"--mode", "fl2va", "--width", "640", "--height", "384", "--frames", "22", "--guide", "25:x.png"}), "reject OOB guide frame_idx");
    CHECK_TRUE(reject_cli({"--lora", "bad_int4_lora.safetensors:1.0"}), "reject INT4 lora");
    CHECK_TRUE(reject_cli({"--dit-model", "h3_awq_model.safetensors"}), "reject AWQ dit");
    CHECK_TRUE(!parse_and_plan_server_parity_json(R"({"mode":"t2va","loras":["sneaky_gptq.safetensors"]})", bad_plan, &err), "reject GPTQ in JSON");

    st.simulated_delta_mib = 48; // > 32 MiB VMM residual gate
    TwoPassExecutionResult leak_res{};
    CHECK_TRUE(!execute_parity_pipeline(req, make_mock_hooks(st), leak_res, &err), "reject VMM delta > 32 MiB");

    MockBackendState fail_st{};
    fail_st.fail_dit_b1 = true;
    TwoPassExecutionResult fail_res{};
    CHECK_TRUE(!execute_parity_pipeline(req, make_mock_hooks(fail_st), fail_res, &err), "fail Stage B1 cleanly");
    CHECK_TRUE(fail_res.stage_metrics.size() == 5 && fail_res.stage_metrics[1].vmm_released,
               "RAII StageVmmScopeGuard must release Stage B1 VMM on early error");
    CHECK_TRUE(!fail_res.vmm_release_order.empty() && fail_res.vmm_release_order.back() == "B1",
               "vmm_release_order must record B1 on early error");
    std::cout << "[PASS 7] Multi-LoRA + CFG=3.0 Dual-Pass + All Strict Rejections PASSED!\n";
    return true;
}

bool test_8_self_contained_latent_bundle_and_from_latent(const std::filesystem::path& dir) {
    const std::string out_mp4 = (dir / "ref2va_twopass.mp4").string();
    const std::string latent_path = (dir / "ref2va_b1.latent.safetensors").string();
    const std::string refine_mp4 = (dir / "ref2va_refined.mp4").string();

    std::vector<std::string> save_args = {
        "--mode", "ref2va", "--width", "640", "--height", "384", "--frames", "22",
        "--steps", "4", "--dense-steps", "1", "--seed", "777",
        "--cfg", "2.0", "--prompt", "<Picture 1> <Audio 1><Video 1> walking in neon rain",
        "--negative-prompt", "blurry",
        "--ref-image", "pic1.png", "--ref-video", "clip1.mp4", "--ref-audio", "voice1.wav",
        "--twopass", "--pass2-width", "1280", "--pass2-height", "768",
        "--pass2-steps", "3", "--pass2-denoise", "0.4", "--pass2-seed", "909",
        "--pass2-lora", "turbo_bf16.safetensors:1.0",
        "--save-latent", latent_path, "--out", out_mp4
    };
    ParityCliRequest req1{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(save_args, req1, &err), err);
    CHECK_TRUE(req1.save_latent_path == latent_path, "parsed --save-latent explicit path");

    // Check --save-latent auto expansion.
    ParityCliRequest auto_req{};
    CHECK_TRUE(parse_parity_cli_args(std::vector<std::string>{"--save-latent", "--out", out_mp4}, auto_req, &err), err);
    CHECK_TRUE(resolve_save_latent_output_path(auto_req) == (dir / "ref2va_twopass.latent.safetensors").string(),
               "--save-latent auto expands to <out_stem>.latent.safetensors");

    MockBackendState st1{};
    TwoPassBackendHooks h1 = make_mock_hooks(st1);
    // Enrich Stage A artifacts with BF16 embeddings, token tags, prompt_cache_key, keyframes & control latent.
    auto orig_stage_a = h1.run_stage_a;
    h1.run_stage_a = [&](const FullModeExecutionPlan& plan, StageACondArtifacts& cond, std::string* e) -> bool {
        if (!orig_stage_a(plan, cond, e)) return false;
        cond.text_dim = 64;
        cond.text_embed_bf16.resize(static_cast<size_t>(cond.text_tokens) * 64);
        for (size_t i = 0; i < cond.text_embed_bf16.size(); ++i) {
            cond.text_embed_bf16[i] = static_cast<uint16_t>((i * 131u + 17u) & 0xFFFFu);
        }
        cond.text_token_tags.resize(static_cast<size_t>(cond.text_tokens), 1);
        cond.neg_text_dim = 64;
        cond.neg_text_embed_bf16.resize(static_cast<size_t>(cond.neg_text_tokens) * 64, 0x3C00u);
        cond.neg_text_token_tags.resize(static_cast<size_t>(cond.neg_text_tokens), 0);
        cond.prompt_cache_key = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
        cond.neg_prompt_cache_key = "9999888877776666555544443333222211110000aaaabbbbccccddddeeeeffff";
        cond.has_control_latent = true;
        cond.control_latent_shape = {1, 24, 2, 2, 2};
        cond.control_latent.assign(24 * 2 * 2 * 2, 0.375f);
        return true;
    };

    TwoPassExecutionResult res1{};
    CHECK_TRUE(execute_parity_pipeline(req1, h1, res1, &err), err);
    CHECK_TRUE(res1.completed && res1.saved_latent_path == latent_path, "saved_latent_path populated");
    CHECK_TRUE(std::filesystem::exists(latent_path), ".latent.safetensors written to disk");
    CHECK_TRUE(st1.stage_a_calls == 1 && st1.dit_calls.size() == 2, "pass1+pass2 ran A, B1, C, B2, D");

    // Direct roundtrip probe + bit-exact bundle check.
    H3TwoPassLatentMetadata probed{};
    CHECK_TRUE(H3CondIO::probe_twopass_latent_bundle_meta(latent_path, probed, &err), err);
    CHECK_TRUE(probed.format_version == "h3_twopass_latent_v1" && probed.mode == "ref2va",
               "probed bundle format_version and mode");
    CHECK_TRUE(probed.width == 640 && probed.height == 384 && probed.frames == 22, "probed dims");
    CHECK_TRUE(probed.prompt_cache_key == res1.stage_a.prompt_cache_key, "probed prompt_cache_key");
    CHECK_TRUE(probed.neg_prompt_cache_key == res1.stage_a.neg_prompt_cache_key, "probed neg_prompt_cache_key");
    CHECK_TRUE(probed.mm_video_metas.size() == res1.stage_a.mm_bundle.video_metas.size() &&
               probed.mm_audio_metas.size() == res1.stage_a.mm_bundle.audio_metas.size() &&
               probed.mm_ordered_items.size() == res1.stage_a.mm_bundle.ordered_items.size(),
               "probed mm_bundle metas count");

    H3TwoPassLatentBundle loaded{};
    CHECK_TRUE(H3CondIO::load_twopass_latent_bundle(latent_path, loaded, &err), err);
    CHECK_TRUE(loaded.b1_video_latent.size() == res1.b1_video_latent.size() &&
               std::memcmp(loaded.b1_video_latent.data(), res1.b1_video_latent.data(), res1.b1_video_latent.size() * sizeof(float)) == 0,
               "b1_video_latent bit-exact memcmp == 0");
    CHECK_TRUE(loaded.b1_audio_latent.size() == res1.b1_audio_latent.size() &&
               std::memcmp(loaded.b1_audio_latent.data(), res1.b1_audio_latent.data(), res1.b1_audio_latent.size() * sizeof(float)) == 0,
               "b1_audio_latent bit-exact memcmp == 0");
    CHECK_TRUE(loaded.mm_cond_videos_flat.size() == res1.stage_a.mm_bundle.cond_videos_flat.size() &&
               std::memcmp(loaded.mm_cond_videos_flat.data(), res1.stage_a.mm_bundle.cond_videos_flat.data(),
                           res1.stage_a.mm_bundle.cond_videos_flat.size() * sizeof(float)) == 0,
               "mm_bundle.cond_videos_flat bit-exact memcmp == 0");
    CHECK_TRUE(loaded.mm_cond_audios_flat.size() == res1.stage_a.mm_bundle.cond_audios_flat.size() &&
               std::memcmp(loaded.mm_cond_audios_flat.data(), res1.stage_a.mm_bundle.cond_audios_flat.data(),
                           res1.stage_a.mm_bundle.cond_audios_flat.size() * sizeof(float)) == 0,
               "mm_bundle.cond_audios_flat bit-exact memcmp == 0");
    CHECK_TRUE(loaded.text_embed_bf16.size() == res1.stage_a.text_embed_bf16.size() &&
               std::memcmp(loaded.text_embed_bf16.data(), res1.stage_a.text_embed_bf16.data(),
                           res1.stage_a.text_embed_bf16.size() * sizeof(uint16_t)) == 0,
               "text_embed_bf16 bit-exact memcmp == 0");
    CHECK_TRUE(loaded.control_latent.size() == res1.stage_a.control_latent.size() &&
               std::memcmp(loaded.control_latent.data(), res1.stage_a.control_latent.data(),
                           res1.stage_a.control_latent.size() * sizeof(float)) == 0,
               "control_latent bit-exact memcmp == 0");

    // Now run --from-latent: MUST strictly skip Stage A & Stage B1 and enter C -> B2 -> D with bit-exact outputs.
    std::vector<std::string> refine_args = {
        "--from-latent", latent_path,
        "--pass2-width", "1280", "--pass2-height", "768",
        "--pass2-steps", "3", "--pass2-denoise", "0.4", "--pass2-seed", "909",
        "--pass2-lora", "turbo_bf16.safetensors:1.0",
        "--out", refine_mp4
    };
    ParityCliRequest req2{};
    CHECK_TRUE(parse_parity_cli_args(refine_args, req2, &err), err);
    MockBackendState st2{};
    TwoPassExecutionResult res2{};
    CHECK_TRUE(execute_parity_pipeline(req2, make_mock_hooks(st2), res2, &err), err);
    CHECK_TRUE(res2.completed && res2.loaded_from_latent, "--from-latent completed");
    CHECK_TRUE(st2.stage_a_calls == 0 && st2.ref_video_enc_calls == 0 && st2.ref_audio_enc_calls == 0,
               "--from-latent strictly skips Stage A and ref encoders");
    CHECK_TRUE(st2.dit_calls.size() == 1 && st2.dit_calls[0].pass_index == 2 && st2.dit_calls[0].stage_code == "B2",
               "--from-latent strictly skips Stage B1 and runs only Stage B2");
    CHECK_TRUE(st2.upscale_calls == 1 && st2.mux_calls == 1, "Stage C and Stage D executed");
    CHECK_TRUE(res2.stage_order == (std::vector<std::string>{"C", "B2", "D"}), "stage_order == {C, B2, D}");
    CHECK_TRUE(!res2.stage_metrics[0].executed && !res2.stage_metrics[1].executed &&
               res2.stage_metrics[2].executed && res2.stage_metrics[3].executed && res2.stage_metrics[4].executed,
               "stage_metrics reflect A/B1 skipped, C/B2/D executed");
    CHECK_TRUE(res2.b2_video_latent.size() == res1.b2_video_latent.size() &&
               std::memcmp(res2.b2_video_latent.data(), res1.b2_video_latent.data(), res1.b2_video_latent.size() * sizeof(float)) == 0,
               "--from-latent Stage B2 video latent bit-exact vs in-process --twopass");
    CHECK_TRUE(res2.b2_audio_latent.size() == res1.b2_audio_latent.size() &&
               std::memcmp(res2.b2_audio_latent.data(), res1.b2_audio_latent.data(), res1.b2_audio_latent.size() * sizeof(float)) == 0,
               "--from-latent Stage B2 audio latent bit-exact vs in-process --twopass");
    CHECK_TRUE(res2.stage_a.prompt_cache_key == res1.stage_a.prompt_cache_key,
               "restored stage_a.prompt_cache_key matches");
    CHECK_TRUE(res2.stage_a.mm_bundle.video_metas.size() == res1.stage_a.mm_bundle.video_metas.size() &&
               res2.stage_a.mm_bundle.canonical_tag_prefix == res1.stage_a.mm_bundle.canonical_tag_prefix,
               "restored mm_bundle matches");

    std::cout << "[PASS 8] Self-contained .latent.safetensors (mm_bundle + prompt_cache_key) bit-exact roundtrip & --from-latent C->B2->D PASSED!\n";
    return true;
}

bool test_9_latent_media_cache_hit_and_lru(const std::filesystem::path& dir) {
    const std::filesystem::path cache_dir = dir / "latent_media_cache";
    const std::filesystem::path media_a = dir / "ref_a.bin";
    const std::filesystem::path media_b = dir / "ref_b.bin";
    const std::filesystem::path fake_vae = dir / "vae_fp16.safetensors";
    { std::ofstream f(media_a, std::ios::binary); f << "AAAA_VIDEO_BYTES_0001"; }
    { std::ofstream f(media_b, std::ios::binary); f << "BBBB_VIDEO_BYTES_0002"; }
    { std::ofstream f(fake_vae, std::ios::binary); f << "FAKE_VAE_HEADER"; }

    LatentMediaCache cache(cache_dir.string(), 64ULL * 1024ULL, true);
    LatentMediaCacheKeyInput ka{"ref_video", media_a.string(), fake_vae.string(), 640, 384, 22, true, "audio_vae"};
    LatentMediaCacheKeyInput kb{"ref_video", media_b.string(), fake_vae.string(), 640, 384, 22, true, "audio_vae"};
    std::string key_a, key_b, err;
    CHECK_TRUE(LatentMediaCache::compute_key(ka, key_a, &err), err);
    CHECK_TRUE(LatentMediaCache::compute_key(kb, key_b, &err), err);
    CHECK_TRUE(key_a.size() == 64 && key_a != key_b, "distinct media produces distinct SHA-256 keys");

    EncodedRefVideoPayload pay_a{};
    pay_a.video_shape = {1, 24, 2, 4, 4};
    pay_a.video_latent.resize(24 * 2 * 4 * 4);
    for (size_t i = 0; i < pay_a.video_latent.size(); ++i) pay_a.video_latent[i] = 0.01f * static_cast<float>(i);
    pay_a.has_audio = true;
    pay_a.audio_shape = {1, 32, 2, 8};
    pay_a.audio_latent.assign(32 * 2 * 8, -0.25f);

    EncodedRefVideoPayload got_a{};
    CHECK_TRUE(!cache.get_video(key_a, got_a, nullptr), "initial cache miss");
    CHECK_TRUE(cache.put_video(key_a, pay_a, &err), err);
    CHECK_TRUE(cache.get_video(key_a, got_a, &err), err);
    CHECK_TRUE(got_a.video_shape == pay_a.video_shape && got_a.has_audio == pay_a.has_audio &&
               got_a.audio_shape == pay_a.audio_shape,
               "cached video+audio shapes match");
    CHECK_TRUE(std::memcmp(got_a.video_latent.data(), pay_a.video_latent.data(), pay_a.video_latent.size() * sizeof(float)) == 0,
               "LatentMediaCache video payload bit-exact hit");
    CHECK_TRUE(std::memcmp(got_a.audio_latent.data(), pay_a.audio_latent.data(), pay_a.audio_latent.size() * sizeof(float)) == 0,
               "LatentMediaCache audio payload bit-exact hit");

    // Audio-only cache hit test.
    EncodedRefAudioPayload apay{};
    apay.audio_shape = {1, 32, 2, 10};
    apay.audio_latent.assign(32 * 2 * 10, 0.75f);
    LatentMediaCacheKeyInput kaud{"ref_audio", media_a.string(), fake_vae.string(), 0, 0, 0, false, ""};
    std::string key_aud;
    CHECK_TRUE(LatentMediaCache::compute_key(kaud, key_aud, &err), err);
    CHECK_TRUE(cache.put_audio(key_aud, apay, &err), err);
    EncodedRefAudioPayload got_aud{};
    CHECK_TRUE(cache.get_audio(key_aud, got_aud, &err), err);
    CHECK_TRUE(std::memcmp(got_aud.audio_latent.data(), apay.audio_latent.data(), apay.audio_latent.size() * sizeof(float)) == 0,
               "LatentMediaCache standalone audio bit-exact hit");

    // Tight LRU budget eviction test: budget smaller than 2 entries -> oldest gets evicted.
    const std::filesystem::path lru_dir = dir / "latent_media_lru";
    LatentMediaCache tight_cache(lru_dir.string(), 8192ULL, true);
    CHECK_TRUE(tight_cache.put_video(key_a, pay_a, &err), err);
    // Make key_a strictly older than key_b.
    std::error_code ec;
    auto old_t = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(10);
    std::filesystem::last_write_time(lru_dir / (key_a + ".safetensors"), old_t, ec);
    CHECK_TRUE(tight_cache.put_video(key_b, pay_a, &err), err);
    CHECK_TRUE(!std::filesystem::exists(lru_dir / (key_a + ".safetensors")), "LRU evicted oldest entry under tight budget");
    CHECK_TRUE(std::filesystem::exists(lru_dir / (key_b + ".safetensors")), "LRU retained newest entry");

    // Disabled cache test.
    LatentMediaCache disabled_cache(cache_dir.string(), 64ULL * 1024ULL, false);
    CHECK_TRUE(!disabled_cache.get_video(key_a, got_a, nullptr), "disabled cache never hits");

    std::cout << "[PASS 9] LatentMediaCache SHA-256 key sensitivity, bit-exact hit & LRU budget PASSED!\n";
    return true;
}

bool test_10_stage2_control_latent_and_pass2_controlnet(const std::filesystem::path& dir) {
    const std::string out_mp4 = (dir / "p2cn_twopass.mp4").string();
    const std::string bundle_with_s2 = (dir / "p2cn_with_s2.latent.safetensors").string();
    const std::string bundle_legacy = (dir / "p2cn_legacy_no_s2.latent.safetensors").string();
    const std::string refine_with_s2_mp4 = (dir / "p2cn_refine_with_s2.mp4").string();
    const std::string refine_no_s2_mp4 = (dir / "p2cn_refine_no_s2.mp4").string();

    // 1. Two-pass execution with --pass2-controlnet 1 + ABM32 independent pass2_control_end knot-pinning
    //    + --save-latent persisting stage2_control_latent.
    std::vector<std::string> args = {
        "--mode", "t2va", "--width", "640", "--height", "384", "--frames", "22",
        "--steps", "6", "--dense-steps", "1", "--seed", "4242",
        "--solver", "abm32",
        "--twopass", "--pass2-width", "1280", "--pass2-height", "768",
        "--pass2-steps", "4", "--pass2-denoise", "0.65", "--pass2-dense-steps", "1", "--pass2-seed", "5252",
        "--controlnet", "synth://union20.safetensors",
        "--control-video", "synth://depth_544p.mp4",
        "--control-strength", "0.70", "--control-start", "0.0", "--control-end", "0.40",
        "--pass2-controlnet", "1",
        "--pass2-control-video", "synth://depth_1088p.mp4",
        "--pass2-control-strength", "0.55",
        "--pass2-control-start", "0.35", "--pass2-control-end", "0.70",
        "--save-latent", bundle_with_s2, "--out", out_mp4
    };
    ParityCliRequest req1{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req1, &err), err);

    const std::array<int64_t, 5> expected_s2_shape{1, 24, 2, 4, 4};
    const size_t s2_numel = 24u * 2u * 4u * 4u;
    std::vector<float> expected_s2_latent(s2_numel);
    for (size_t i = 0; i < s2_numel; ++i) {
        expected_s2_latent[i] = -0.5f + 0.00390625f * static_cast<float>((i * 29u + 7u) % 257u);
    }

    MockBackendState st1{};
    TwoPassBackendHooks h1 = make_mock_hooks(st1);
    auto orig_stage_a = h1.run_stage_a;
    h1.run_stage_a = [&](const FullModeExecutionPlan& plan, StageACondArtifacts& cond, std::string* e) -> bool {
        if (!orig_stage_a(plan, cond, e)) return false;
        cond.has_control_latent = true;
        cond.control_latent_shape = {1, 24, 2, 2, 2};
        cond.control_latent.assign(24u * 2u * 2u * 2u, 0.25f);
        cond.has_stage2_control_latent = true;
        cond.stage2_control_latent_shape = expected_s2_shape;
        cond.stage2_control_latent = expected_s2_latent;
        return true;
    };

    TwoPassExecutionResult res1{};
    CHECK_TRUE(execute_parity_pipeline(req1, h1, res1, &err), err);
    CHECK_TRUE(res1.completed && res1.is_twopass, "two-pass with pass2-controlnet completed");
    CHECK_TRUE(st1.dit_calls.size() == 2, "expected B1 + B2 calls");

    // Verify ABM32 knot-pinning uses control_end (0.40 -> b=0.60) in B1 and pass2_control_end (0.70 -> b=0.30) in B2.
    const auto& b1_ctx = st1.dit_calls[0];
    const auto& b2_ctx = st1.dit_calls[1];
    CHECK_TRUE(b1_ctx.schedule_cfg.use_abm32 && b1_ctx.schedule_cfg.abm32_knot_pin_b.size() == 1 &&
               std::fabs(b1_ctx.schedule_cfg.abm32_knot_pin_b[0] - 0.60f) < 1e-6f,
               "B1 ABM32 knot pin must be 1.0 - control_end = 0.60");
    CHECK_TRUE(b2_ctx.schedule_cfg.use_abm32 && b2_ctx.schedule_cfg.abm32_knot_pin_b.size() == 1 &&
               std::fabs(b2_ctx.schedule_cfg.abm32_knot_pin_b[0] - 0.30f) < 1e-6f,
               "B2 ABM32 knot pin must be 1.0 - pass2_control_end = 0.30 (independent of Pass-1 0.40)");
    bool found_b2_pin_030 = false;
    for (const auto& step : b2_ctx.schedule_table.abm32_sched.steps) {
        if (step.is_pinned_knot && std::fabs(step.b - 0.30) < 1e-5) {
            found_b2_pin_030 = true;
        }
    }
    CHECK_TRUE(found_b2_pin_030, "B2 ABM32 schedule must contain pinned knot at b=0.30");
    CHECK_TRUE(b2_ctx.cond != nullptr && b2_ctx.cond->has_stage2_control_latent &&
               b2_ctx.cond->stage2_control_latent_shape == expected_s2_shape,
               "B2 received stage2_control_latent");

    // 2. Bit-exact .latent.safetensors round-trip of stage2_control_latent.
    H3TwoPassLatentBundle loaded_s2{};
    CHECK_TRUE(H3CondIO::load_twopass_latent_bundle(bundle_with_s2, loaded_s2, &err), err);
    CHECK_TRUE(loaded_s2.has_stage2_control_latent, "loaded bundle must have has_stage2_control_latent == true");
    CHECK_TRUE(loaded_s2.stage2_control_latent_shape == expected_s2_shape, "loaded stage2_control_latent_shape exact");
    CHECK_TRUE(loaded_s2.stage2_control_latent.size() == expected_s2_latent.size() &&
               std::memcmp(loaded_s2.stage2_control_latent.data(), expected_s2_latent.data(),
                           expected_s2_latent.size() * sizeof(float)) == 0,
               "stage2_control_latent bit-exact memcmp == 0");

    // 3. Backward-compatible load of a legacy .latent.safetensors lacking has_stage2_control_latent metadata.
    {
        r9700::SafetensorsMmap raw_st;
        CHECK_TRUE(raw_st.open(bundle_with_s2, &err), err);
        r9700::SafetensorsWriter legacy_writer;
        for (const auto& [mk, mv] : raw_st.metadata()) {
            if (mk == "has_stage2_control_latent" || mk == "stage2_control_latent_shape") continue;
            legacy_writer.add_metadata(mk, mv);
        }
        for (const auto& tk : raw_st.keys()) {
            if (tk == "stage2_control_latent") continue;
            const auto& e = raw_st.at(tk);
            CHECK_TRUE(legacy_writer.add_tensor(tk, e.dtype, e.shape, e.host_ptr, e.nbytes(), false, &err), err);
        }
        CHECK_TRUE(legacy_writer.write_to_file(bundle_legacy, &err), err);
    }
    H3TwoPassLatentBundle loaded_legacy{};
    CHECK_TRUE(H3CondIO::load_twopass_latent_bundle(bundle_legacy, loaded_legacy, &err),
               "legacy bundle without has_stage2_control_latent must load cleanly: " + err);
    CHECK_TRUE(!loaded_legacy.has_stage2_control_latent, "legacy bundle has_stage2_control_latent == false");
    CHECK_TRUE(loaded_legacy.stage2_control_latent.empty(), "legacy bundle stage2_control_latent empty");
    CHECK_TRUE((loaded_legacy.stage2_control_latent_shape == std::array<int64_t, 5>{1, 0, 0, 0, 0}),
               "legacy bundle stage2_control_latent_shape == {1,0,0,0,0}");
    CHECK_TRUE(loaded_legacy.b1_video_latent.size() == res1.b1_video_latent.size() &&
               std::memcmp(loaded_legacy.b1_video_latent.data(), res1.b1_video_latent.data(),
                           res1.b1_video_latent.size() * sizeof(float)) == 0,
               "legacy bundle b1_video_latent bit-exact");

    // 4a. --from-latent + --pass2-controlnet 1 with bundle ALREADY containing stage2_control_latent -> SKIP prepare hook.
    {
        std::vector<std::string> refine_args = {
            "--from-latent", bundle_with_s2,
            "--pass2-width", "1280", "--pass2-height", "768",
            "--pass2-steps", "4", "--pass2-denoise", "0.65", "--pass2-seed", "5252",
            "--controlnet", "synth://union20.safetensors",
            "--pass2-controlnet", "1",
            "--pass2-control-strength", "0.55", "--pass2-control-start", "0.35", "--pass2-control-end", "0.70",
            "--out", refine_with_s2_mp4
        };
        ParityCliRequest req_a{};
        CHECK_TRUE(parse_parity_cli_args(refine_args, req_a, &err), err);
        MockBackendState st_a{};
        TwoPassBackendHooks h_a = make_mock_hooks(st_a);
        int32_t prepare_calls = 0;
        h_a.prepare_stage2_control_latent = [&](const FullModeExecutionPlan&, StageACondArtifacts&, std::string*) -> bool {
            ++prepare_calls;
            return true;
        };
        TwoPassExecutionResult res_a{};
        CHECK_TRUE(execute_parity_pipeline(req_a, h_a, res_a, &err), err);
        CHECK_TRUE(prepare_calls == 0, "prepare_stage2_control_latent must be SKIPPED when bundle already has stage2_control_latent");
        CHECK_TRUE(st_a.stage_a_calls == 0, "--from-latent must skip Stage A");
        CHECK_TRUE(res_a.stage_order == (std::vector<std::string>{"C", "B2", "D"}), "stage_order == {C, B2, D}");
        CHECK_TRUE(res_a.stage_a.has_stage2_control_latent &&
                   res_a.stage_a.stage2_control_latent.size() == expected_s2_latent.size() &&
                   std::memcmp(res_a.stage_a.stage2_control_latent.data(), expected_s2_latent.data(),
                               expected_s2_latent.size() * sizeof(float)) == 0,
                   "pre-bundled stage2_control_latent preserved bit-exact");
    }

    // 4b. --from-latent + --pass2-controlnet 1 with bundle LACKING stage2_control_latent -> INVOKE prepare hook.
    {
        std::vector<std::string> refine_args = {
            "--from-latent", bundle_legacy,
            "--pass2-width", "1280", "--pass2-height", "768",
            "--pass2-steps", "4", "--pass2-denoise", "0.65", "--pass2-seed", "5252",
            "--controlnet", "synth://union20.safetensors",
            "--pass2-controlnet", "1",
            "--pass2-control-video", "synth://depth_1088p.mp4",
            "--pass2-control-strength", "0.55", "--pass2-control-start", "0.35", "--pass2-control-end", "0.70",
            "--out", refine_no_s2_mp4
        };
        ParityCliRequest req_b{};
        CHECK_TRUE(parse_parity_cli_args(refine_args, req_b, &err), err);
        MockBackendState st_b{};
        TwoPassBackendHooks h_b = make_mock_hooks(st_b);
        int32_t prepare_calls = 0;
        const std::vector<float> prepared_latent(s2_numel, 0.625f);
        h_b.prepare_stage2_control_latent = [&](const FullModeExecutionPlan&, StageACondArtifacts& cond, std::string*) -> bool {
            ++prepare_calls;
            cond.has_stage2_control_latent = true;
            cond.stage2_control_latent_shape = expected_s2_shape;
            cond.stage2_control_latent = prepared_latent;
            return true;
        };
        TwoPassExecutionResult res_b{};
        CHECK_TRUE(execute_parity_pipeline(req_b, h_b, res_b, &err), err);
        CHECK_TRUE(prepare_calls == 1, "prepare_stage2_control_latent must be INVOKED once when bundle lacks stage2_control_latent");
        CHECK_TRUE(st_b.stage_a_calls == 0, "--from-latent must skip Stage A");
        CHECK_TRUE(res_b.stage_order == (std::vector<std::string>{"C", "B2", "D"}), "stage_order remains {C, B2, D}");
        CHECK_TRUE(st_b.dit_calls.size() == 1 && st_b.dit_calls[0].cond != nullptr &&
                   st_b.dit_calls[0].cond->has_stage2_control_latent &&
                   st_b.dit_calls[0].cond->stage2_control_latent == prepared_latent,
                   "B2 received lazily prepared stage2_control_latent");
    }

    std::cout << "[PASS 10] stage2_control_latent round-trip, legacy load, B2 ABM32 knot-pin & --from-latent prepare hook PASSED!\n";
    return true;
}

// [11] v0.5 Long-Take MultiDiffusion-in-Time windows, velocity blend, color anchor, attn temp, B2 lock_audio & v0.5 passthrough
bool test_11_long_take_multidiffusion_and_b2_lock_audio(const std::filesystem::path& dir) {
    // 1. build_long_take_b2_windows: <= 107 (362f) must not slide; 142 (481f) and 182 (617f) must slide cleanly.
    {
        const auto w107 = build_long_take_b2_windows(107);
        CHECK_TRUE(w107.size() == 1, "T_lat=107 (362f) must remain single global window");
        CHECK_TRUE(w107[0].t_start == 0 && w107[0].t_end == 107 && w107[0].weights.size() == 107u,
                   "T_lat=107 single window bounds");
        for (float w : w107[0].weights) {
            CHECK_TRUE(std::fabs(w - 1.0f) < 1e-6f, "T_lat=107 all-1 weights");
        }

        const auto w57 = build_long_take_b2_windows(57);
        CHECK_TRUE(w57.size() == 1 && w57[0].t_start == 0 && w57[0].t_end == 57, "T_lat=57 single window");

        for (int32_t total_t : {142, 182}) {
            const auto wins = build_long_take_b2_windows(total_t, 57, 15);
            CHECK_TRUE(wins.size() >= 3, "142/182 latent frames must produce multiple sliding windows");
            CHECK_TRUE(wins.front().t_start == 0 && wins.back().t_end == total_t, "full [0, T) coverage");
            std::vector<double> wsum(static_cast<size_t>(total_t), 0.0);
            for (size_t m = 0; m < wins.size(); ++m) {
                const auto& w = wins[m];
                CHECK_TRUE(w.valid_len() > 0 && w.valid_len() <= 57, "window valid_len in (0, 57]");
                CHECK_TRUE(static_cast<int32_t>(w.weights.size()) == w.valid_len(), "weights size == valid_len");
                if (m > 0) {
                    CHECK_TRUE(w.t_start - wins[m - 1].t_start == 42, "window stride == 57 - 15 = 42");
                    CHECK_TRUE(wins[m - 1].t_end - w.t_start == 15, "adjacent overlap == 15");
                }
                for (int32_t lt = 0; lt < w.valid_len(); ++lt) {
                    const float wt = w.weights[static_cast<size_t>(lt)];
                    CHECK_TRUE(std::isfinite(wt) && wt > 0.0f && wt <= 1.0f + 1e-6f, "strictly positive bounded weight");
                    wsum[static_cast<size_t>(w.t_start + lt)] += static_cast<double>(wt);
                }
            }
            for (int32_t t = 0; t < total_t; ++t) {
                CHECK_TRUE(std::fabs(wsum[static_cast<size_t>(t)] - 1.0) < 1e-5,
                           "Raised-Cosine partition of unity sum_m w_m(t) == 1.0");
            }
            CHECK_TRUE(std::fabs(wins.front().weights.front() - 1.0f) < 1e-6f, "left boundary weight == 1");
            CHECK_TRUE(std::fabs(wins.back().weights.back() - 1.0f) < 1e-6f, "right boundary weight == 1");
        }
    }

    // 2. blend_multidiffusion_velocities: constant field zero-error + linear/step field smooth blending.
    {
        constexpr int32_t C = 4, T = 142, H = 2, W = 3;
        const auto wins = build_long_take_b2_windows(T, 57, 15);
        const size_t hw = static_cast<size_t>(H * W);
        std::vector<std::vector<float>> const_bufs(wins.size());
        std::vector<const float*> const_ptrs(wins.size(), nullptr);
        for (size_t m = 0; m < wins.size(); ++m) {
            const int32_t len = wins[m].valid_len();
            const_bufs[m].resize(static_cast<size_t>(C) * static_cast<size_t>(len) * hw);
            for (int32_t c = 0; c < C; ++c) {
                const float val = -1.25f + 0.75f * static_cast<float>(c);
                for (int32_t lt = 0; lt < len; ++lt) {
                    for (size_t p = 0; p < hw; ++p) {
                        const_bufs[m][(static_cast<size_t>(c) * static_cast<size_t>(len) + static_cast<size_t>(lt)) * hw + p] = val;
                    }
                }
            }
            const_ptrs[m] = const_bufs[m].data();
        }
        std::vector<float> out_const(static_cast<size_t>(C) * static_cast<size_t>(T) * hw, 0.0f);
        std::string err;
        CHECK_TRUE(blend_multidiffusion_velocities(wins, const_ptrs, out_const.data(), C, T, H, W, &err), err);
        for (int32_t c = 0; c < C; ++c) {
            const float expected = -1.25f + 0.75f * static_cast<float>(c);
            for (int32_t t = 0; t < T; ++t) {
                for (size_t p = 0; p < hw; ++p) {
                    const float got = out_const[(static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) * hw + p];
                    CHECK_TRUE(std::fabs(got - expected) < 1e-6f, "constant velocity field zero blend error");
                }
            }
        }

        // Linear field exact reconstruction + per-window offset smooth transition across overlap [42, 57).
        std::vector<std::vector<float>> lin_bufs(wins.size());
        std::vector<const float*> lin_ptrs(wins.size(), nullptr);
        for (size_t m = 0; m < wins.size(); ++m) {
            const int32_t len = wins[m].valid_len();
            lin_bufs[m].resize(static_cast<size_t>(C) * static_cast<size_t>(len) * hw);
            for (int32_t c = 0; c < C; ++c) {
                for (int32_t lt = 0; lt < len; ++lt) {
                    const int32_t gt = wins[m].t_start + lt;
                    for (size_t p = 0; p < hw; ++p) {
                        const float v = 0.05f * static_cast<float>(gt) + 0.1f * static_cast<float>(c) + 0.01f * static_cast<float>(p);
                        lin_bufs[m][(static_cast<size_t>(c) * static_cast<size_t>(len) + static_cast<size_t>(lt)) * hw + p] = v;
                    }
                }
            }
            lin_ptrs[m] = lin_bufs[m].data();
        }
        std::vector<float> out_lin(static_cast<size_t>(C) * static_cast<size_t>(T) * hw, 0.0f);
        CHECK_TRUE(blend_multidiffusion_velocities(wins, lin_ptrs, out_lin.data(), C, T, H, W, &err), err);
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t t = 0; t < T; ++t) {
                for (size_t p = 0; p < hw; ++p) {
                    const float expected = 0.05f * static_cast<float>(t) + 0.1f * static_cast<float>(c) + 0.01f * static_cast<float>(p);
                    const float got = out_lin[(static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) * hw + p];
                    CHECK_TRUE(std::fabs(got - expected) < 1e-5f, "linear velocity field exact blend");
                }
            }
        }

        // Window-specific step values (v_m = float(m)) must transition strictly monotonically across overlap [42, 57).
        std::vector<std::vector<float>> step_bufs(wins.size());
        std::vector<const float*> step_ptrs(wins.size(), nullptr);
        for (size_t m = 0; m < wins.size(); ++m) {
            const int32_t len = wins[m].valid_len();
            step_bufs[m].assign(static_cast<size_t>(C) * static_cast<size_t>(len) * hw, static_cast<float>(m));
            step_ptrs[m] = step_bufs[m].data();
        }
        std::vector<float> out_step(static_cast<size_t>(C) * static_cast<size_t>(T) * hw, 0.0f);
        CHECK_TRUE(blend_multidiffusion_velocities(wins, step_ptrs, out_step.data(), C, T, H, W, &err), err);
        CHECK_TRUE(std::fabs(out_step[41 * hw] - 0.0f) < 1e-6f, "pre-overlap equals window 0");
        CHECK_TRUE(std::fabs(out_step[57 * hw] - 1.0f) < 1e-6f, "post-overlap equals window 1");
        for (int32_t t = 42; t < 57; ++t) {
            const float prev = out_step[static_cast<size_t>(t - 1) * hw];
            const float curr = out_step[static_cast<size_t>(t) * hw];
            CHECK_TRUE(curr > prev && curr < 1.0f, "monotonic Raised-Cosine blend inside overlap");
        }
    }

    // 3. apply_cross_shot_latent_color_anchor
    {
        constexpr int32_t C = 3, T_tgt = 4, T_anc = 2, H = 2, W = 2;
        const size_t n_tgt = static_cast<size_t>(T_tgt * H * W);
        const size_t n_anc = static_cast<size_t>(T_anc * H * W);
        std::vector<float> anchor(static_cast<size_t>(C) * n_anc, 0.0f);
        std::vector<float> target(static_cast<size_t>(C) * n_tgt, 0.0f);
        for (int32_t c = 0; c < C; ++c) {
            const float mean_a = 1.0f + static_cast<float>(c);
            const float std_a = 2.0f + 0.5f * static_cast<float>(c);
            for (size_t i = 0; i < n_anc; ++i) {
                const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
                anchor[static_cast<size_t>(c) * n_anc + i] = mean_a + sign * std_a;
            }
            const float mean_t = -2.0f - static_cast<float>(c);
            const float std_t = (c == 2) ? 0.0f : (0.5f + 0.25f * static_cast<float>(c));
            for (size_t i = 0; i < n_tgt; ++i) {
                const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
                target[static_cast<size_t>(c) * n_tgt + i] = mean_t + sign * std_t;
            }
        }
        const std::vector<float> orig_target = target;
        apply_cross_shot_latent_color_anchor(target.data(), anchor.data(), C, T_tgt, T_anc, H, W, 0.0f);
        CHECK_TRUE(target == orig_target, "beta=0 leaves target unchanged");

        apply_cross_shot_latent_color_anchor(target.data(), anchor.data(), C, T_tgt, T_anc, H, W, 0.25f);
        for (int32_t c = 0; c < C; ++c) {
            const double mean_a = 1.0 + static_cast<double>(c);
            const double std_a = 2.0 + 0.5 * static_cast<double>(c);
            const double mean_t = -2.0 - static_cast<double>(c);
            const double std_t = (c == 2) ? 0.0 : (0.5 + 0.25 * static_cast<double>(c));
            const double exp_mean = 0.75 * mean_t + 0.25 * mean_a;
            const double exp_std = (c == 2) ? 0.0 : (0.75 * std_t + 0.25 * std_a);
            double s = 0.0;
            for (size_t i = 0; i < n_tgt; ++i) {
                const float v = target[static_cast<size_t>(c) * n_tgt + i];
                CHECK_TRUE(std::isfinite(v), "color anchor output finite");
                s += static_cast<double>(v);
            }
            const double got_mean = s / static_cast<double>(n_tgt);
            double var = 0.0;
            for (size_t i = 0; i < n_tgt; ++i) {
                const double d = static_cast<double>(target[static_cast<size_t>(c) * n_tgt + i]) - got_mean;
                var += d * d;
            }
            const double got_std = std::sqrt(var / static_cast<double>(n_tgt));
            CHECK_TRUE(std::fabs(got_mean - exp_mean) < 1e-5, "color anchor soft mean shift beta=0.25");
            CHECK_TRUE(std::fabs(got_std - exp_std) < 1e-5, "color anchor soft std shift beta=0.25");
        }
    }

    // 4. compute_long_take_attn_temp
    {
        CHECK_TRUE(std::fabs(compute_long_take_attn_temp(100000, 100000) - 1.0f) < 1e-7f, "S == S_362 -> 1.0");
        CHECK_TRUE(std::fabs(compute_long_take_attn_temp(50000, 100000) - 1.0f) < 1e-7f, "S < S_362 -> 1.0");
        CHECK_TRUE(std::fabs(compute_long_take_attn_temp(200000, 0) - 1.0f) < 1e-7f, "ref_seq <= 0 -> 1.0");
        const float got = compute_long_take_attn_temp(200000, 100000);
        const float expected = static_cast<float>(1.0 + 0.07 * std::log(2.0));
        CHECK_TRUE(std::fabs(got - expected) < 1e-6f, "S > S_362 -> 1 + 0.07 * ln(S / S_362)");
    }

    // 5. B2 lock_audio=true skips redundant audio_guides + v0.5 schedule_cfg & mux_rgb24 passthrough
    {
        const std::string out_mp4 = (dir / "long_take_v05_passthrough.mp4").string();
        std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--steps", "4", "--twopass",
            "--pass2-lora", "h3_1088p_4step_turbo_bf16.safetensors:1.0",
            "--pass2-steps", "3", "--pass2-denoise", "0.50",
            "--prompt", "long take steady camera across neon canyon",
            "--out", out_mp4
        };
        ParityCliRequest req{};
        std::string err;
        CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
        FullModeExecutionPlan plan{};
        CHECK_TRUE(build_full_mode_execution_plan(req, plan, &err), err);
        plan.request.solver = "unipc";
        plan.request.pass2_curvature_grid = true;
        plan.request.tvd_beta = 0.12f;
        plan.request.cfg_cache = true;
        plan.request.dc_fbcache = true;
        plan.request.mux_rgb24 = true;

        MockBackendState st{};
        TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline_plan(plan, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(res.completed && res.is_twopass && st.dit_calls.size() == 2, "two-pass completed with B1+B2");

        const auto& b1 = st.dit_calls[0];
        const auto& b2 = st.dit_calls[1];
        CHECK_TRUE(b1.schedule_cfg.use_unipc && !b1.schedule_cfg.use_abm32, "B1 use_unipc=true");
        CHECK_TRUE(!b1.schedule_cfg.use_pass2_curvature_grid, "B1 use_pass2_curvature_grid=false");
        CHECK_TRUE(std::fabs(b1.schedule_cfg.tvd_beta - 0.12f) < 1e-6f, "B1 tvd_beta passthrough");
        CHECK_TRUE(b1.schedule_cfg.cfg_cache, "B1 cfg_cache passthrough");
        CHECK_TRUE(b1.schedule_cfg.dc_fbcache, "B1 dc_fbcache allowed");

        CHECK_TRUE(b2.schedule_cfg.use_unipc && !b2.schedule_cfg.use_abm32, "B2 use_unipc=true");
        CHECK_TRUE(b2.schedule_cfg.use_pass2_curvature_grid, "B2 use_pass2_curvature_grid passthrough");
        CHECK_TRUE(std::fabs(b2.schedule_cfg.tvd_beta - 0.12f) < 1e-6f, "B2 tvd_beta passthrough");
        CHECK_TRUE(b2.schedule_cfg.cfg_cache, "B2 cfg_cache passthrough");
        CHECK_TRUE(!b2.schedule_cfg.dc_fbcache, "B2 dc_fbcache hard-locked OFF");

        CHECK_TRUE(b2.schedule_cfg.lock_audio, "B2 lock_audio=true");
        CHECK_TRUE(b2.reinject_engine == nullptr || !b2.reinject_engine->has_audio_guides(),
                   "B2 lock_audio must not bind redundant audio_guides");
        CHECK_TRUE(b2.audio_init != nullptr && res.b2_audio_bit_exact_locked, "B2 audio still bit-exact locked");
        CHECK_TRUE(std::memcmp(res.b1_audio_latent.data(), res.b2_audio_latent.data(),
                               res.b1_audio_latent.size() * sizeof(float)) == 0,
                   "B2 audio_latent bit-exact equals B1 audio_latent without audio_guides");
        CHECK_TRUE(st.last_mux.mux_rgb24, "Stage D VaeMuxInvokeContext.mux_rgb24 passthrough");
    }

    std::cout << "[PASS 11] v0.5 Long-Take MultiDiffusion windows/blend, color anchor, attn temp, B2 lock_audio & flag passthrough PASSED!\n";
    return true;
}

bool test_12_v052_hints_aspect_stretch_and_dead_flags(const std::filesystem::path& scratch) {
    std::string err;
    // 1. Nearest-valid frame hints (120 -> 107 (4.46s) or 124 (5.17s))
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "120", "--prompt", "test"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err), "frames=120 must fail");
        CHECK_TRUE(err.find("107 (4.46s) or 124 (5.17s)") != std::string::npos,
                   "frames=120 error must suggest 107 (4.46s) or 124 (5.17s), got: " + err);
    }
    // 2. Nearest-valid 32px width/height hints (1080 -> 1088, 540 -> 544, including H3-Image)
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "540", "--frames", "22", "--prompt", "test"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err), "height=540 must fail");
        CHECK_TRUE(err.find("544") != std::string::npos, "height=540 must suggest 544, got: " + err);
    }
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "h3_image", "--width", "1920", "--height", "1080", "--prompt", "test"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err), "H3-Image height=1080 must fail");
        CHECK_TRUE(err.find("1088") != std::string::npos, "H3-Image height=1080 must suggest 1088, got: " + err);
    }
    // 3. --allow-aspect-stretch wiring (CLI + JSON)
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--twopass", "--pass2-width", "1920", "--pass2-height", "1088",
            "--allow-aspect-stretch", "--prompt", "test"
        };
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "--allow-aspect-stretch CLI failed: " + err);
        CHECK_TRUE(plan.request.allow_aspect_stretch && plan.full_spec.twopass.allow_aspect_stretch,
                   "allow_aspect_stretch must wire to full_spec.twopass");
    }
    {
        FullModeExecutionPlan plan{};
        const std::string js = R"({"mode":"t2va","width":960,"height":544,"frames":22,"twopass":true,"pass2_width":1920,"pass2_height":1088,"allow_aspect_stretch":true,"prompt":"json"})";
        CHECK_TRUE(parse_and_plan_server_parity_json(js, plan, &err), "allow_aspect_stretch JSON failed: " + err);
        CHECK_TRUE(plan.request.allow_aspect_stretch && plan.full_spec.twopass.allow_aspect_stretch,
                   "JSON allow_aspect_stretch must wire to full_spec.twopass");
    }
    // 4. Dead-flag early rejection: --pass2-control-* without --twopass + --pass2-controlnet 1
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--twopass", "--pass2-control-strength", "0.5", "--prompt", "test"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   "--pass2-control-strength without --pass2-controlnet 1 must be rejected");
    }
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--pass2-controlnet", "1", "--pass2-control-video", (scratch / "ctrl.mp4").string(), "--prompt", "test"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   "--pass2-control-video without --twopass must be rejected");
    }
    // 5. Dead-flag early rejection: mixing --from-latent with --from-cond or --stage-a-batch
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--from-latent", (scratch / "b1.latent").string(),
            "--from-cond", (scratch / "c.cond").string(), "--plan-only"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   "mixing --from-latent with --from-cond must be rejected");
    }
    {
        FullModeExecutionPlan plan{};
        const std::vector<std::string> args = {
            "--mode", "t2va", "--from-latent", (scratch / "b1.latent").string(),
            "--stage-a-batch", (scratch / "batch.jsonl").string(), "--plan-only"
        };
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   "mixing --from-latent with --stage-a-batch must be rejected");
    }
    // 6. JSON int32 overflow rejection in parse_server_parity_request_json
    {
        FullModeExecutionPlan plan{};
        const std::string js = R"({"mode":"t2va","width":999999999999,"height":544,"frames":22,"prompt":"overflow"})";
        CHECK_TRUE(!parse_and_plan_server_parity_json(js, plan, &err), "width int32 overflow must fail");
    }
    std::cout << "[PASS 12] v0.5.2 nearest-valid hints, --allow-aspect-stretch, dead-flag & int32 overflow rejection PASSED!\n";
    return true;
}

} // namespace

int main() {
    std::cout << "=== [P2_CLI_TWOPASS_PREP] Pure CPU Full-Mode CLI & Two-Pass Orchestrator Tests ===\n";
    const std::filesystem::path scratch = r9700::default_scratch_dir("test_h3_cli_twopass_cpu");
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
    std::filesystem::create_directories(scratch, ec);

    bool ok = test_1_t2va_resolutions_and_durations(scratch) &&
              test_2_ref2va_3pics_and_server_json(scratch) &&
              test_3_full_twopass_b1_c_b2_d(scratch) &&
              test_4_fl2va_first_last_and_guides(scratch) &&
              test_5_and_6_rv2v_and_locked_ref_audio(scratch) &&
              test_7_multilora_cfg_and_rejections(scratch) &&
              test_8_self_contained_latent_bundle_and_from_latent(scratch) &&
              test_9_latent_media_cache_hit_and_lru(scratch) &&
              test_10_stage2_control_latent_and_pass2_controlnet(scratch) &&
              test_11_long_take_multidiffusion_and_b2_lock_audio(scratch) &&
              test_12_v052_hints_aspect_stretch_and_dead_flags(scratch);

    std::filesystem::remove_all(scratch, ec);
    if (!ok) return 1;
    std::cout << "=== ALL P2_CLI_TWOPASS_PREP CPU TESTS PASSED ===\n";
    return 0;
}

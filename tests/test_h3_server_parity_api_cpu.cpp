#include "r9700/paths.hpp"
#include "app/h3_server_parity_api.hpp"
#include "r9700/safetensors_writer.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace r9700;
using namespace r9700::app;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg)     \
                      << "\n";                                                            \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

bool has_sub(std::string_view haystack, std::string_view needle) {
    return haystack.find(needle) != std::string_view::npos;
}

std::string extract_json_str(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\":\"";
    const size_t pos = body.find(pat);
    if (pos == std::string_view::npos) return {};
    const size_t start = pos + pat.size();
    const size_t end = body.find('"', start);
    if (end == std::string_view::npos) return {};
    return std::string(body.substr(start, end - start));
}

bool write_tiny_lora_safetensors(const fs::path& path, float scale) {
    SafetensorsWriter writer;
    const std::vector<float> lora_a(4 * 8, 0.05f * scale);
    const std::vector<float> lora_b(8 * 4, 0.04f * scale);
    const std::vector<float> alpha(1, 4.0f);
    std::string err;
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
            DType::F32, {4, 8}, lora_a.data(), false, &err)) {
        return false;
    }
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
            DType::F32, {8, 4}, lora_b.data(), false, &err)) {
        return false;
    }
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.alpha",
            DType::F32, {1}, alpha.data(), false, &err)) {
        return false;
    }
    return writer.write_to_file(path.string(), &err);
}

ServerParityApiConfig make_cpu_test_cfg(const fs::path& tmp_dir = {}) {
    ServerParityApiConfig cfg;
    cfg.models_dir = r9700::default_models_dir();
    if (!tmp_dir.empty()) {
        cfg.input_dir = tmp_dir.string();
        cfg.out_dir = (tmp_dir / "out").string();
    }
    cfg.bridge_config.probe_weights_on_disk = true;
    cfg.bridge_config.synthetic.allow_synthetic_weights = true;
    cfg.bridge_config.synthetic.allow_synthetic_media = true;
    cfg.bridge_config.synthetic.default_hidden_size = 5120;
    cfg.bridge_config.synthetic.default_num_layers = 50;
    cfg.bridge_config.synthetic.max_cpu_threads = 4;
    return cfg;
}

// (1) GET /v1/h3/capabilities real disk probe & lossless flags
bool test_1_capabilities_probe() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const auto resp = api.handle("GET", "/v1/h3/capabilities");
    CHECK(resp.status_code == 200, "expected HTTP 200 on capabilities");
    CHECK(has_sub(resp.body, "\"ok\":true"), "ok!=true");
    CHECK(has_sub(resp.body, "\"lossless_only\":true"), "lossless_only missing");
    CHECK(has_sub(resp.body, "\"reject_int4\":true"), "reject_int4 missing");
    CHECK(has_sub(resp.body, "\"reject_awq\":true"), "reject_awq missing");
    CHECK(has_sub(resp.body, "\"reject_gptq\":true"), "reject_gptq missing");
    CHECK(has_sub(resp.body, "\"spatial_alignment\":32"), "spatial_alignment!=32");
    CHECK(has_sub(resp.body, "\"temporal_formula\":\"17k+5\""), "temporal_formula!=17k+5");
    for (const char* m : {"t2va", "ref2va", "twopass_544_1088", "fl2va_guide", "rv2v", "voiceover_lipsync"}) {
        CHECK(has_sub(resp.body, m), std::string("missing tier1 mode: ") + m);
    }
    const auto caps = api.probe_capabilities();
    CHECK(caps.lossless_only && caps.reject_int4, "caps struct lossless flags false");
    CHECK(caps.tier1_modes.size() == 6, "expected 6 tier1 modes");
    CHECK(!caps.assets.empty(), "expected probed model assets");
    if (caps.models_dir_exists && caps.assets[0].exists) {
        CHECK(caps.dit_probed && caps.dit_num_layers > 0 && caps.dit_hidden_size > 0,
              "real disk DiT safetensors header probe failed");
    }
    std::cout << "[PASS] (1) GET /v1/h3/capabilities (models_dir_exists=" << caps.models_dir_exists
              << ", dit_probed=" << caps.dit_probed << ", layers=" << caps.dit_num_layers << ")\n";
    return true;
}

// (2) POST /v1/h3/plan T2VA 832x480 & 17k+5 frames (39 = 17*2+5)
bool test_2_plan_t2va_832x480() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const std::string body = R"({
        "mode": "t2va",
        "width": 832,
        "height": 480,
        "frames": 39,
        "steps": 20,
        "seed": 101,
        "shift_v": 12.0,
        "shift_a": 3.0,
        "prompt": "Golden hour waves rolling over volcanic rocks with crisp ocean surf"
    })";
    const auto resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(resp.status_code == 200, "T2VA plan failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"mode\":\"t2va\""), "expected mode=t2va");
    CHECK(has_sub(resp.body, "\"width\":832"), "expected width=832");
    CHECK(has_sub(resp.body, "\"height\":480"), "expected height=480");
    CHECK(has_sub(resp.body, "\"frames\":39"), "expected frames=39");
    CHECK(has_sub(resp.body, "\"is_twopass\":false"), "expected single-pass");
    CHECK(has_sub(resp.body, "\"code\":\"A\"") && has_sub(resp.body, "\"code\":\"B1\"") &&
              has_sub(resp.body, "\"code\":\"D\""),
          "expected stages A/B1/D");
    std::cout << "[PASS] (2) POST /v1/h3/plan T2VA 832x480 @ 39 frames (17*2+5)\n";
    return true;
}

// (3) POST /v1/h3/plan + /v1/h3/render Ref2VA multi-image references
bool test_3_ref2va_multi_image(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = R"({
        "mode": "ref2va",
        "width": 320,
        "height": 192,
        "frames": 22,
        "steps": 3,
        "seed": 202,
        "prompt": " Character in <Picture 1> greets <Picture 2> inside a warm cafe",
        "ref_images": ["synth://actor_a.png", "synth://actor_b.png"]
    })";
    const auto plan_resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(plan_resp.status_code == 200, "Ref2VA plan failed: " + plan_resp.body);
    CHECK(has_sub(plan_resp.body, "\"mode\":\"ref2va\""), "expected ref2va");
    CHECK(has_sub(plan_resp.body, "\"ref_images_count\":2"), "expected 2 ref_images");
    CHECK(has_sub(plan_resp.body, "<Picture 1>") && has_sub(plan_resp.body, "<Picture 2>"),
          "expected <Picture 1> & <Picture 2> presentation tags");

    const auto render_resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(render_resp.status_code == 200, "Ref2VA render failed: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"status\":\"succeeded\""), "expected succeeded");
    CHECK(has_sub(render_resp.body, "\"decode_invoked\":true"), "Stage D not invoked");
    CHECK(has_sub(render_resp.body, "\"passed\":true"), "release_manifest gate failed: " + render_resp.body);
    std::cout << "[PASS] (3) POST /v1/h3/plan + /render Ref2VA multi-image (<Picture 1>, <Picture 2>)\n";
    return true;
}

// (4) POST /v1/h3/render full TwoPass B1(544p)->C->B2(1088p Turbo LoRA denoise=0.50 lock_audio=true)->D + GET job
bool test_4_twopass_544_1088_and_job_query(const fs::path& tmp_dir, const fs::path& turbo_lora) {
    ServerParityApiConfig cfg = make_cpu_test_cfg(tmp_dir);
    cfg.upscaler_3d_path = "synth://minimax_h3_latent_upscaler_3d_bf16.safetensors";
    H3ServerParityApi api(std::move(cfg));
    const std::string body = std::string("{") +
        "\"mode\":\"t2va\","
        "\"twopass\":true,"
        "\"width\":960,\"height\":544,"
        "\"pass2_width\":1920,\"pass2_height\":1088,"
        "\"frames\":5,"
        "\"steps\":2,\"pass2_steps\":2,"
        "\"pass2_denoise\":0.50,"
        "\"lock_audio\":true,"
        "\"pass2_loras\":[{\"path\":\"" + turbo_lora.string() + "\",\"strength\":1.0}],"
        "\"prompt\":\"Aerial mountain ridge sunrise with wind ambience\"}";
    const auto plan_resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(plan_resp.status_code == 200, "TwoPass plan failed: " + plan_resp.body);
    CHECK(has_sub(plan_resp.body, "\"is_twopass\":true"), "expected is_twopass=true");
    CHECK(has_sub(plan_resp.body, "\"requires_lora_refold\":true"), "expected requires_lora_refold=true");

    const auto render_resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(render_resp.status_code == 200, "TwoPass render failed: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"stage_order\":[\"A\",\"B1\",\"C\",\"B2\",\"D\"]"),
          "stage order must be A->B1->C->B2->D: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"upscaler_invoked\":true"), "Stage C upscaler not invoked");
    CHECK(has_sub(render_resp.body, "\"b2_audio_bit_exact_locked\":true"), "B2 audio lock failed");
    CHECK(has_sub(render_resp.body, "\"width\":960,\"height\":544"), "B1 544p trace missing");
    CHECK(has_sub(render_resp.body, "\"width\":1920,\"height\":1088"), "B2 1088p trace missing");
    CHECK(has_sub(render_resp.body, "\"denoise\":0.5"), "B2 denoise=0.50 trace missing");
    CHECK(has_sub(render_resp.body, "\"refolded_from_prev_pass\":true"), "Turbo LoRA refold missing");

    const std::string job_id = extract_json_str(render_resp.body, "job_id");
    CHECK(!job_id.empty(), "job_id missing in render response");
    const auto job_resp = api.handle("GET", "/v1/h3/jobs/" + job_id);
    CHECK(job_resp.status_code == 200, "GET job failed");
    CHECK(job_resp.body == render_resp.body, "GET job JSON mismatch");
    CHECK(api.handle("GET", "/v1/h3/jobs/nonexistent").status_code == 404, "missing job must be 404");
    std::cout << "[PASS] (4) POST /v1/h3/render TwoPass 544p->1088p Turbo LoRA + GET /v1/h3/jobs/" << job_id << "\n";
    return true;
}

// (5) POST /v1/h3/render FL2VA first+last frame + Guide
bool test_5_fl2va_first_last_guide(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = R"({
        "mode": "fl2va",
        "width": 320,
        "height": 192,
        "frames": 22,
        "steps": 3,
        "first_frame": "synth://first_frame.png",
        "last_frame": "synth://last_frame.png",
        "guides": [{"frame_idx": 10, "path": "synth://mid_guide.png", "strength": 0.85}],
        "prompt": "Smooth camera push from doorway to sunlit window"
    })";
    const auto resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(resp.status_code == 200, "FL2VA render failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"mode\":\"fl2va\""), "expected fl2va mode");
    CHECK(has_sub(resp.body, "\"guide_items\":3"), "expected 3 guide items encoded: " + resp.body);
    CHECK(has_sub(resp.body, "\"used_reinject_engine\":true"), "expected KeyframeReinjectEngine active");
    std::cout << "[PASS] (5) POST /v1/h3/render FL2VA first+last+guide (guide_items=3, reinject=true)\n";
    return true;
}

// (6) POST /v1/h3/render RV2V ref video + external voiceover lip-sync + Multi-LoRA + CFG=3.5
bool test_6_rv2v_voiceover_multilora_cfg(const fs::path& tmp_dir, const fs::path& lora1, const fs::path& lora2) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = std::string("{") +
        "\"mode\":\"ref2va\","
        "\"width\":320,\"height\":192,\"frames\":22,\"steps\":3,"
        "\"cfg\":3.5,\"negative_prompt\":\"blurry, muted, desync\","
        "\"lock_audio\":true,"
        "\"ref_images\":[\"synth://speaker_portrait.png\"],"
        "\"ref_videos\":[\"synth://motion_ref_clip.mp4\"],"
        "\"ref_audios\":[\"synth://voiceover_32khz.wav\"],"
        "\"loras\":[{\"path\":\"" + lora1.string() + "\",\"strength\":0.75},"
        "{\"path\":\"" + lora2.string() + "\",\"strength\":0.50}],"
        "\"prompt\":\"Speaker <Picture 1> follows <Video 1> motion while lip-syncing <Audio 1>\"}";
    const auto resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(resp.status_code == 200, "RV2V+Voiceover+MultiLoRA+CFG render failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"ref_videos\":1"), "expected 1 ref_video encoded");
    CHECK(has_sub(resp.body, "\"ref_audios\":1"), "expected 1 ref_audio encoded");
    CHECK(has_sub(resp.body, "\"cfg_scale\":3.5"), "expected cfg_scale=3.5");
    CHECK(has_sub(resp.body, "\"cond_evals\":3,\"uncond_evals\":3"), "expected dual CFG branches: " + resp.body);
    CHECK(has_sub(resp.body, "\"loras_count\":2"), "expected 2 active LoRAs");
    CHECK(has_sub(resp.body, "\"lock_audio\":true"), "expected lock_audio=true");
    std::cout << "[PASS] (6) POST /v1/h3/render RV2V + Voiceover Lip-Sync + Multi-LoRA(2) + CFG=3.5\n";
    return true;
}

// (7) Negative gates HTTP 400 & 404 checks
bool test_7_negative_gates() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const auto bad_wxh = api.handle("POST", "/v1/h3/plan", R"({"mode":"t2va","width":500,"height":320,"frames":22})");
    CHECK(bad_wxh.status_code == 400 && has_sub(bad_wxh.body, "\"ok\":false"), "non-32 WxH must 400");

    const auto bad_f = api.handle("POST", "/v1/h3/plan", R"({"mode":"t2va","width":512,"height":320,"frames":24})");
    CHECK(bad_f.status_code == 400 && has_sub(bad_f.body, "\"ok\":false"), "non-17k+5 frames must 400");

    for (const char* q : {"minimax_h3_int4.safetensors", "minimax_h3_awq.safetensors", "minimax_h3_gptq.safetensors"}) {
        const std::string jb = std::string("{\"mode\":\"t2va\",\"width\":512,\"height\":320,\"frames\":22,")
            + "\"loras\":[{\"path\":\"" + q + "\",\"strength\":1.0}]}";
        const auto r1 = api.handle("POST", "/v1/h3/plan", jb);
        const auto r2 = api.handle("POST", "/v1/h3/render", jb);
        CHECK(r1.status_code == 400 && r2.status_code == 400, std::string("lossy quant must 400: ") + q);
    }
    for (const char* fld : {"dit_model_path", "upscaler_3d_path", "models_dir"}) {
        const std::string jb = std::string("{\"mode\":\"t2va\",\"width\":512,\"height\":320,\"frames\":22,\"")
            + fld + "\":\"/tmp/override\"}";
        const auto r1 = api.handle("POST", "/v1/h3/plan", jb);
        CHECK(r1.status_code == 400 && has_sub(r1.body, "forbidden"),
              std::string("HTTP model/dir override must 400: ") + fld);
    }
    const auto bad_json = api.handle("POST", "/v1/h3/plan", "{\"mode\":\"t2va\", broken");
    CHECK(bad_json.status_code == 400, "malformed JSON must 400");

    const auto r404 = api.handle("GET", "/v1/h3/unknown_endpoint");
    CHECK(r404.status_code == 404, "unknown route must 404");
    std::cout << "[PASS] (7) Negative Gates (HTTP 400 non-32 WxH, non-17k+5, INT4/AWQ/GPTQ, bad JSON; HTTP 404)\n";
    return true;
}

// (8) v0.5.0 CLI + HTTP JSON parsing, lossless defaults, H3FullModeSpec passthrough & negative checks
bool test_8_v050_cli_and_json_parsing(const fs::path& tmp_dir) {
    // Default lossless preservation check
    {
        const std::vector<std::string> def_args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--prompt", "default test"};
        FullModeExecutionPlan def_plan{};
        std::string err;
        CHECK(parse_and_plan_parity_cli(def_args, def_plan, &err), "default CLI plan failed: " + err);
        CHECK(def_plan.request.solver == "euler" && def_plan.full_spec.solver == "euler", "default solver!=euler");
        CHECK(def_plan.request.lora_compat == "exact" && def_plan.full_spec.lora_compat == "exact", "default lora_compat!=exact");
        CHECK(!def_plan.request.mux_rgb24 && !def_plan.full_spec.mux_rgb24, "default mux_rgb24 must be false");
        CHECK(!def_plan.request.pass2_curvature_grid && !def_plan.full_spec.pass2_curvature_grid, "default curvature grid must be false");
        CHECK(!def_plan.request.cfg_cache && !def_plan.full_spec.cfg_cache, "default cfg_cache must be false");
        CHECK(!def_plan.request.dc_fbcache && !def_plan.full_spec.dc_fbcache, "default dc_fbcache must be false");
        CHECK(def_plan.request.tvd_beta == 0.0f && def_plan.full_spec.tvd_beta == 0.0f, "default tvd_beta must be 0");
        const std::string pjson = format_parity_plan_json(def_plan);
        CHECK(has_sub(pjson, "\"pixel_format\":\"yuv420p\""), "default pixel_format!=yuv420p");
    }

    // Full v0.5.0 CLI flags
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22",
            "--solver", "unipc", "--lora-compat", "comfy-mmse",
            "--mux-rgb24", "--pass2-curvature-grid", "--tvd-beta", "1.25",
            "--cfg-cache", "1", "--dc-fbcache", "1",
            "--stage-a-batch", (tmp_dir / "shots.jsonl").string(),
            "--save-cond", (tmp_dir / "s1.cond.safetensors").string(),
            "--from-cond", (tmp_dir / "s0.cond.safetensors").string(),
            "--color-anchor-latent", (tmp_dir / "prev.latent.safetensors").string(),
            "--color-anchor-beta", "0.30",
            "--prompt", "v050 cli test"};
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "v0.5.0 CLI plan failed: " + err);
        CHECK(plan.full_spec.solver == "unipc", "solver!=unipc");
        CHECK(plan.full_spec.lora_compat == "comfy-mmse", "lora_compat!=comfy-mmse");
        CHECK(plan.full_spec.mux_rgb24, "mux_rgb24!=true");
        CHECK(plan.full_spec.pass2_curvature_grid, "pass2_curvature_grid!=true");
        CHECK(plan.full_spec.tvd_beta > 1.24f && plan.full_spec.tvd_beta < 1.26f, "tvd_beta!=1.25");
        CHECK(plan.full_spec.cfg_cache, "cfg_cache!=true");
        CHECK(plan.full_spec.dc_fbcache, "dc_fbcache!=true");
        CHECK(!plan.request.stage_a_batch_path.empty(), "stage_a_batch_path empty");
        CHECK(!plan.request.save_cond_path.empty() && !plan.request.from_cond_path.empty(), "cond paths empty");
        CHECK(!plan.request.color_anchor_latent_path.empty(), "color_anchor_latent_path empty");
        CHECK(plan.request.color_anchor_beta > 0.29f && plan.request.color_anchor_beta < 0.31f, "color_anchor_beta!=0.30");
        const std::string pjson = format_parity_plan_json(plan);
        CHECK(has_sub(pjson, "\"solver\":\"unipc\""), "plan json missing solver=unipc");
        CHECK(has_sub(pjson, "\"lora_compat\":\"comfy-mmse\""), "plan json missing lora_compat");
        CHECK(has_sub(pjson, "\"pixel_format\":\"rgb24\""), "plan json missing pixel_format=rgb24");
        CHECK(has_sub(pjson, "\"pass2_curvature_grid\":true"), "plan json missing pass2_curvature_grid");
        CHECK(has_sub(pjson, "\"cfg_cache\":true"), "plan json missing cfg_cache");
        CHECK(has_sub(pjson, "\"dc_fbcache\":true"), "plan json missing dc_fbcache");
        CHECK(has_sub(pjson, "\"save_cond_path\":"), "plan json missing save_cond_path");
    }

    // --no-mux-rgb24 & --pass2-curvature-grid 0
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22",
            "--mux-rgb24", "--no-mux-rgb24", "--pass2-curvature-grid", "0", "--lora-compat", "comfy-half"};
        ParityCliRequest req{};
        std::string err;
        CHECK(parse_parity_cli_args(args, req, &err), "no-mux-rgb24 parse failed: " + err);
        CHECK(!req.mux_rgb24 && !req.pass2_curvature_grid && req.lora_compat == "comfy-half", "flag override mismatch");
    }

    // HTTP JSON fields + negative bounds
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        const std::string ok_json = R"({
            "mode": "t2va", "width": 512, "height": 320, "frames": 22,
            "solver": "unipc", "lora_compat": "comfy-half",
            "mux_rgb24": true, "pass2_curvature_grid": true,
            "tvd_beta": 0.75, "cfg_cache": true, "dc_fbcache": 1,
            "color_anchor_beta": 0.25,
            "prompt": "http json v050"
        })";
        const auto r = api.handle("POST", "/v1/h3/plan", ok_json);
        CHECK(r.status_code == 200, "v0.5.0 HTTP plan failed: " + r.body);
        CHECK(has_sub(r.body, "\"solver\":\"unipc\""), "HTTP plan missing solver");
        CHECK(has_sub(r.body, "\"lora_compat\":\"comfy-half\""), "HTTP plan missing lora_compat");
        CHECK(has_sub(r.body, "\"pixel_format\":\"rgb24\""), "HTTP plan missing rgb24");
        CHECK(has_sub(r.body, "\"pass2_curvature_grid\":true"), "HTTP plan missing curvature grid");
        CHECK(has_sub(r.body, "\"cfg_cache\":true"), "HTTP plan missing cfg_cache");
        CHECK(has_sub(r.body, "\"dc_fbcache\":true"), "HTTP plan missing dc_fbcache");

        const auto bad_tvd = api.handle("POST", "/v1/h3/plan",
            R"({"mode":"t2va","width":512,"height":320,"frames":22,"tvd_beta":2.5})");
        CHECK(bad_tvd.status_code == 400, "tvd_beta > 2.0 must return 400");
        const auto bad_tvd_neg = api.handle("POST", "/v1/h3/plan",
            R"({"mode":"t2va","width":512,"height":320,"frames":22,"tvd_beta":-0.1})");
        CHECK(bad_tvd_neg.status_code == 400, "tvd_beta < 0.0 must return 400");
        const auto bad_lc = api.handle("POST", "/v1/h3/plan",
            R"({"mode":"t2va","width":512,"height":320,"frames":22,"lora_compat":"unknown"})");
        CHECK(bad_lc.status_code == 400, "unknown lora_compat must return 400");
        const auto bad_solver = api.handle("POST", "/v1/h3/plan",
            R"({"mode":"t2va","width":512,"height":320,"frames":22,"solver":"rk4"})");
        CHECK(bad_solver.status_code == 400, "unknown solver must return 400");
    }
    std::cout << "[PASS] (8) v0.5.0 CLI/JSON parsing, lossless defaults & H3FullModeSpec passthrough\n";
    return true;
}

// (9) v0.5.0 4-Wave daemon submit/status/approve/reject + cond refcount zero auto-unlink
bool test_9_v050_waves_refcount_and_unlink(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const fs::path out_dir = tmp_dir / "out";
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    const fs::path cond_file = out_dir / "scene01_shot01.cond.safetensors";
    const fs::path b1_a = out_dir / "scene01_shot01_seed0.b1.latent";
    const fs::path prev_a = out_dir / "scene01_shot01_seed0_prev.mp4";
    const fs::path b1_b = out_dir / "scene01_shot01_seed1.b1.latent";
    const fs::path prev_b = out_dir / "scene01_shot01_seed1_prev.mp4";
    { std::ofstream(cond_file, std::ios::binary) << "COND_PAYLOAD_SHARED"; }
    { std::ofstream(b1_a, std::ios::binary) << "B1_SEED_0"; }
    { std::ofstream(prev_a, std::ios::binary) << "PREV_SEED_0"; }
    { std::ofstream(b1_b, std::ios::binary) << "B1_SEED_1"; }
    { std::ofstream(prev_b, std::ios::binary) << "PREV_SEED_1"; }

    const std::string sub_a = "{\"shot_id\":\"shot_a\",\"cond_path\":\"" + cond_file.string() +
        "\",\"b1_latent_path\":\"" + b1_a.string() +
        "\",\"preview_mp4_path\":\"" + prev_a.string() +
        "\",\"cond_bytes\":33554432,\"b1_bytes\":8500000}";
    const auto ra = api.handle("POST", "/v1/waves/submit", sub_a);
    CHECK(ra.status_code == 200 && has_sub(ra.body, "\"cond_ref_count\":1"), "wave submit A failed: " + ra.body);

    const std::string sub_b = "{\"shot_id\":\"shot_b\",\"cond_path\":\"" + cond_file.string() +
        "\",\"b1_latent_path\":\"" + b1_b.string() +
        "\",\"preview_mp4_path\":\"" + prev_b.string() +
        "\",\"cond_bytes\":33554432,\"b1_bytes\":8500000}";
    const auto rb = api.handle("POST", "/v1/waves/submit", sub_b);
    CHECK(rb.status_code == 200 && has_sub(rb.body, "\"cond_ref_count\":2"), "wave submit B refcount!=2: " + rb.body);

    auto st = api.wave_pool_status();
    // Shared cond_bytes counted once (33554432) + two b1_bytes (17000000)
    CHECK(st.pending_shots == 2 && st.dynamic_pool_bytes == (33554432ULL + 17000000ULL),
          "shared cond_bytes accounting mismatch");

    const auto st_resp = api.handle("GET", "/v1/waves/status");
    CHECK(st_resp.status_code == 200 && has_sub(st_resp.body, "\"pending_shots\":2") &&
          has_sub(st_resp.body, "\"backpressure_active\":false"), "GET /v1/waves/status failed");

    // Approve shot_a, reject shot_b -> shot_b files unlinked, shared cond MUST remain (refcount=1)
    const auto app_a = api.handle("POST", "/v1/jobs/shot_a/approve", "{}");
    CHECK(app_a.status_code == 200 && has_sub(app_a.body, "\"wave_state\":\"approved\""), "approve shot_a failed");
    const auto rej_b = api.handle("POST", "/v1/jobs/shot_b/reject", "{}");
    CHECK(rej_b.status_code == 200 && has_sub(rej_b.body, "\"unlinked_b1\":true") &&
          has_sub(rej_b.body, "\"unlinked_preview\":true") &&
          has_sub(rej_b.body, "\"unlinked_cond\":false") &&
          has_sub(rej_b.body, "\"remaining_cond_ref_count\":1"), "reject shot_b mismatch: " + rej_b.body);
    CHECK(!fs::exists(b1_b) && !fs::exists(prev_b) && fs::exists(cond_file),
          "shot_b reject must unlink b1/prev but keep shared cond");

    // Rejecting shot_a drops refcount to 0 -> shared cond MUST be auto-unlinked & pool bytes drop to 0
    const auto rej_a = api.handle("POST", "/v1/jobs/shot_a/reject", "{}");
    CHECK(rej_a.status_code == 200 && has_sub(rej_a.body, "\"unlinked_cond\":true") &&
          has_sub(rej_a.body, "\"remaining_cond_ref_count\":0"), "reject shot_a must unlink cond: " + rej_a.body);
    CHECK(!fs::exists(b1_a) && !fs::exists(prev_a) && !fs::exists(cond_file),
          "refcount 0 must unlink cond_path and b1/preview");
    st = api.wave_pool_status();
    CHECK(st.dynamic_pool_bytes == 0 && st.pending_shots == 0 && st.rejected_shots == 2,
          "post-reject pool bytes/counters not cleared");

    // Approving an already rejected shot must return 409; missing shot must return 404
    CHECK(api.handle("POST", "/v1/jobs/shot_a/approve", "{}").status_code == 409, "approve rejected must 409");
    CHECK(api.handle("POST", "/v1/jobs/missing_shot/reject", "{}").status_code == 404, "reject missing must 404");
    std::cout << "[PASS] (9) v0.5.0 4-Wave submit/status/approve/reject + refcount-0 auto-unlink\n";
    return true;
}

// (10) v0.5.0 4-Wave backpressure HTTP 429 (>60 pending shots, >5.2 GiB dynamic, >=8.0 GiB hard cap)
bool test_10_v050_waves_backpressure_429(const fs::path& tmp_dir) {
    // Case A: >60 pending shots -> 61st returns 429
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        for (int i = 0; i < 60; ++i) {
            const std::string jb = "{\"shot_id\":\"p_" + std::to_string(i) + "\",\"b1_bytes\":1024}";
            const auto r = api.handle("POST", "/v1/waves/submit", jb);
            CHECK(r.status_code == 200, "shot " + std::to_string(i) + " should succeed");
        }
        CHECK(api.wave_pool_status().backpressure_active, "at 60 pending shots backpressure_active must be true");
        const auto r61 = api.handle("POST", "/v1/waves/submit", "{\"shot_id\":\"p_60\",\"b1_bytes\":1024}");
        CHECK(r61.status_code == 429 && has_sub(r61.body, "wave_pool_backpressure"), "61st shot must 429: " + r61.body);
    }
    // Case B: >5.2 GiB dynamic high watermark -> 429
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        const auto r_big = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"dyn_over\",\"b1_bytes\":5600000000}");
        CHECK(r_big.status_code == 429 && has_sub(r_big.body, "wave_pool_backpressure"), "dynamic >5.2 GiB must 429");
    }
    // Case C: >=8.0 GiB total hard cap -> 429; client static_cache_bytes MUST be ignored (server-owned)
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        const auto r_spoof = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"spoof_static\",\"static_cache_bytes\":4000000000,\"b1_bytes\":1024}");
        CHECK(r_spoof.status_code == 200, "client static_cache_bytes must not spoof server static budget");
        CHECK(api.wave_pool_status().static_cache_bytes == 0,
              "server-owned static_cache_bytes must remain 0 despite client JSON");
        const auto r_cap = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"cap_over\",\"b1_bytes\":8600000000}");
        CHECK(r_cap.status_code == 429 && has_sub(r_cap.body, "wave_pool_backpressure"), "total >=8.0 GiB must 429");
    }
    std::cout << "[PASS] (10) v0.5.0 4-Wave Backpressure HTTP 429 (>60 shots, >5.2 GiB dynamic, >=8.0 GiB hard cap)\n";
    return true;
}

// (11) v0.5.0 ReleaseManifest audit fields (solver, lora_compat, pixel_format, pass2_controlnet, long_take_windowed)
bool test_11_v050_manifest_audit_fields(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    // Standard render with unipc + comfy-mmse + mux_rgb24=true
    {
        const std::string body = R"({
            "mode": "t2va", "width": 320, "height": 192, "frames": 22, "steps": 2,
            "solver": "unipc", "lora_compat": "comfy-mmse", "mux_rgb24": true,
            "prompt": "manifest audit standard"
        })";
        const auto resp = api.handle("POST", "/v1/h3/render", body);
        CHECK(resp.status_code == 200, "render failed: " + resp.body);
        const std::string jid = extract_json_str(resp.body, "job_id");
        ServerParityJobRecord rec{};
        CHECK(api.get_job_record(jid, rec), "missing job record");
        CHECK(rec.release_manifest.solver == "unipc", "manifest.solver!=unipc");
        CHECK(rec.release_manifest.lora_compat == "comfy-mmse", "manifest.lora_compat!=comfy-mmse");
        CHECK(rec.release_manifest.pixel_format == "rgb24", "manifest.pixel_format!=rgb24");
        CHECK(!rec.release_manifest.pass2_controlnet, "manifest.pass2_controlnet should be false");
        CHECK(!rec.release_manifest.long_take_windowed, "manifest.long_take_windowed should be false for 22f");
        const std::string mj = serialize_release_manifest_json(rec.release_manifest);
        CHECK(has_sub(mj, "\"solver\": \"unipc\"") && has_sub(mj, "\"lora_compat\": \"comfy-mmse\"") &&
              has_sub(mj, "\"pixel_format\": \"rgb24\"") && has_sub(mj, "\"long_take_windowed\": false"),
              "serialized manifest JSON missing v0.5.0 fields");
    }
    // Long-take windowed (>362 frames, e.g., 379 = 17*22+5) with default yuv420p
    {
        const std::string body = R"({
            "mode": "t2va", "width": 320, "height": 192, "frames": 379, "steps": 2,
            "solver": "abm32", "lora_compat": "exact", "mux_rgb24": false,
            "prompt": "manifest audit long take"
        })";
        const auto resp = api.handle("POST", "/v1/h3/render", body);
        CHECK(resp.status_code == 200, "long-take render failed: " + resp.body);
        const std::string jid = extract_json_str(resp.body, "job_id");
        ServerParityJobRecord rec{};
        CHECK(api.get_job_record(jid, rec), "missing long-take job record");
        CHECK(rec.release_manifest.pixel_format == "yuv420p", "manifest.pixel_format!=yuv420p");
        CHECK(rec.release_manifest.long_take_windowed, "manifest.long_take_windowed must be true for 379f");
        CHECK(has_sub(resp.body, "\"long_take_windowed\":true"), "job json missing long_take_windowed:true");
    }
    std::cout << "[PASS] (11) v0.5.0 ReleaseManifest audit fields (solver/lora_compat/pixel_format/pass2_controlnet/long_take_windowed)\n";
    return true;
}

// (12) v0.5.2 P0-1 sandbox/symlink/reject safety, P1-4 /complete watermark release, static_cache_bytes immutability, JSON depth>64
bool test_12_v052_sandbox_complete_and_depth_guard(const fs::path& tmp_dir) {
    std::error_code ec;
    const fs::path out_dir = tmp_dir / "out";
    fs::create_directories(out_dir, ec);

    // 12a. Empty out_dir must reject wave paths
    {
        auto cfg = make_cpu_test_cfg(tmp_dir);
        cfg.out_dir.clear();
        H3ServerParityApi api(cfg);
        const fs::path f = out_dir / "empty_cfg_test.b1.latent";
        { std::ofstream(f, std::ios::binary) << "X"; }
        const auto r = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"e1\",\"b1_latent_path\":\"" + f.string() + "\"}");
        CHECK(r.status_code == 400, "empty out_dir must reject wave file paths with 400");
    }

    // 12b. Path outside out_dir and symlink inside out_dir -> outside must be rejected with 400; never unlinked!
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        const fs::path outside_victim = tmp_dir / "outside_victim.txt";
        { std::ofstream(outside_victim, std::ios::binary) << "DO_NOT_DELETE"; }
        const fs::path sym_inside = out_dir / "evil_link.b1.latent";
        fs::remove(sym_inside, ec);
        fs::create_symlink(outside_victim, sym_inside, ec);
        CHECK(!ec, "failed to create symlink for test");

        // Direct outside path on submit
        const auto r_out = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"bad_out\",\"b1_latent_path\":\"" + outside_victim.string() + "\"}");
        CHECK(r_out.status_code == 400, "outside b1_latent_path must return 400: " + r_out.body);

        // Symlink inside out_dir pointing outside on submit
        const auto r_sym = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"bad_sym\",\"b1_latent_path\":\"" + sym_inside.string() + "\"}");
        CHECK(r_sym.status_code == 400, "symlink b1_latent_path must return 400: " + r_sym.body);

        // Valid submit, then bad /approve final_mp4_path (outside + symlink)
        const fs::path valid_b1 = out_dir / "valid_s.b1.latent";
        { std::ofstream(valid_b1, std::ios::binary) << "OK"; }
        const auto r_ok = api.handle("POST", "/v1/waves/submit",
            "{\"shot_id\":\"ok_s\",\"b1_latent_path\":\"" + valid_b1.string() + "\",\"b1_bytes\":1024}");
        CHECK(r_ok.status_code == 200, "valid wave submit failed: " + r_ok.body);
        const auto r_app_out = api.handle("POST", "/v1/jobs/ok_s/approve",
            "{\"final_mp4_path\":\"" + outside_victim.string() + "\"}");
        CHECK(r_app_out.status_code == 400, "approve outside final_mp4_path must return 400");
        const auto r_app_sym = api.handle("POST", "/v1/jobs/ok_s/approve",
            "{\"final_mp4_path\":\"" + sym_inside.string() + "\"}");
        CHECK(r_app_sym.status_code == 400, "approve symlink final_mp4_path must return 400");

        // Post-submit symlink swap TOCTOU defense on /reject: replace valid_b1 with symlink to outside_victim
        fs::remove(valid_b1, ec);
        fs::create_symlink(outside_victim, valid_b1, ec);
        const auto r_rej = api.handle("POST", "/v1/jobs/ok_s/reject", "{}");
        CHECK(r_rej.status_code == 200, "reject should succeed while refusing to unlink symlink");
        CHECK(has_sub(r_rej.body, "\"unlinked_b1\":false"), "reject must refuse symlink unlink: " + r_rej.body);
        CHECK(fs::exists(outside_victim), "outside_victim MUST NOT be deleted by /reject");
        fs::remove(valid_b1, ec);
        fs::remove(sym_inside, ec);
        fs::remove(outside_victim, ec);
    }

    // 12c. POST /v1/jobs/<id>/complete transitions approved -> completed & releases watermark accounting
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        const fs::path c_path = out_dir / "comp_shared.cond";
        const fs::path b1_path = out_dir / "comp_shot.b1.latent";
        const fs::path final_path = out_dir / "comp_shot_final.mp4";
        { std::ofstream(c_path, std::ios::binary) << "C"; }
        { std::ofstream(b1_path, std::ios::binary) << "B"; }
        { std::ofstream(final_path, std::ios::binary) << "F"; }
        const std::string sub = "{\"shot_id\":\"comp_1\",\"cond_path\":\"" + c_path.string() +
            "\",\"b1_latent_path\":\"" + b1_path.string() +
            "\",\"cond_bytes\":3000000000,\"b1_bytes\":2000000000}";
        CHECK(api.handle("POST", "/v1/waves/submit", sub).status_code == 200, "comp_1 submit failed");
        // Completing while still pending must return 409
        CHECK(api.handle("POST", "/v1/jobs/comp_1/complete", "{}").status_code == 409,
              "complete on pending shot must 409");
        // Another 1 GiB shot would exceed 5.2 GiB dynamic watermark -> 429
        CHECK(api.handle("POST", "/v1/waves/submit", "{\"shot_id\":\"comp_2\",\"b1_bytes\":1000000000}").status_code == 429,
              "should backpressure before /complete");
        // Approve then complete -> watermark accounting released without unlinking files
        CHECK(api.handle("POST", "/v1/jobs/comp_1/approve", "{}").status_code == 200, "approve comp_1 failed");
        const auto r_comp = api.handle("POST", "/v1/jobs/comp_1/complete",
            "{\"final_mp4_path\":\"" + final_path.string() + "\"}");
        CHECK(r_comp.status_code == 200 && has_sub(r_comp.body, "\"wave_state\":\"completed\""),
              "complete comp_1 failed: " + r_comp.body);
        CHECK(fs::exists(c_path) && fs::exists(b1_path) && fs::exists(final_path),
              "complete must keep files intact on disk");
        auto st = api.wave_pool_status();
        CHECK(st.dynamic_pool_bytes == 0 && st.approved_shots == 0 && !st.backpressure_active,
              "complete must release dynamic_pool_bytes and approved_shots");
        // Now comp_2 succeeds!
        CHECK(api.handle("POST", "/v1/waves/submit", "{\"shot_id\":\"comp_2\",\"b1_bytes\":1000000000}").status_code == 200,
              "comp_2 should succeed after comp_1 /complete released watermark");
        // Idempotent complete returns 200; approve/reject after complete returns 409
        CHECK(api.handle("POST", "/v1/jobs/comp_1/complete", "{}").status_code == 200, "idempotent complete must 200");
        CHECK(api.handle("POST", "/v1/jobs/comp_1/approve", "{}").status_code == 409, "approve completed must 409");
        CHECK(api.handle("POST", "/v1/jobs/comp_1/reject", "{}").status_code == 409, "reject completed must 409");
    }

    // 12d. JSON nesting depth > 64 guard on both /v1/h3/plan and /v1/waves/submit
    {
        H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
        std::string deep_arr = "{\"a\":";
        for (int i = 0; i < 70; ++i) deep_arr.push_back('[');
        deep_arr.push_back('1');
        for (int i = 0; i < 70; ++i) deep_arr.push_back(']');
        deep_arr.push_back('}');
        const auto r_plan = api.handle("POST", "/v1/h3/plan", deep_arr);
        CHECK(r_plan.status_code == 400 && has_sub(r_plan.body, "depth"),
              "deep JSON on /v1/h3/plan must return 400 depth error: " + r_plan.body);
        const auto r_wave = api.handle("POST", "/v1/waves/submit", deep_arr);
        CHECK(r_wave.status_code == 400 && has_sub(r_wave.body, "depth"),
              "deep JSON on /v1/waves/submit must return 400 depth error: " + r_wave.body);
    }

    std::cout << "[PASS] (12) v0.5.2 P0-1 wave sandbox/symlink/reject safety, P1-4 /complete watermark release & JSON depth>64 guard\n";
    return true;
}

}  // namespace

int main() {
    const fs::path tmp_dir = r9700::default_scratch_dir("test_h3_server_parity_api_cpu");
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path turbo_lora = tmp_dir / "minimax_h3_turbo_4step_bf16.safetensors";
    const fs::path style_lora = tmp_dir / "style_cinema_f32.safetensors";
    const fs::path motion_lora = tmp_dir / "motion_crisp_f32.safetensors";
    bool ok = write_tiny_lora_safetensors(turbo_lora, 1.0f) &&
              write_tiny_lora_safetensors(style_lora, 0.8f) &&
              write_tiny_lora_safetensors(motion_lora, 0.6f);
    if (!ok) {
        std::cerr << "[FAIL] Failed to create tiny test LoRA files\n";
        fs::remove_all(tmp_dir, ec);
        return 1;
    }

    ok = ok && test_1_capabilities_probe();
    ok = ok && test_2_plan_t2va_832x480();
    ok = ok && test_3_ref2va_multi_image(tmp_dir);
    ok = ok && test_4_twopass_544_1088_and_job_query(tmp_dir, turbo_lora);
    ok = ok && test_5_fl2va_first_last_guide(tmp_dir);
    ok = ok && test_6_rv2v_voiceover_multilora_cfg(tmp_dir, style_lora, motion_lora);
    ok = ok && test_7_negative_gates();
    ok = ok && test_8_v050_cli_and_json_parsing(tmp_dir);
    ok = ok && test_9_v050_waves_refcount_and_unlink(tmp_dir);
    ok = ok && test_10_v050_waves_backpressure_429(tmp_dir);
    ok = ok && test_11_v050_manifest_audit_fields(tmp_dir);
    ok = ok && test_12_v052_sandbox_complete_and_depth_guard(tmp_dir);

    fs::remove_all(tmp_dir, ec);
    if (!ok) return 1;
    std::cout << "=== ALL P2_SERVER_API_PREP CPU TESTS PASSED ===\n";
    return 0;
}

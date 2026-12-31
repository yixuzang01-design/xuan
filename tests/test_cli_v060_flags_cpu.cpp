#include "app/h3_parity_cli_args.hpp"

#include <iostream>
#include <string>
#include <vector>

using namespace r9700::app;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

bool has_sub(const std::string& s, const std::string& sub) {
    return s.find(sub) != std::string::npos;
}

void test_default_track_a_all_v060_flags_off() {
    const std::vector<std::string> args = {
        "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22",
        "--prompt", "track a lossless default"
    };
    FullModeExecutionPlan plan{};
    std::string err;
    CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "default Track A parse failed: " + err);
    const auto& r = plan.request;
    const auto& sp = plan.full_spec;
    CHECK_TRUE(r.solver == "euler" && sp.solver == "euler", "default solver must remain euler");
    CHECK_TRUE(r.steps == 20 && r.pass2_steps == 4, "default steps must remain 20 / pass2 4");
    CHECK_TRUE(!r.fast_master && !sp.fast_master, "default fast_master must be false");
    CHECK_TRUE(!r.unipc_3m && !sp.unipc_3m, "default unipc_3m must be false");
    CHECK_TRUE(!r.curvature_grid_v2 && !sp.curvature_grid_v2, "default curvature_grid_v2 must be false");
    CHECK_TRUE(!r.cube_sparse && !sp.cube_sparse, "default cube_sparse must be false");
    CHECK_TRUE(!r.cube_sparse_v2 && !sp.cube_sparse_v2, "default cube_sparse_v2 must be false");
    CHECK_TRUE(!r.layer_adaptive_topk && !sp.layer_adaptive_topk, "default layer_adaptive_topk must be false");
    CHECK_TRUE(!r.b2_windowed_362f && !sp.b2_windowed_362f, "default b2_windowed_362f must be false");
    CHECK_TRUE(r.b2_window_overlap == 0 && sp.b2_window_overlap == 0, "default b2_window_overlap must be 0");
    CHECK_TRUE(!r.image_fast && !sp.image_fast, "default image_fast must be false");
    CHECK_TRUE(r.cn_cache_stride == 1 && sp.cn_cache_stride == 1, "default cn_cache_stride must be 1");
    CHECK_TRUE(!r.cn_share_spark_mask && !sp.cn_share_spark_mask, "default cn_share_spark_mask must be false");
    CHECK_TRUE(!r.taylorseer && !sp.taylorseer, "default taylorseer must be false");

    const std::string j = format_parity_plan_json(plan);
    CHECK_TRUE(has_sub(j, "\"unipc_3m\":false"), "plan json unipc_3m=false");
    CHECK_TRUE(has_sub(j, "\"curvature_grid_v2\":false"), "plan json curvature_grid_v2=false");
    CHECK_TRUE(has_sub(j, "\"cube_sparse_v2\":false"), "plan json cube_sparse_v2=false");
    CHECK_TRUE(has_sub(j, "\"layer_adaptive_topk\":false"), "plan json layer_adaptive_topk=false");
    CHECK_TRUE(has_sub(j, "\"b2_windowed_362f\":false"), "plan json b2_windowed_362f=false");
    CHECK_TRUE(has_sub(j, "\"b2_window_overlap\":0"), "plan json b2_window_overlap=0");
    CHECK_TRUE(has_sub(j, "\"image_fast\":false"), "plan json image_fast=false");
    CHECK_TRUE(has_sub(j, "\"cn_cache_stride\":1"), "plan json cn_cache_stride=1");
    CHECK_TRUE(has_sub(j, "\"cn_share_spark_mask\":false"), "plan json cn_share_spark_mask=false");
    CHECK_TRUE(has_sub(j, "\"taylorseer\":false"), "plan json taylorseer=false");
}

void test_fast_master_non_cn_vs_cn_and_overrides() {
    // 1. Non-CN --fast-master: 12+3 with unipc_3m + curvature_grid_v2 + cube_sparse_v2 + layer_adaptive_topk
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "124",
            "--twopass", "--fast-master", "--prompt", "non-cn fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "non-CN fast-master failed: " + err);
        CHECK_TRUE(plan.request.steps == 12 && plan.request.pass2_steps == 3, "non-CN fast-master must default to 12+3");
        CHECK_TRUE(plan.request.solver == "unipc" && plan.request.unipc_3m, "non-CN fast-master must default to unipc_3m");
        CHECK_TRUE(plan.request.curvature_grid_v2, "fast-master must enable curvature_grid_v2");
        CHECK_TRUE(plan.request.cube_sparse && plan.request.cube_sparse_v2, "fast-master must enable cube_sparse_v2");
        CHECK_TRUE(plan.request.layer_adaptive_topk, "fast-master must enable layer_adaptive_topk");
        CHECK_TRUE(plan.request.b2_window_overlap == 0, "124f fast-master leaves b2_window_overlap=0 (auto)");
        CHECK_TRUE(!plan.request.taylorseer, "fast-master must keep taylorseer OFF");
    }

    // 2. CN --fast-master: keeps 14+3
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "124",
            "--twopass", "--fast-master",
            "--controlnet", "synth://cn_union20.safetensors",
            "--control-video", "synth://depth.mp4",
            "--prompt", "cn action fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "CN fast-master failed: " + err);
        CHECK_TRUE(plan.request.steps == 14 && plan.request.pass2_steps == 3, "CN fast-master must keep 14+3");
        CHECK_TRUE(plan.request.solver == "unipc" && plan.request.unipc_3m, "CN fast-master uses unipc_3m");
    }

    // 3. 481f --fast-master: defaults b2_window_overlap=12 (3W-Locked)
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--twopass", "--fast-master", "--prompt", "481f fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "481f fast-master failed: " + err);
        CHECK_TRUE(plan.request.b2_window_overlap == 12 && plan.full_spec.b2_window_overlap == 12,
                   "481f fast-master must default b2_window_overlap=12");
    }

    // 4. User explicit --steps / --solver / --b2-window-overlap always override --fast-master
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--twopass", "--fast-master",
            "--steps", "16", "--pass2-steps", "4", "--solver", "abm32", "--b2-window-overlap", "15",
            "--prompt", "explicit override"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "fast-master explicit override failed: " + err);
        CHECK_TRUE(plan.request.steps == 16 && plan.request.pass2_steps == 4, "explicit steps must override fast-master");
        CHECK_TRUE(plan.request.solver == "abm32" && !plan.request.unipc_3m, "explicit solver must override fast-master");
        CHECK_TRUE(plan.request.b2_window_overlap == 15, "explicit b2_window_overlap must override 481f fast-master");
    }
}

void test_explicit_cli_and_json_roundtrip() {
    // CLI explicit opt-in flags + --solver unipc3m
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "362",
            "--solver", "unipc3m", "--curvature-grid-v2", "--cube-sparse-v2", "--layer-adaptive-topk",
            "--b2-windowed-362f", "--b2-window-overlap", "12", "--image-fast",
            "--cn-cache-stride", "2", "--cn-share-spark-mask", "--taylorseer",
            "--prompt", "all explicit wave3 flags"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "explicit wave3 CLI failed: " + err);
        CHECK_TRUE(plan.request.solver == "unipc" && plan.request.unipc_3m, "--solver unipc3m maps to unipc + unipc_3m");
        CHECK_TRUE(plan.request.curvature_grid_v2 && plan.request.cube_sparse && plan.request.cube_sparse_v2,
                   "cube_sparse_v2 implies cube_sparse");
        CHECK_TRUE(plan.request.layer_adaptive_topk && plan.request.b2_windowed_362f, "layer_adaptive + windowed_362f");
        CHECK_TRUE(plan.request.b2_window_overlap == 12 && plan.request.image_fast, "overlap=12 + image_fast");
        CHECK_TRUE(plan.request.cn_cache_stride == 2 && plan.request.cn_share_spark_mask && plan.request.taylorseer,
                   "cn_cache_stride=2 + cn_share_spark_mask + taylorseer");

        const std::string j = format_parity_plan_json(plan);
        CHECK_TRUE(has_sub(j, "\"unipc_3m\":true"), "json unipc_3m=true");
        CHECK_TRUE(has_sub(j, "\"curvature_grid_v2\":true"), "json curvature_grid_v2=true");
        CHECK_TRUE(has_sub(j, "\"cube_sparse_v2\":true"), "json cube_sparse_v2=true");
        CHECK_TRUE(has_sub(j, "\"layer_adaptive_topk\":true"), "json layer_adaptive_topk=true");
        CHECK_TRUE(has_sub(j, "\"b2_windowed_362f\":true"), "json b2_windowed_362f=true");
        CHECK_TRUE(has_sub(j, "\"b2_window_overlap\":12"), "json b2_window_overlap=12");
        CHECK_TRUE(has_sub(j, "\"image_fast\":true"), "json image_fast=true");
        CHECK_TRUE(has_sub(j, "\"cn_cache_stride\":2"), "json cn_cache_stride=2");
        CHECK_TRUE(has_sub(j, "\"cn_share_spark_mask\":true"), "json cn_share_spark_mask=true");
        CHECK_TRUE(has_sub(j, "\"taylorseer\":true"), "json taylorseer=true");
    }

    // HTTP Server JSON parsing
    {
        const std::string body = R"({
            "mode": "h3_image",
            "width": 1024,
            "height": 1024,
            "prompt": "json wave3 flags",
            "unipc_3m": true,
            "curvature_grid_v2": true,
            "cube_sparse_v2": true,
            "layer_adaptive_topk": true,
            "b2_windowed_362f": false,
            "b2_window_overlap": 15,
            "image_fast": true,
            "cn_cache_stride": 2,
            "cn_share_spark_mask": true,
            "taylorseer": false
        })";
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_server_parity_json(body, plan, &err, /*from_http_json=*/true),
                   "server JSON wave3 parse failed: " + err);
        CHECK_TRUE(plan.request.solver == "unipc" && plan.request.unipc_3m, "JSON unipc_3m implies solver=unipc");
        CHECK_TRUE(plan.request.image_fast && plan.full_spec.image_fast, "JSON image_fast");
        CHECK_TRUE(plan.request.b2_window_overlap == 15, "JSON b2_window_overlap=15");
        CHECK_TRUE(plan.request.cn_cache_stride == 2 && plan.request.cn_share_spark_mask, "JSON CN flags");
    }
}

void test_wave3_guardrails() {
    // 1. Forbid --taylorseer + --fast-master
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22",
            "--fast-master", "--taylorseer", "--prompt", "forbidden"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err), "--fast-master + --taylorseer must be rejected");
        CHECK_TRUE(has_sub(err, "taylorseer"), "error must mention taylorseer: " + err);
    }

    // 2. Forbid --b2-window-overlap 7 + --fast-master
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--fast-master", "--b2-window-overlap", "7", "--prompt", "forbidden"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err), "--fast-master + --b2-window-overlap 7 must be rejected");
        CHECK_TRUE(has_sub(err, "b2-window-overlap"), "error must mention b2-window-overlap: " + err);
    }

    // 3. Reject invalid --cn-cache-stride (e.g. 3 or 0)
    for (const char* bad_stride : {"0", "3", "-1"}) {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22",
            "--cn-cache-stride", bad_stride, "--prompt", "bad stride"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   std::string("invalid --cn-cache-stride ") + bad_stride + " must fail");
    }

    // 4. Reject invalid --b2-window-overlap (e.g. 9, 10, -5)
    for (const char* bad_ov : {"9", "10", "-5", "20"}) {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--b2-window-overlap", bad_ov, "--prompt", "bad overlap"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_parity_cli(args, plan, &err),
                   std::string("invalid --b2-window-overlap ") + bad_ov + " must fail");
    }

    // 5. Reject invalid combos via HTTP JSON as well
    {
        const std::string bad_json = R"({"mode":"t2va","width":512,"height":320,"frames":22,"fast_master":true,"taylorseer":true})";
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_server_parity_json(bad_json, plan, &err, true),
                   "HTTP JSON fast_master + taylorseer must fail");
    }
}

}  // namespace

int main() {
    test_default_track_a_all_v060_flags_off();
    test_fast_master_non_cn_vs_cn_and_overrides();
    test_explicit_cli_and_json_roundtrip();
    test_wave3_guardrails();
    if (g_failures == 0) {
        std::cout << "[PASS] test_cli_v060_flags_cpu: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_cli_v060_flags_cpu: " << g_failures << " failure(s).\n";
    return 1;
}

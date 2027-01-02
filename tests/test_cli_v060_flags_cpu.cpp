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
    CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "Track A default parse failed: " + err);
    CHECK_TRUE(!plan.request.fast_master, "default fast_master must be false");
    CHECK_TRUE(!plan.request.unipc_3m, "default unipc_3m must be false");
    CHECK_TRUE(!plan.request.curvature_grid_v2, "default curvature_grid_v2 must be false");
    CHECK_TRUE(!plan.request.cube_sparse_v2, "default cube_sparse_v2 must be false");
    CHECK_TRUE(!plan.request.layer_adaptive_topk, "default layer_adaptive_topk must be false");
    CHECK_TRUE(!plan.request.b2_windowed_362f, "default b2_windowed_362f must be false");
    CHECK_TRUE(plan.request.b2_window_overlap == 0, "default b2_window_overlap must be 0");
    CHECK_TRUE(!plan.request.image_fast, "default image_fast must be false");
    CHECK_TRUE(plan.request.cn_cache_stride == 1, "default cn_cache_stride must be 1");
    CHECK_TRUE(!plan.request.cn_share_spark_mask, "default cn_share_spark_mask must be false");
    CHECK_TRUE(!plan.request.taylorseer, "default taylorseer must be false");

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

void test_fast_master_post_discipline_d_and_overrides() {
    // 1. Non-CN --fast-master: post-Discipline-D 14+3 with UniPC (bh2+) + cube_sparse_v2, NO killed flags
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "124",
            "--twopass", "--fast-master", "--prompt", "non-cn fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "non-CN fast-master failed: " + err);
        CHECK_TRUE(plan.request.steps == 14 && plan.request.pass2_steps == 3, "fast-master must default to 14+3");
        CHECK_TRUE(plan.request.solver == "unipc" && !plan.request.unipc_3m, "fast-master must default to unipc bh2+ (no unipc_3m)");
        CHECK_TRUE(!plan.request.curvature_grid_v2, "fast-master must keep curvature_grid_v2 off");
        CHECK_TRUE(plan.request.cube_sparse && plan.request.cube_sparse_v2, "fast-master must enable cube_sparse_v2");
        CHECK_TRUE(!plan.request.layer_adaptive_topk, "fast-master must keep layer_adaptive_topk off");
        CHECK_TRUE(plan.request.sink_decouple && plan.request.outlier_protect, "fast-master must enable sink_decouple + outlier_protect");
        CHECK_TRUE(plan.request.dense_steps == 2, "fast-master must set dense_steps=2");
        CHECK_TRUE(plan.request.b2_window_overlap == 0, "fast-master leaves b2_window_overlap=0 (auto O=15)");
        CHECK_TRUE(!plan.request.taylorseer && !plan.request.image_fast, "fast-master must never enable killed flags");
    }

    // 2. 481f --fast-master: reverted to O=15 (b2_window_overlap=0 auto) after EXP-02 Kill Gate
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--twopass", "--fast-master", "--prompt", "481f fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "481f fast-master failed: " + err);
        CHECK_TRUE(plan.request.b2_window_overlap == 0, "481f fast-master must revert to O=15 auto (0)");
    }

    // 3. Explicit override wins over --fast-master
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481",
            "--twopass", "--fast-master", "--steps", "16", "--no-cube-sparse-v2",
            "--b2-window-overlap", "15", "--prompt", "override fast master"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "override fast-master failed: " + err);
        CHECK_TRUE(plan.request.steps == 16, "explicit --steps 16 must override fast-master");
        CHECK_TRUE(!plan.request.cube_sparse_v2, "explicit --no-cube-sparse-v2 must override fast-master");
        CHECK_TRUE(plan.request.b2_window_overlap == 15, "explicit --b2-window-overlap 15 must succeed");
    }
}

void test_surviving_cli_and_json_roundtrip() {
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "362",
            "--twopass", "--cube-sparse-v2", "--b2-windowed-362f",
            "--b2-window-overlap", "15", "--cn-cache-stride", "1",
            "--prompt", "surviving flags"
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), "surviving flags CLI failed: " + err);
        CHECK_TRUE(plan.request.cube_sparse && plan.request.cube_sparse_v2, "--cube-sparse-v2 implies cube_sparse");
        CHECK_TRUE(plan.request.b2_windowed_362f, "--b2-windowed-362f");
        CHECK_TRUE(plan.request.b2_window_overlap == 15, "--b2-window-overlap 15");
        const std::string j = format_parity_plan_json(plan);
        CHECK_TRUE(has_sub(j, "\"cube_sparse_v2\":true"), "json cube_sparse_v2=true");
        CHECK_TRUE(has_sub(j, "\"b2_windowed_362f\":true"), "json b2_windowed_362f=true");
        CHECK_TRUE(has_sub(j, "\"b2_window_overlap\":15"), "json b2_window_overlap=15");
    }

    {
        const std::string body = R"({
            "mode": "t2va",
            "width": 512,
            "height": 320,
            "frames": 124,
            "prompt": "json surviving flags",
            "fast_master": true,
            "cube_sparse_v2": true,
            "b2_window_overlap": 15
        })";
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_server_parity_json(body, plan, &err, true),
                   "server JSON surviving flags failed: " + err);
        CHECK_TRUE(plan.request.fast_master && plan.request.cube_sparse_v2, "JSON fast_master + cube_sparse_v2");
        CHECK_TRUE(plan.request.steps == 14 && plan.request.b2_window_overlap == 15, "JSON defaults + overlap=15");
    }
}

void test_discipline_d_kill_gate_guardrails() {
    // All EXP-killed flags must be hard-rejected on CLI
    const std::vector<std::vector<std::string>> killed_cli_cases = {
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--taylorseer", "--prompt", "k1"},
        {"--mode", "h3_image", "--width", "1024", "--height", "1024", "--image-fast", "--prompt", "k2"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--unipc-3m", "--prompt", "k3"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--curvature-grid-v2", "--prompt", "k4"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--layer-adaptive-topk", "--prompt", "k5"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--cn-share-spark-mask", "--prompt", "k6"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "22", "--cn-cache-stride", "2", "--prompt", "k7"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481", "--fast-master", "--b2-window-overlap", "12", "--prompt", "k8"},
        {"--mode", "t2va", "--width", "512", "--height", "320", "--frames", "481", "--fast-master", "--b2-window-overlap", "7", "--prompt", "k9"},
    };
    for (size_t i = 0; i < killed_cli_cases.size(); ++i) {
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_parity_cli(killed_cli_cases[i], plan, &err),
                   "killed CLI case #" + std::to_string(i + 1) + " must be rejected");
    }

    // Invalid --cn-cache-stride & --b2-window-overlap values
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

    // Killed flags must also be hard-rejected via HTTP JSON
    const std::vector<std::string> killed_jsons = {
        R"({"mode":"t2va","width":512,"height":320,"frames":22,"taylorseer":true})",
        R"({"mode":"h3_image","width":1024,"height":1024,"image_fast":true})",
        R"({"mode":"t2va","width":512,"height":320,"frames":22,"unipc_3m":true})",
        R"({"mode":"t2va","width":512,"height":320,"frames":22,"layer_adaptive_topk":true})",
        R"({"mode":"t2va","width":512,"height":320,"frames":22,"cn_cache_stride":2})",
        R"({"mode":"t2va","width":512,"height":320,"frames":481,"fast_master":true,"b2_window_overlap":12})",
    };
    for (size_t i = 0; i < killed_jsons.size(); ++i) {
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(!parse_and_plan_server_parity_json(killed_jsons[i], plan, &err, true),
                   "killed HTTP JSON case #" + std::to_string(i + 1) + " must be rejected");
    }
}

}  // namespace

int main() {
    test_default_track_a_all_v060_flags_off();
    test_fast_master_post_discipline_d_and_overrides();
    test_surviving_cli_and_json_roundtrip();
    test_discipline_d_kill_gate_guardrails();
    if (g_failures == 0) {
        std::cout << "[PASS] test_cli_v060_flags_cpu: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_cli_v060_flags_cpu: " << g_failures << " failure(s).\n";
    return 1;
}

#include "app/h3_parity_cli_args.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_modules.hpp"
#include "models/h3/h3_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace r9700::models::h3;

namespace {

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                         \
    do {                                                                                   \
        const double _da = static_cast<double>(a);                                         \
        const double _db = static_cast<double>(b);                                         \
        if (std::fabs(_da - _db) > (tol)) {                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got=%.12g exp=%.12g diff=%.3e)\n",     \
                         __FILE__, __LINE__, (msg), _da, _db, std::fabs(_da - _db));       \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

// ============================================================================
// Test 1: 3D Cube Permutation Bijection, Phase-Alignment & Local Shell Bricks
// ============================================================================
bool verify_single_cube_shape(
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t seg_offset,
    int32_t base_linear,
    const char* label)
{
    const int32_t N = T * H * W;
    std::vector<int32_t> perm;
    std::vector<int32_t> inv;
    build_phase_aligned_4x4x4_cube_permutation(
        T, H, W, seg_offset, base_linear, perm, &inv);

    CHECK(static_cast<int32_t>(perm.size()) == N, "perm size mismatch");
    CHECK(static_cast<int32_t>(inv.size()) == N, "inv_perm size mismatch");

    // 1. Exact bijection check + inverse round-trip
    std::vector<uint8_t> seen(static_cast<size_t>(N), 0);
    for (int32_t p = 0; p < N; ++p) {
        const int32_t lin = perm[static_cast<size_t>(p)] - base_linear;
        CHECK(lin >= 0 && lin < N, "perm value out of range");
        CHECK(seen[static_cast<size_t>(lin)] == 0, "duplicate linear index in perm");
        seen[static_cast<size_t>(lin)] = 1;
        CHECK(inv[static_cast<size_t>(lin)] == p, "inv_perm does not invert perm");
    }
    for (int32_t i = 0; i < N; ++i) {
        CHECK(seen[static_cast<size_t>(i)] == 1, "missing linear index in perm");
    }

    // 2. Interior 4x4x4 cube contiguity and 64-token phase alignment
    const int32_t t_full = (T / 4) * 4;
    const int32_t h_full = (H / 4) * 4;
    const int32_t w_full = (W / 4) * 4;
    const int32_t interior_total = t_full * h_full * w_full;
    const int32_t shell_total = N - interior_total;
    const int32_t phase_prefix = (64 - (seg_offset % 64)) % 64;

    auto decode_thw = [&](int32_t lin, int32_t& t, int32_t& h, int32_t& w) {
        w = lin % W;
        const int32_t rem = lin / W;
        h = rem % H;
        t = rem / H;
    };
    auto is_interior = [&](int32_t t, int32_t h, int32_t w) -> bool {
        return t < t_full && h < h_full && w < w_full;
    };

    // Identify all positions where interior tokens reside
    int32_t interior_start = -1;
    int32_t interior_end = -1;
    int32_t interior_seen = 0;
    for (int32_t p = 0; p < N; ++p) {
        int32_t t = 0, h = 0, w = 0;
        decode_thw(perm[static_cast<size_t>(p)] - base_linear, t, h, w);
        if (is_interior(t, h, w)) {
            if (interior_start < 0) interior_start = p;
            interior_end = p + 1;
            ++interior_seen;
        }
    }
    CHECK(interior_seen == interior_total, "interior token count mismatch");

    if (interior_total > 0) {
        // Interior cubes must form one contiguous region of 64-token 4x4x4 cubes
        CHECK(interior_end - interior_start == interior_total,
              "interior cubes are not contiguous");
        if (shell_total >= phase_prefix) {
            CHECK(((seg_offset + interior_start) % 64) == 0,
                  "interior 4x4x4 cubes not phase-aligned to 64-token Spark blocks");
        }
        const int32_t n_cubes = interior_total / 64;
        for (int32_t c = 0; c < n_cubes; ++c) {
            const int32_t p0 = interior_start + c * 64;
            int32_t min_t = T, max_t = -1, min_h = H, max_h = -1, min_w = W, max_w = -1;
            for (int32_t k = 0; k < 64; ++k) {
                int32_t t = 0, h = 0, w = 0;
                decode_thw(perm[static_cast<size_t>(p0 + k)] - base_linear, t, h, w);
                CHECK(is_interior(t, h, w), "non-interior token inside interior 64-block");
                min_t = std::min(min_t, t); max_t = std::max(max_t, t);
                min_h = std::min(min_h, h); max_h = std::max(max_h, h);
                min_w = std::min(min_w, w); max_w = std::max(max_w, w);
            }
            CHECK((min_t % 4) == 0 && (max_t - min_t) == 3, "cube T extent != 4");
            CHECK((min_h % 4) == 0 && (max_h - min_h) == 3, "cube H extent != 4");
            CHECK((min_w % 4) == 0 && (max_w - min_w) == 3, "cube W extent != 4");
        }
    }

    // 3. Boundary shell local 3-orthogonal-face brick check (NOT screen-spanning strips)
    // Collect shell sequence in permuted order (prefix + suffix)
    std::vector<int32_t> shell_seq;
    shell_seq.reserve(static_cast<size_t>(shell_total));
    for (int32_t p = 0; p < N; ++p) {
        const int32_t lin = perm[static_cast<size_t>(p)] - base_linear;
        int32_t t = 0, h = 0, w = 0;
        decode_thw(lin, t, h, w);
        if (!is_interior(t, h, w)) {
            shell_seq.push_back(lin);
        }
    }
    CHECK(static_cast<int32_t>(shell_seq.size()) == shell_total, "shell seq count mismatch");

    // For large wide-screen shapes with non-trivial shells (e.g. 1088p W=60, H=34), verify
    // that 64-token shell blocks are local 3D bricks rather than wide W=60 raster strips.
    if (W >= 32 && shell_total >= 256) {
        int32_t wide_strip_blocks = 0;
        int32_t total_shell_blocks = 0;
        double avg_span_w = 0.0;
        for (int32_t b0 = 0; b0 + 64 <= shell_total; b0 += 64) {
            int32_t min_t = T, max_t = -1, min_h = H, max_h = -1, min_w = W, max_w = -1;
            for (int32_t k = 0; k < 64; ++k) {
                int32_t t = 0, h = 0, w = 0;
                decode_thw(shell_seq[static_cast<size_t>(b0 + k)], t, h, w);
                min_t = std::min(min_t, t); max_t = std::max(max_t, t);
                min_h = std::min(min_h, h); max_h = std::max(max_h, h);
                min_w = std::min(min_w, w); max_w = std::max(max_w, w);
            }
            const int32_t span_w = max_w - min_w + 1;
            avg_span_w += static_cast<double>(span_w);
            if (span_w >= W - 4) {
                ++wide_strip_blocks;
            }
            ++total_shell_blocks;
        }
        avg_span_w /= static_cast<double>(std::max(1, total_shell_blocks));
        // Local 3-face bricks have small spatial width (<= ~16-24), whereas naive raster strips
        // span nearly the entire width W=60 across most blocks.
        if (avg_span_w >= static_cast<double>(W) * 0.55 ||
            wide_strip_blocks > std::max(2, total_shell_blocks / 6)) {
            std::fprintf(stderr,
                         "[FAIL] %s (%dx%dx%d): shell blocks look like wide screen-spanning strips "
                         "(avg_span_w=%.2f / W=%d, wide_blocks=%d/%d)\n",
                         label, T, H, W, avg_span_w, W, wide_strip_blocks, total_shell_blocks);
            return false;
        }
    }
    return true;
}

bool test_cube_permutation_bijection_and_phase_alignment() {
    struct ShapeCase {
        const char* name;
        int32_t T;
        int32_t H;
        int32_t W;
        int32_t seg_offset;
        int32_t base_linear;
    };
    const ShapeCase cases[] = {
        {"exact_8x16x20_off0",     8, 16, 20,   0,    0},
        {"exact_8x16x20_off17",    8, 16, 20,  17,  256},
        {"exact_8x16x20_off63",    8, 16, 20,  63,  512},
        {"1088p_124f_9x34x60",     9, 34, 60,  37,  128},
        {"1088p_124f_9x34x60_o0",   9, 34, 60,   0,    0},
        {"1088p_243f_15x34x60",   15, 34, 60,  19, 1024},
        {"1088p_362f_22x34x60",   22, 34, 60,  51, 2048},
        {"refimg_1x17x30",         1, 17, 30,  13,   64},
        {"tiny_prime_3x5x7",       3,  5,  7,   5,   10},
    };
    for (const auto& c : cases) {
        if (!verify_single_cube_shape(c.T, c.H, c.W, c.seg_offset, c.base_linear, c.name)) {
            return false;
        }
    }
    std::printf("[PASS] Test 1: 3D 4x4x4 cube permutation bijection, phase alignment & 3-face bricks (%zu shapes)\n",
                sizeof(cases) / sizeof(cases[0]));
    return true;
}

// ============================================================================
// Test 2: Full-Sequence Permutation & Segment-Order Decoupling (sink_decouple)
// ============================================================================
bool test_segment_order_decoupling_and_full_seq_perm() {
    // 2a. Direct build_h3_packed_layout with RefImg + RV2V CondVideo + RefAudio + Audio + Video
    const int32_t text_len = 83;
    const std::vector<std::array<int32_t, 3>> cond_video_shapes = {
        {1, 34, 60},  // RefImg (1 frame -> 1 x 17 x 30 = 510 tokens)
        {17, 34, 60}, // RV2V multi-frame CondVideo (17 x 17 x 30 = 8670 tokens)
    };
    const std::vector<int32_t> cond_audio_lengths = {40, 90};
    const int32_t audio_t = 207;
    const std::array<int32_t, 3> video_shape = {37, 34, 60}; // 124f @ 544p -> 37 x 17 x 30

    H3LayoutConfig cfg_orig{};
    cfg_orig.sink_decouple = false;
    H3LayoutConfig cfg_decoupled{};
    cfg_decoupled.sink_decouple = true;

    H3PackedLayout lay_orig{};
    H3PackedLayout lay_dec{};
    std::string err;
    CHECK(build_h3_packed_layout(text_len, cond_video_shapes, cond_audio_lengths,
                                 audio_t, video_shape, lay_orig, cfg_orig, &err),
          "build_h3_packed_layout(sink_decouple=false) failed");
    CHECK(build_h3_packed_layout(text_len, cond_video_shapes, cond_audio_lengths,
                                 audio_t, video_shape, lay_dec, cfg_decoupled, &err),
          "build_h3_packed_layout(sink_decouple=true) failed");
    CHECK(lay_orig.seq_len == lay_dec.seq_len, "packed seq_len mismatch under sink_decouple");

    // Verify decoupled segment order is strictly: Text -> RefAudio* -> Audio -> CondVideo* -> Video
    auto rank_decoupled = [](int32_t kind_code) -> int {
        switch (static_cast<H3SegmentKind>(kind_code)) {
            case H3SegmentKind::Text:      return 0;
            case H3SegmentKind::RefAudio:  return 1;
            case H3SegmentKind::Audio:     return 2;
            case H3SegmentKind::CondVideo: return 3;
            case H3SegmentKind::Video:     return 4;
            default: return 99;
        }
    };
    int prev_rank = -1;
    int32_t prev_stop = 0;
    for (const auto& s : lay_dec.segments) {
        CHECK(s.start == prev_stop, "non-contiguous segments in decoupled layout");
        CHECK(s.stop > s.start, "empty segment in decoupled layout");
        const int r = rank_decoupled(s.kind_code);
        CHECK(r >= prev_rank && r < 99,
              "decoupled layout does not follow [Text | RefAudio | Audio | CondVideo | Video]");
        prev_rank = r;
        prev_stop = s.stop;
    }
    CHECK(prev_stop == lay_dec.seq_len, "decoupled segments do not cover seq_len");

    // Verify exact position_ids equality for every token matched by (kind_code, sub_index)
    using SegKey = std::pair<int32_t, int32_t>;
    auto collect_pos = [](const H3PackedLayout& lay) {
        std::map<SegKey, std::vector<std::array<double, 3>>> out;
        for (const auto& s : lay.segments) {
            const SegKey key{s.kind_code, s.sub_index};
            auto& vec = out[key];
            for (int32_t r = s.start; r < s.stop; ++r) {
                const size_t base = static_cast<size_t>(r) * 3u;
                vec.push_back({lay.position_ids[base + 0],
                               lay.position_ids[base + 1],
                               lay.position_ids[base + 2]});
            }
        }
        return out;
    };
    const auto pos_orig = collect_pos(lay_orig);
    const auto pos_dec = collect_pos(lay_dec);
    CHECK(pos_orig.size() == pos_dec.size(), "segment key count mismatch");
    for (const auto& [key, vec_o] : pos_orig) {
        auto it = pos_dec.find(key);
        CHECK(it != pos_dec.end(), "missing segment key in decoupled layout");
        const auto& vec_d = it->second;
        CHECK(vec_o.size() == vec_d.size(), "segment token count mismatch");
        for (size_t i = 0; i < vec_o.size(); ++i) {
            CHECK_NEAR(vec_o[i][0], vec_d[i][0], 1e-12, "RoPE t mismatch");
            CHECK_NEAR(vec_o[i][1], vec_d[i][1], 1e-12, "RoPE h mismatch");
            CHECK_NEAR(vec_o[i][2], vec_d[i][2], 1e-12, "RoPE w mismatch");
        }
    }

    // 2b. Full-mode Ref2VA plan via validate_h3_full_mode_spec (RefImg + RefAudio + RV2V + Audio + Video)
    H3FullModeSpec sp_orig{};
    sp_orig.mode = H3GenerationMode::Ref2VA;
    sp_orig.width = 960;
    sp_orig.height = 544;
    sp_orig.length = 124;
    sp_orig.text_len = 113;
    sp_orig.ref_images = {{1280, 720, nullptr, 0}};
    sp_orig.ref_videos = {{960, 544, 60, true, 90, nullptr, 0, nullptr, 0}};
    sp_orig.ref_audios = {{80, nullptr, 0}};
    sp_orig.prompt = "<Picture 1> moves with <Audio 1><Video 1> and <Audio 2>";
    sp_orig.sink_decouple = false;

    H3FullModeSpec sp_dec = sp_orig;
    sp_dec.sink_decouple = true;

    H3ValidatedModePlan plan_orig{};
    H3ValidatedModePlan plan_dec{};
    CHECK(validate_h3_full_mode_spec(sp_orig, plan_orig, &err),
          "validate_h3_full_mode_spec(sink_decouple=false) failed");
    CHECK(validate_h3_full_mode_spec(sp_dec, plan_dec, &err),
          "validate_h3_full_mode_spec(sink_decouple=true) failed");

    const auto& mm_orig = plan_orig.pos_layout.packed;
    const auto& mm_dec = plan_dec.pos_layout.packed;
    CHECK(mm_orig.seq_len == mm_dec.seq_len, "Ref2VA plan seq_len mismatch");

    // Check decoupled segment order on Ref2VA full-mode plan
    prev_rank = -1;
    prev_stop = 0;
    bool saw_text = false, saw_ref_audio = false, saw_audio = false, saw_cond_vid = false, saw_vid = false;
    for (const auto& s : mm_dec.segments) {
        CHECK(s.start == prev_stop, "non-contiguous Ref2VA decoupled segment");
        const int r = rank_decoupled(s.kind_code);
        CHECK(r >= prev_rank && r < 99,
              "Ref2VA decoupled plan violates [Text | RefAudio | Audio | CondVideo | Video]");
        prev_rank = r;
        prev_stop = s.stop;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::Text)) saw_text = true;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::RefAudio)) saw_ref_audio = true;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::Audio)) saw_audio = true;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo)) saw_cond_vid = true;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::Video)) saw_vid = true;
    }
    CHECK(saw_text && saw_ref_audio && saw_audio && saw_cond_vid && saw_vid,
          "Ref2VA test must exercise all 5 segment kinds");

    // Exact position_ids set equality per (kind_code, sub_index) in full-mode Ref2VA plan
    const auto mm_pos_orig = collect_pos(mm_orig);
    const auto mm_pos_dec = collect_pos(mm_dec);
    CHECK(mm_pos_orig.size() == mm_pos_dec.size(), "Ref2VA segment map size mismatch");
    for (const auto& [key, vec_o] : mm_pos_orig) {
        auto it = mm_pos_dec.find(key);
        CHECK(it != mm_pos_dec.end(), "Ref2VA missing segment key");
        const auto& vec_d = it->second;
        CHECK(vec_o.size() == vec_d.size(), "Ref2VA segment token count mismatch");
        for (size_t i = 0; i < vec_o.size(); ++i) {
            CHECK_NEAR(vec_o[i][0], vec_d[i][0], 1e-12, "Ref2VA RoPE t mismatch");
            CHECK_NEAR(vec_o[i][1], vec_d[i][1], 1e-12, "Ref2VA RoPE h mismatch");
            CHECK_NEAR(vec_o[i][2], vec_d[i][2], 1e-12, "Ref2VA RoPE w mismatch");
        }
    }

    // 2c. Full-sequence permutation table across all segments (identity non-video, 4x4x4 cube video/CondVideo)
    // Verify w3-cube-plan's H3CubeSegGeom metadata matches both plan_dec.pos_layout.cube_seg_geoms and extract_h3_cube_seg_geoms
    CHECK(plan_dec.pos_layout.cube_seg_geoms.size() >= 3u,
          "expected RefImg + RV2V CondVideo + Target Video cube_seg_geoms");
    std::vector<H3CubeSegGeom> extracted_geoms;
    CHECK(extract_h3_cube_seg_geoms(lay_dec.segments, cond_video_shapes, video_shape,
                                    extracted_geoms, 1, 2, 2, &err),
          "extract_h3_cube_seg_geoms failed on lay_dec");
    CHECK(extracted_geoms.size() == 3u, "extract_h3_cube_seg_geoms count mismatch");
    CHECK(!extracted_geoms[0].is_target_video && !extracted_geoms[1].is_target_video &&
          extracted_geoms[2].is_target_video, "extract_h3_cube_seg_geoms target flags mismatch");

    std::vector<H3CubePermSegment> perm_segs;
    perm_segs.reserve(mm_dec.segments.size());
    size_t cube_idx = 0;
    int32_t visual_seg_count = 0;
    for (const auto& s : mm_dec.segments) {
        H3CubePermSegment ps{};
        ps.start = s.start;
        ps.stop = s.stop;
        if (s.kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo) ||
            s.kind_code == static_cast<int32_t>(H3SegmentKind::Video)) {
            CHECK(cube_idx < plan_dec.pos_layout.cube_seg_geoms.size(),
                  "cube_seg_geoms shorter than visual segments");
            const auto& cg = plan_dec.pos_layout.cube_seg_geoms[cube_idx++];
            CHECK(cg.start == s.start && cg.stop == s.stop, "cube_seg_geoms span mismatch");
            CHECK(cg.T * cg.H * cg.W == (s.stop - s.start), "cube_seg_geoms T*H*W != segment length");
            ps.t_tok = cg.T;
            ps.h_tok = cg.H;
            ps.w_tok = cg.W;
            ps.is_visual = true;
            ps.is_target_video = cg.is_target_video;
            ++visual_seg_count;
        } else {
            ps.is_visual = false;
            ps.is_target_video = false;
        }
        perm_segs.push_back(ps);
    }
    CHECK(cube_idx == plan_dec.pos_layout.cube_seg_geoms.size(), "unused cube_seg_geoms entries");
    CHECK(visual_seg_count >= 3, "expected RefImg + RV2V CondVideo + Target Video visual segments");
    std::vector<int32_t> full_perm;
    std::vector<int32_t> full_inv;
    build_full_sequence_cube_permutation(mm_dec.seq_len, perm_segs, full_perm, &full_inv);
    CHECK(static_cast<int32_t>(full_perm.size()) == mm_dec.seq_len, "full_perm size mismatch");
    CHECK(static_cast<int32_t>(full_inv.size()) == mm_dec.seq_len, "full_inv size mismatch");

    std::vector<uint8_t> seen(static_cast<size_t>(mm_dec.seq_len), 0);
    for (int32_t p = 0; p < mm_dec.seq_len; ++p) {
        const int32_t lin = full_perm[static_cast<size_t>(p)];
        CHECK(lin >= 0 && lin < mm_dec.seq_len, "full_perm out of range");
        CHECK(seen[static_cast<size_t>(lin)] == 0, "full_perm duplicate");
        seen[static_cast<size_t>(lin)] = 1;
        CHECK(full_inv[static_cast<size_t>(lin)] == p, "full_inv mismatch");
    }
    // Non-video prefix [Text | RefAudio | Audio] must stay strictly identity
    for (const auto& s : mm_dec.segments) {
        if (s.kind_code != static_cast<int32_t>(H3SegmentKind::CondVideo) &&
            s.kind_code != static_cast<int32_t>(H3SegmentKind::Video)) {
            for (int32_t p = s.start; p < s.stop; ++p) {
                CHECK(full_perm[static_cast<size_t>(p)] == p, "non-video segment not identity");
            }
        }
    }

    std::printf("[PASS] Test 2: sink_decouple segment order, RoPE invariance & full-seq cube perm (S=%d, visual_segs=%d)\n",
                mm_dec.seq_len, visual_seg_count);
    return true;
}

// ============================================================================
// Test 3: ABM32 Red-Team Mathematical Guardrails
// ============================================================================
bool test_abm32_redteam_guardrails() {
    std::string err;

    // 3a. 17-step Pass-1 with ControlNet knot pin at b=0.60 (end=0.40)
    {
        H3Abm32ScheduleConfig cfg{};
        cfg.steps = 17;
        cfg.denoise = 1.0f;
        cfg.shift_v = 12.0f;
        cfg.shift_a = 3.0f;
        cfg.gamma = 1.0f;
        cfg.lock_audio = false;
        cfg.knot_pin_b_values = {0.60f};
        cfg.max_order = 3;
        cfg.final_kp = 2;

        H3Abm32Schedule sched{};
        CHECK(build_abm32_schedule(cfg, sched, &err), "build_abm32_schedule(17, pin=0.60) failed");
        CHECK(sched.base_clock_b.size() == 18u, "base_clock_b size != 18");
        CHECK(sched.sigmas_v.size() == 18u && sched.sigmas_a.size() == 18u, "sigmas size != 18");
        CHECK(sched.steps.size() == 17u, "steps size != 17");
        CHECK_NEAR(sched.base_clock_b.front(), 1.0, 1e-9, "b_0 != 1.0");
        CHECK_NEAR(sched.base_clock_b.back(), 0.0, 1e-9, "b_N != 0.0");
        CHECK(sched.sigmas_v.back() == 0.0f && sched.sigmas_a.back() == 0.0f, "sigma_N != 0");

        int32_t pinned_idx = -1;
        for (size_t k = 0; k + 1 < sched.base_clock_b.size(); ++k) {
            CHECK(sched.base_clock_b[k] > sched.base_clock_b[k + 1], "base_clock_b not strictly decreasing");
            CHECK(sched.sigmas_v[k] > sched.sigmas_v[k + 1], "sigmas_v not strictly decreasing");
            CHECK(sched.sigmas_a[k] > sched.sigmas_a[k + 1], "sigmas_a not strictly decreasing");
            if (k > 0 && std::fabs(sched.base_clock_b[k] - 0.60) < 1e-6) {
                pinned_idx = static_cast<int32_t>(k);
            }
        }
        CHECK(pinned_idx > 0 && pinned_idx < 17, "b=0.60 knot was not pinned into interior grid");
        const auto& pin_step = sched.steps[static_cast<size_t>(pinned_idx)];
        CHECK(pin_step.is_pinned_knot, "is_pinned_knot not set at b=0.60");
        CHECK(pin_step.video.reset_history, "video.reset_history must be true at knot boundary");
        CHECK(pin_step.audio.reset_history, "audio.reset_history must be true at knot boundary");
        CHECK(pin_step.video.k_p == 1, "knot boundary must restart at 1st-order Euler");
        CHECK(pin_step.video.c1 == 0.0f && pin_step.video.c2 == 0.0f, "knot restart c1/c2 must be 0");
        CHECK_NEAR(pin_step.video.c0, pin_step.video.dt_euler, 1e-6, "knot restart c0 != dt_euler");

        // Final step sigma_N == 0 MUST have k_p >= 2 (NEVER fall back to k_p == 1 Euler!)
        const auto& last_step = sched.steps.back();
        CHECK(last_step.sigma_v_next == 0.0f, "last step sigma_v_next != 0");
        CHECK(last_step.video.k_p >= 2, "final step video k_p fell back to 1 (Euler)!");
        CHECK(last_step.audio.k_p >= 2, "final step audio k_p fell back to 1 (Euler)!");
        CHECK(!last_step.video.reset_history, "final step must not reset history");
    }

    // 3b. 3-step Pass-2 with gamma=1.25, denoise=0.50
    {
        H3Abm32ScheduleConfig cfg{};
        cfg.steps = 3;
        cfg.denoise = 0.50f;
        cfg.shift_v = 12.0f;
        cfg.shift_a = 3.0f;
        cfg.gamma = 1.25f;
        cfg.lock_audio = true;
        cfg.max_order = 3;
        cfg.final_kp = 2;

        H3Abm32Schedule sched{};
        CHECK(build_abm32_schedule(cfg, sched, &err), "build_abm32_schedule(3, gamma=1.25) failed");
        CHECK(sched.base_clock_b.size() == 4u && sched.steps.size() == 3u, "3-step size mismatch");
        CHECK_NEAR(sched.base_clock_b[0], 0.50, 1e-9, "Pass-2 b_0 != 0.50");
        CHECK_NEAR(sched.base_clock_b[3], 0.0, 1e-9, "Pass-2 b_3 != 0.0");
        for (size_t k = 0; k < 3; ++k) {
            CHECK(sched.base_clock_b[k] > sched.base_clock_b[k + 1], "Pass-2 b not strictly decreasing");
            CHECK(sched.sigmas_v[k] > sched.sigmas_v[k + 1], "Pass-2 sigmas_v not strictly decreasing");
        }
        CHECK(sched.steps[0].video.k_p == 1, "Pass-2 step 0 must cold-start at k_p=1");
        CHECK(sched.steps[1].video.k_p >= 2, "Pass-2 step 1 should be order >= 2");
        CHECK(sched.steps[2].video.k_p >= 2, "Pass-2 final step sigma_N=0 MUST have k_p >= 2");
    }

    // 3c. abm32_step_host soft-feathered mask guardrail (m_t == 0 -> 3-term ABM32; m_t > 0 -> 0-ULP Euler)
    {
        const std::vector<float> mask_t = {0.0f, 0.5f, 1.0f, 1e-5f, 0.0f, 0.25f};
        const size_t n = mask_t.size();
        const std::vector<float> x_init   = { 1.25f, -0.75f,  2.50f,  0.125f, -3.00f,  0.625f};
        const std::vector<float> v_curr   = { 0.40f, -1.20f,  0.80f, -0.50f,   1.10f, -0.90f};
        const std::vector<float> v_prev10 = {-0.30f,  0.70f, -0.45f,  0.85f,  -0.25f,  0.60f};
        const std::vector<float> v_prev20 = { 0.15f, -0.55f,  0.35f, -0.40f,   0.95f, -0.35f};

        std::vector<float> x = x_init;
        std::vector<float> vp1 = v_prev10;
        std::vector<float> vp2 = v_prev20;

        StepAbmCoeffs coeffs{};
        coeffs.c0 = -0.145f;
        coeffs.c1 =  0.062f;
        coeffs.c2 = -0.017f;
        coeffs.dt_euler = -0.100f;
        coeffs.reset_history = false;
        coeffs.k_p = 3;
        coeffs.k_c = 2;

        abm32_step_host(x.data(), v_curr.data(), vp1.data(), vp2.data(), n, coeffs, mask_t.data());

        for (size_t i = 0; i < n; ++i) {
            if (mask_t[i] == 0.0f) {
                const float exp_abm = x_init[i] + (coeffs.c0 * v_curr[i] + coeffs.c1 * v_prev10[i] + coeffs.c2 * v_prev20[i]);
                const float euler_v = x_init[i] + coeffs.dt_euler * v_curr[i];
                CHECK(std::fabs(exp_abm - euler_v) > 1e-3f, "test inputs must distinguish ABM32 from Euler");
                CHECK(std::memcmp(&x[i], &exp_abm, sizeof(float)) == 0,
                      "m_t == 0 pixel did not match 3-term ABM32 update");
            } else {
                // Strictly 0.0 ULP bit-identical to 1st-order Euler x + dt_euler * v_cur
                const float exp_euler = x_init[i] + coeffs.dt_euler * v_curr[i];
                CHECK(std::memcmp(&x[i], &exp_euler, sizeof(float)) == 0,
                      "m_t > 0 pixel violated 0.0-ULP Euler fallback guardrail!");
            }
            // Verify history shift
            CHECK(std::memcmp(&vp2[i], &v_prev10[i], sizeof(float)) == 0, "v_prev2 shift mismatch");
            CHECK(std::memcmp(&vp1[i], &v_curr[i], sizeof(float)) == 0, "v_prev1 shift mismatch");
        }
    }

    std::printf("[PASS] Test 3: ABM32 red-team guardrails (17-step knot pin b=0.60, 3-step Pass-2 gamma=1.25, 0-ULP m_t>0 Euler)\n");
    return true;
}

// ============================================================================
// Test 4: 5-Batch Forward Compaction Mathematical Non-Overlap Proof & Sim
// ============================================================================
bool test_5batch_forward_compaction_non_overlap() {
    constexpr int32_t H = 56;
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kSlackBytes = 64ULL * kMiB;

    // Exact 5 doubling batches for H=56: [0..1], [2..5], [6..13], [14..29], [30..55]
    struct Batch { int32_t begin; int32_t end_excl; };
    const std::vector<Batch> batches = {
        {0, 2},
        {2, 6},
        {6, 14},
        {14, 30},
        {30, 56},
    };

    // Verify partition covers [0..55] contiguously with no gaps/duplicates
    int32_t cursor = 0;
    for (const auto& b : batches) {
        CHECK(b.begin == cursor && b.end_excl > b.begin, "invalid batch range");
        cursor = b.end_excl;
    }
    CHECK(cursor == H, "batches do not cover all 56 heads");

    // Test realistic 1088p sequence lengths + exact 1504 MiB / 56 ceiling case
    struct CompactionCase {
        const char* name;
        size_t dst_stride;  // S_pad * D * 1B
        size_t src_stride;  // S_pad * D * 2B
        size_t copy_bytes;
        size_t slack_bytes;
    };
    const CompactionCase cases[] = {
        // Exact 1504 MiB / 56 ceiling (1504 MiB total dst, 3008 MiB total src, +64 MiB slack)
        {"exact_1504MiB_ceil",  (1504ULL * kMiB) / 56ULL, (3008ULL * kMiB) / 56ULL, (1504ULL * kMiB) / 56ULL, kSlackBytes},
        // 362f 1088p: S_pad = 219648, D = 128 -> 28,114,944 B/head (~1501.5 MiB total)
        {"362f_S219648_D128",   219648ULL * 128ULL,       219648ULL * 256ULL,       219648ULL * 128ULL,       kSlackBytes},
        // 243f 1088p: S_pad = 147584, D = 128 -> 18,890,752 B/head (~1008.9 MiB total)
        {"243f_S147584_D128",   147584ULL * 128ULL,       147584ULL * 256ULL,       147584ULL * 128ULL,       kSlackBytes},
        // 124f 1088p: S_pad = 96000, D = 128
        {"124f_S96000_D128",    96000ULL * 128ULL,        96000ULL * 256ULL,        96000ULL * 128ULL,        kSlackBytes},
    };

    for (const auto& c : cases) {
        // Mathematical interval non-overlap proof for EVERY batch:
        // For every head h written in batch b, [dst_h, dst_h + copy_bytes) MUST have
        // ZERO byte intersection with ANY unread source [src_h', src_h' + copy_bytes) for h' >= b.begin.
        // Also verify all written intervals within batch b are pairwise disjoint.
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const auto& b = batches[bi];
            for (int32_t h = b.begin; h < b.end_excl; ++h) {
                const size_t dst_lo = static_cast<size_t>(h) * c.dst_stride;
                const size_t dst_hi = dst_lo + c.copy_bytes;
                for (int32_t hp = b.begin; hp < H; ++hp) {
                    const size_t src_lo = c.slack_bytes + static_cast<size_t>(hp) * c.src_stride;
                    const size_t src_hi = src_lo + c.copy_bytes;
                    const bool overlaps = (dst_lo < src_hi) && (src_lo < dst_hi);
                    if (overlaps) {
                        std::fprintf(stderr,
                                     "[FAIL] %s batch %zu: dst[h=%d]=[%zu,%zu) overlaps unread src[h'=%d]=[%zu,%zu)\n",
                                     c.name, bi, h, dst_lo, dst_hi, hp, src_lo, src_hi);
                        return false;
                    }
                }
                for (int32_t h2 = h + 1; h2 < b.end_excl; ++h2) {
                    const size_t d2_lo = static_cast<size_t>(h2) * c.dst_stride;
                    const size_t d2_hi = d2_lo + c.copy_bytes;
                    const bool w_overlaps = (dst_lo < d2_hi) && (d2_lo < dst_hi);
                    CHECK(!w_overlaps, "within-batch destination intervals overlap");
                }
            }
        }
    }

    // Concrete in-memory adversarial simulation (scaled down proportionally by 1024x):
    // copy_bytes = 28160 B (~27.5 KiB), src_stride = 56320 B, slack = 65536 B (64 KiB)
    // Execute heads in REVERSE order within each batch to prove parallel intra-batch safety!
    {
        constexpr size_t copy_b = 28160ULL;
        constexpr size_t dst_s  = copy_b;
        constexpr size_t src_s  = 2ULL * copy_b;
        constexpr size_t slack  = 65536ULL;
        const size_t total_buf = slack + static_cast<size_t>(H) * src_s;
        std::vector<uint8_t> mem(total_buf, 0xAAu);
        std::vector<uint8_t> expected(static_cast<size_t>(H) * dst_s, 0);

        for (int32_t h = 0; h < H; ++h) {
            uint8_t* src_p = mem.data() + slack + static_cast<size_t>(h) * src_s;
            uint8_t* exp_p = expected.data() + static_cast<size_t>(h) * dst_s;
            for (size_t i = 0; i < copy_b; ++i) {
                const uint8_t val = static_cast<uint8_t>(((static_cast<size_t>(h) * 131u) ^ (i * 17u) ^ (i >> 8)) & 0xFFu);
                src_p[i] = val;
                exp_p[i] = val;
            }
        }

        for (const auto& b : batches) {
            // Adversarial reverse order within batch simulates arbitrary GPU CTA scheduling
            for (int32_t h = b.end_excl - 1; h >= b.begin; --h) {
                const uint8_t* src_p = mem.data() + slack + static_cast<size_t>(h) * src_s;
                uint8_t* dst_p = mem.data() + static_cast<size_t>(h) * dst_s;
                std::memcpy(dst_p, src_p, copy_b);
            }
        }
        CHECK(std::memcmp(mem.data(), expected.data(), expected.size()) == 0,
              "5-batch forward compaction simulation corrupted data");
    }

    std::printf("[PASS] Test 4: 5-batch forward compaction non-overlap proof & adversarial byte-exact sim (H=56)\n");
    return true;
}

// ============================================================================
// Test 5: v0.4.2 --cube-sparse & --fast-master Default cube_keep=0.15 + Explicit 0.11 Override
// ============================================================================
bool test_cube_keep_v042_defaults_and_override() {
    using namespace r9700::app;
    std::string err;

    // 5a. --cube-sparse defaults to cube_keep == 0.15f and spark_topk == 0.15f
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--cube-sparse"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "--cube-sparse CLI plan failed");
        CHECK(plan.request.cube_sparse, "--cube-sparse must set cube_sparse=true");
        CHECK_NEAR(plan.request.cube_keep, 0.15f, 1e-6, "--cube-sparse default cube_keep must be 0.15");
        CHECK_NEAR(plan.request.spark_topk, 0.15f, 1e-6, "--cube-sparse default spark_topk must be 0.15");
        CHECK_NEAR(plan.validated.sample_cfg.spark_topk, 0.15f, 1e-6, "validated spark_topk must be 0.15");
    }

    // 5b. --fast-master defaults to cube_keep == 0.15f across both Stage B1 and Stage B2
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--twopass", "--fast-master"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "--fast-master CLI plan failed");
        CHECK(plan.request.fast_master && plan.request.cube_sparse, "--fast-master enables cube_sparse");
        CHECK_NEAR(plan.request.cube_keep, 0.15f, 1e-6, "--fast-master default cube_keep must be 0.15");
        CHECK_NEAR(plan.request.spark_topk, 0.15f, 1e-6, "--fast-master default spark_topk must be 0.15");
        CHECK_NEAR(plan.validated.sample_cfg.spark_topk, 0.15f, 1e-6, "B1 spark_topk must be 0.15");
        CHECK(plan.validated.twopass_plan.has_value(), "expected twopass_plan");
        CHECK_NEAR(plan.validated.twopass_plan->stage2_sample_cfg.spark_topk, 0.15f, 1e-6, "B2 spark_topk must be 0.15");
    }

    // 5c. Explicit --cube-keep 0.11 overrides --cube-sparse default
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--cube-sparse", "--cube-keep", "0.11"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "--cube-sparse --cube-keep 0.11 failed");
        CHECK_NEAR(plan.request.cube_keep, 0.11f, 1e-6, "explicit --cube-keep 0.11 must resolve to 0.11");
        CHECK_NEAR(plan.request.spark_topk, 0.11f, 1e-6, "explicit --cube-keep 0.11 spark_topk must be 0.11");
        CHECK_NEAR(plan.validated.sample_cfg.spark_topk, 0.11f, 1e-6, "validated spark_topk must be 0.11");
    }

    // 5d. Explicit --cube-keep 0.11 overrides --fast-master default
    {
        const std::vector<std::string> args = {
            "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
            "--twopass", "--fast-master", "--cube-keep", "0.11"
        };
        FullModeExecutionPlan plan{};
        CHECK(parse_and_plan_parity_cli(args, plan, &err), "--fast-master --cube-keep 0.11 failed");
        CHECK_NEAR(plan.request.cube_keep, 0.11f, 1e-6, "--fast-master explicit --cube-keep 0.11 must resolve to 0.11");
        CHECK_NEAR(plan.request.spark_topk, 0.11f, 1e-6, "--fast-master explicit spark_topk must be 0.11");
        CHECK_NEAR(plan.validated.sample_cfg.spark_topk, 0.11f, 1e-6, "B1 explicit spark_topk must be 0.11");
        CHECK(plan.validated.twopass_plan.has_value(), "expected twopass_plan");
        CHECK_NEAR(plan.validated.twopass_plan->stage2_sample_cfg.spark_topk, 0.11f, 1e-6, "B2 explicit spark_topk must be 0.11");
    }

    std::printf("[PASS] Test 5: v0.4.2 --cube-sparse & --fast-master default cube_keep=0.15 + explicit 0.11 override\n");
    return true;
}

// ============================================================================
// Test 6: v0.5.0 Sampler (abm32_step_host_ex, end=0.85 fix, Curvature Grid,
//         Dual-Clock UniPC-bh2+, True-Node Reintegration) & LoRA Compat MMSE
// ============================================================================
bool test_v050_sampler_unipc_curvature_and_lora_compat() {
    std::string err;

    // 6a. abm32_step_host_ex(update_history=false) must NOT shift v_prev1/v_prev2
    {
        std::vector<float> x = {1.0f, -2.0f, 0.5f, 3.0f};
        const std::vector<float> x0 = x;
        const std::vector<float> vc = {0.2f, -0.4f, 0.6f, -0.8f};
        std::vector<float> vp1 = {0.1f, 0.2f, -0.3f, 0.4f};
        std::vector<float> vp2 = {-0.05f, 0.15f, -0.25f, 0.35f};
        const std::vector<float> vp1_orig = vp1;
        const std::vector<float> vp2_orig = vp2;

        StepAbmCoeffs c{};
        c.c0 = -0.25f; c.c1 = 0.08f; c.c2 = -0.02f; c.dt_euler = -0.19f;
        c.reset_history = false;
        abm32_step_host_ex(x.data(), vc.data(), vp1.data(), vp2.data(), x.size(), c, nullptr, false);
        for (size_t i = 0; i < x.size(); ++i) {
            const float exp_x = x0[i] + c.c0 * vc[i] + c.c1 * vp1_orig[i] + c.c2 * vp2_orig[i];
            CHECK_NEAR(x[i], exp_x, 1e-6, "abm32_step_host_ex(false) state update mismatch");
            CHECK(std::memcmp(&vp1[i], &vp1_orig[i], sizeof(float)) == 0, "update_history=false mutated v_prev1");
            CHECK(std::memcmp(&vp2[i], &vp2_orig[i], sizeof(float)) == 0, "update_history=false mutated v_prev2");
        }
        // Verify update_history=true shifts ring identically to abm32_step_host
        std::vector<float> x_a = x0, vp1_a = vp1_orig, vp2_a = vp2_orig;
        std::vector<float> x_b = x0, vp1_b = vp1_orig, vp2_b = vp2_orig;
        abm32_step_host(x_a.data(), vc.data(), vp1_a.data(), vp2_a.data(), x_a.size(), c, nullptr);
        abm32_step_host_ex(x_b.data(), vc.data(), vp1_b.data(), vp2_b.data(), x_b.size(), c, nullptr, true);
        CHECK(std::memcmp(x_a.data(), x_b.data(), x_a.size() * sizeof(float)) == 0, "abm32_step_host != ex(true) x");
        CHECK(std::memcmp(vp1_a.data(), vp1_b.data(), vp1_a.size() * sizeof(float)) == 0, "abm32_step_host != ex(true) vp1");
        CHECK(std::memcmp(vp2_a.data(), vp2_b.data(), vp2_a.size() * sizeof(float)) == 0, "abm32_step_host != ex(true) vp2");
    }

    // 6b. end=0.85 (b_pin = 0.15) terminal knot-pinning fix on 3-step Pass-2 (gamma=1.25 and gamma=1.0)
    for (float gamma_val : {1.25f, 1.0f}) {
        H3Abm32ScheduleConfig cfg{};
        cfg.steps = 3;
        cfg.denoise = 0.50f;
        cfg.shift_v = 12.0f;
        cfg.shift_a = 3.0f;
        cfg.gamma = gamma_val;
        cfg.lock_audio = true;
        cfg.knot_pin_b_values = {0.15f}; // end=0.85 -> b_end = 0.15
        cfg.max_order = 3;
        cfg.final_kp = 2;

        H3Abm32Schedule sched{};
        CHECK(build_abm32_schedule(cfg, sched, &err), ("build_abm32_schedule(3, end=0.85) failed: " + err).c_str());
        CHECK(sched.base_clock_b.size() == 4u && sched.steps.size() == 3u, "3-step schedule size mismatch");
        for (size_t k = 0; k < 3; ++k) {
            CHECK(sched.base_clock_b[k] > sched.base_clock_b[k + 1], "end=0.85 grid not strictly decreasing");
        }
        // Final step must NOT reset history or drop to 1st-order Euler
        CHECK(!sched.steps[2].is_pinned_knot, "end=0.85 must not mark final step as pinned knot");
        CHECK(!sched.steps[2].video.reset_history, "end=0.85 must not reset history at final step");
        CHECK(sched.steps[2].video.k_p >= 2, "end=0.85 must keep final step k_p >= 2 (no Euler fallback)");
        // Final step must exit CN window (sigma_v[2] < percent_to_h3_sigma(0.85, 12.0)) -> NOT 3/3 CN steps
        const auto cn_mask = compute_controlnet_active_steps(sched.sigmas_v, 12.0f, 0.0f, 0.85f, 0.70f);
        CHECK(cn_mask.size() == 3u, "cn_mask size != 3");
        CHECK(cn_mask[2] == 0u, "end=0.85 fix failed: final step still triggers 3/3 ControlNet!");
    }

    // 6c. build_pass2_curvature_grid exact tables + generalized power grid + knot pinning
    {
        const auto g3 = build_pass2_curvature_grid(3, 0.50f);
        CHECK(g3.size() == 4u, "curvature grid(3, 0.50) size != 4");
        CHECK_NEAR(g3[0], 0.5000, 1e-9, "g3[0]");
        CHECK_NEAR(g3[1], 0.1321, 1e-9, "g3[1]");
        CHECK_NEAR(g3[2], 0.0367, 1e-9, "g3[2]");
        CHECK_NEAR(g3[3], 0.0000, 1e-9, "g3[3]");

        const auto g2 = build_pass2_curvature_grid(2, 0.50f);
        CHECK(g2.size() == 3u, "curvature grid(2, 0.50) size != 3");
        CHECK_NEAR(g2[0], 0.5000, 1e-9, "g2[0]");
        CHECK_NEAR(g2[1], 0.0740, 1e-9, "g2[1]");
        CHECK_NEAR(g2[2], 0.0000, 1e-9, "g2[2]");

        std::vector<bool> pinned;
        const auto g5 = build_pass2_curvature_grid(5, 0.65f, {0.20f}, &pinned);
        CHECK(g5.size() == 6u && pinned.size() == 6u, "curvature grid(5, 0.65) size mismatch");
        CHECK_NEAR(g5.front(), 0.65, 1e-6, "g5 front != 0.65");
        CHECK_NEAR(g5.back(), 0.0, 1e-9, "g5 back != 0.0");
        bool found_pin = false;
        for (size_t k = 0; k + 1 < g5.size(); ++k) {
            CHECK(g5[k] > g5[k + 1], "g5 not strictly decreasing");
            if (k > 0 && k < 4 && pinned[k] && std::fabs(g5[k] - 0.20) < 1e-6) {
                found_pin = true;
            }
        }
        CHECK(found_pin, "g5 failed to pin interior knot 0.20");
    }

    // 6d. Dual-Clock UniPC-bh2+: shift-invariant delta_lambda, constant-velocity exactness, final closure no overshoot, 2nd-order convergence
    {
        H3UniPcScheduleConfig ucfg{};
        ucfg.steps = 14;
        ucfg.denoise = 1.0f;
        ucfg.shift_v = 12.0f;
        ucfg.shift_a = 3.0f;
        ucfg.lock_audio = false;
        ucfg.knot_pin_b_values = {0.60f};
        H3UniPcSchedule usched{};
        CHECK(build_unipc_schedule(ucfg, usched, &err), ("build_unipc_schedule(14) failed: " + err).c_str());
        CHECK(usched.steps.size() == 14u, "UniPC 14-step size mismatch");
        for (int32_t n = 0; n < 14; ++n) {
            const auto& st = usched.steps[static_cast<size_t>(n)];
            // Constant-velocity consistency: c0 + c1 + c2 == dt_euler
            const float sum_v = st.video.c0 + st.video.c1 + st.video.c2;
            const float sum_a = st.audio.c0 + st.audio.c1 + st.audio.c2;
            CHECK_NEAR(sum_v, st.video.dt_euler, 1e-5, "UniPC video coeff sum != dt_euler");
            CHECK_NEAR(sum_a, st.audio.dt_euler, 1e-5, "UniPC audio coeff sum != dt_euler");
            // Shift-invariant delta_lambda_v == delta_lambda_a on all interior steps
            if (n > 0 && n < 13) {
                const double expected_dl = std::log(((1.0 - st.b_next) * st.b) / (st.b_next * (1.0 - st.b)));
                CHECK_NEAR(st.video.delta_lambda, expected_dl, 1e-5, "video delta_lambda formula mismatch");
                CHECK_NEAR(st.audio.delta_lambda, expected_dl, 1e-5, "audio delta_lambda formula mismatch");
                CHECK(std::fabs(st.video.delta_lambda - st.audio.delta_lambda) <= 1e-6f,
                      "delta_lambda_v != delta_lambda_a on interior step");
            }
        }
        // Final step regularized closure must NOT overshoot (+70.1% Mobius overshoot eliminated)
        const auto& last = usched.steps.back();
        CHECK(last.video.is_final_closure && last.audio.is_final_closure, "final step is_final_closure not set");
        CHECK(last.video.order == 2 && last.audio.order == 2, "final step must remain order 2");
        CHECK(std::fabs(last.video.c0 / last.video.dt_euler) < 1.65f, "UniPC final closure overshot Mobius bound");

        // Verify UniPC Pass-2 3-step curvature grid integration + 2nd-order convergence vs Euler on nonlinear ODE
        auto run_ode_err = [&](int32_t steps, int32_t max_order) -> double {
            H3UniPcScheduleConfig scfg{};
            scfg.steps = steps;
            scfg.denoise = 0.80f;
            scfg.shift_v = 12.0f;
            scfg.shift_a = 3.0f;
            scfg.lock_audio = true;
            scfg.max_order = max_order;
            H3UniPcSchedule s{};
            if (!build_unipc_schedule(scfg, s, &err)) return 1e9;
            // Exact ODE: x(sigma) = exp(0.8 * sigma) => v(sigma) = 0.8 * exp(0.8 * sigma)
            const double sig0 = sigma_from_base_clock(0.80, 12.0);
            float x = static_cast<float>(std::exp(0.8 * sig0));
            float vp1 = 0.0f, vp2 = 0.0f;
            for (const auto& step : s.steps) {
                const float vc = static_cast<float>(0.8 * std::exp(0.8 * static_cast<double>(step.sigma_v)));
                unipc_step_host(&x, &vc, &vp1, &vp2, 1, step.video, nullptr, true);
            }
            return std::fabs(static_cast<double>(x) - 1.0); // exact x(0) = exp(0) = 1.0
        };
        const double err_euler_16 = run_ode_err(16, 1);
        const double err_euler_32 = run_ode_err(32, 1);
        const double err_unipc_16 = run_ode_err(16, 2);
        const double err_unipc_32 = run_ode_err(32, 2);
        CHECK(err_unipc_16 < err_euler_16 * 0.40, "UniPC-bh2+ (16) must strongly beat 1st-order Euler on smooth ODE");
        CHECK(err_unipc_32 < err_euler_32 * 0.20, "UniPC-bh2+ (32) must beat 1st-order Euler by >5x on smooth ODE");
        CHECK(err_unipc_32 < err_unipc_16 * 0.30, "UniPC-bh2+ must show ~2nd-order convergence on grid refinement");

        // Verify UniPC with use_pass2_curvature_grid=true on 3-step Pass-2 (denoise=0.50)
        {
            H3UniPcScheduleConfig p2cfg{};
            p2cfg.steps = 3;
            p2cfg.denoise = 0.50f;
            p2cfg.shift_v = 12.0f;
            p2cfg.shift_a = 3.0f;
            p2cfg.lock_audio = true;
            p2cfg.use_pass2_curvature_grid = true;
            H3UniPcSchedule p2s{};
            CHECK(build_unipc_schedule(p2cfg, p2s, &err), "UniPC Pass-2 curvature schedule failed");
            CHECK(p2s.base_clock_b.size() == 4u && p2s.steps.size() == 3u, "UniPC Pass-2 size mismatch");
            CHECK_NEAR(p2s.base_clock_b[1], 0.1321, 1e-9, "UniPC Pass-2 b[1]");
            CHECK_NEAR(p2s.base_clock_b[2], 0.0367, 1e-9, "UniPC Pass-2 b[2]");
            CHECK(p2s.steps[2].video.is_final_closure && p2s.steps[2].video.order == 2, "UniPC Pass-2 final closure");
        }
    }

    // 6e. reintegrate_unipc_true_nodes (DC-FBCache skipped-step true-node reintegration) + unipc_step_host(update_history=false)
    {
        const StepUniPcCoeffs c_adj = reintegrate_unipc_true_nodes(0.40, 0.30, 0.50, 0.60, 12.0f, 2, false);
        const StepUniPcCoeffs c_skip = reintegrate_unipc_true_nodes(0.40, 0.30, 0.60, 0.70, 12.0f, 2, false);
        CHECK(c_adj.order == 2 && c_skip.order == 2, "reintegrate_unipc_true_nodes order != 2");
        CHECK_NEAR(c_adj.c0 + c_adj.c1 + c_adj.c2, c_adj.dt_euler, 1e-5, "c_adj sum != dt_euler");
        CHECK_NEAR(c_skip.c0 + c_skip.c1 + c_skip.c2, c_skip.dt_euler, 1e-5, "c_skip sum != dt_euler");
        // Larger true-node spacing (skip) must reduce extrapolation weight |c1| to prevent fake-derivative blow-up
        CHECK(std::fabs(c_skip.c1) < std::fabs(c_adj.c1), "skipped true-node spacing did not damp extrapolation");

        const StepUniPcCoeffs c_fin = reintegrate_unipc_true_nodes(0.0367, 0.0, 0.1321, 0.5000, 12.0f, 2, true);
        CHECK(c_fin.is_final_closure && c_fin.order == 2, "reintegrate final closure flags mismatch");
        CHECK_NEAR(c_fin.c0 + c_fin.c1 + c_fin.c2, c_fin.dt_euler, 1e-5, "reintegrate final sum != dt_euler");
        CHECK(std::fabs(c_fin.c0 / c_fin.dt_euler) <= 1.5001f, "reintegrate final closure exceeded 1.5x bound");

        // Verify unipc_step_host(update_history=false) preserves v_prev1/v_prev2 and m_t>0 Euler guardrail
        float x[2] = {1.0f, 2.0f};
        const float vc[2] = {0.5f, -0.5f};
        float vp1[2] = {0.25f, -0.25f};
        float vp2[2] = {0.1f, -0.1f};
        const float mask[2] = {0.0f, 0.5f};
        unipc_step_host(x, vc, vp1, vp2, 2, c_skip, mask, false);
        CHECK_NEAR(x[0], 1.0f + c_skip.c0 * 0.5f + c_skip.c1 * 0.25f + c_skip.c2 * 0.1f, 1e-6, "unipc unmasked update");
        CHECK_NEAR(x[1], 2.0f + c_skip.dt_euler * (-0.5f), 1e-6, "unipc m_t>0 Euler fallback");
        CHECK(vp1[0] == 0.25f && vp1[1] == -0.25f && vp2[0] == 0.1f && vp2[1] == -0.1f,
              "unipc_step_host(update_history=false) mutated history buffers");
    }

    // 6f. H3LoraCompatMode string/parse roundtrip & compute_bf16_rne_mmse_gain_host
    {
        CHECK(std::string(to_string(H3LoraCompatMode::Exact)) == "exact", "to_string Exact");
        CHECK(std::string(to_string(H3LoraCompatMode::ComfyHalf)) == "comfy-half", "to_string ComfyHalf");
        CHECK(std::string(to_string(H3LoraCompatMode::ComfyMmse)) == "comfy-mmse", "to_string ComfyMmse");

        H3LoraCompatMode m = H3LoraCompatMode::Exact;
        CHECK(parse_h3_lora_compat_mode("exact", m, &err) && m == H3LoraCompatMode::Exact, "parse exact");
        CHECK(parse_h3_lora_compat_mode(" COMFY-HALF ", m, &err) && m == H3LoraCompatMode::ComfyHalf, "parse comfy-half");
        CHECK(parse_h3_lora_compat_mode("comfy-mmse", m, &err) && m == H3LoraCompatMode::ComfyMmse, "parse comfy-mmse");
        CHECK(!parse_h3_lora_compat_mode("tanh-magic", m, &err), "invalid mode must fail");

        // Degenerate zero-denominator (dead-zone swallowed delta & empty input) -> 1.0f
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(nullptr, nullptr, 0), 1.0f, 1e-6, "null MMSE gain != 1.0");
        const std::vector<float> base_one(64, 1.0f);
        const std::vector<float> tiny_delta(64, 1e-5f); // well below BF16 half-ULP (0.00390625) at 1.0
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(base_one.data(), tiny_delta.data(), base_one.size()),
                   1.0f, 1e-6, "zero-denominator dead-zone MMSE gain must return 1.0f");

        // Exact BF16-representable large delta (d = 0.25f) -> d_rne == d_exact -> gain == 1.0f
        const std::vector<float> exact_delta(64, 0.25f);
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(base_one.data(), exact_delta.data(), base_one.size()),
                   1.0f, 1e-6, "exact BF16 delta MMSE gain != 1.0");

        // Sub-ULP rounding down (d = 0.010f at base=1.0 -> d_rne = 1/128 = 0.0078125 => alpha = 0.010 / 0.0078125 = 1.28)
        const std::vector<float> down_delta(64, 0.010f);
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(base_one.data(), down_delta.data(), base_one.size()),
                   1.28f, 1e-4, "sub-ULP rounding down MMSE gain != 1.28");

        // Clamp upper bound 1.35 (d = 0.0115f -> d_rne = 0.0078125 => raw 1.472 -> clamped 1.35)
        const std::vector<float> hi_delta(64, 0.0115f);
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(base_one.data(), hi_delta.data(), base_one.size()),
                   1.35f, 1e-6, "upper clamp MMSE gain != 1.35");

        // Clamp lower bound 0.80 (d = 0.005f -> d_rne = 0.0078125 => raw 0.64 -> clamped 0.80)
        const std::vector<float> lo_delta(64, 0.005f);
        CHECK_NEAR(compute_bf16_rne_mmse_gain_host(base_one.data(), lo_delta.data(), base_one.size()),
                   0.80f, 1e-6, "lower clamp MMSE gain != 0.80");
    }

    std::printf("[PASS] Test 6: v0.5.0 UniPC-bh2+, Pass-2 curvature grid, end=0.85 fix, true-node reint & LoRA MMSE compat\n");
    return true;
}

bool test_v060_wave3_unipc3m_curvature_v2_and_u_topk() {
    std::string err;

    // 7a. Curvature-Grid 2.0: 12-step final |d_sigma_v| <= 0.12, strict monotonicity, exact endpoints
    {
        const auto g12 = build_dual_clock_curvature_grid_v2(12, 1.0f, 12.0f, 3.0f);
        CHECK(g12.size() == 13u, "curvature_grid_v2(12) size != 13");
        CHECK_NEAR(g12.front(), 1.0, 1e-9, "curvature_grid_v2(12) start != 1.0");
        CHECK_NEAR(g12.back(), 0.0, 1e-12, "curvature_grid_v2(12) end != 0.0");
        for (size_t k = 0; k + 1 < g12.size(); ++k) {
            CHECK(g12[k] > g12[k + 1], "curvature_grid_v2(12) not strictly decreasing");
        }
        const double final_d_sigma_v = sigma_from_base_clock(g12[11], 12.0);
        CHECK(final_d_sigma_v > 0.0 && final_d_sigma_v <= 0.12,
              "curvature_grid_v2(12) final |d_sigma_v| must be <= 0.12");

        // Knot pinning for end=0.40 (b_pin=0.60) and end=0.85 (b_pin=0.15) on 12-step & 3-step Pass-2
        std::vector<bool> pinned12;
        const auto g12_pin = build_dual_clock_curvature_grid_v2(12, 1.0f, 12.0f, 3.0f, {0.60f, 0.15f}, &pinned12);
        CHECK(g12_pin.size() == 13u && pinned12.size() == 13u, "curvature_grid_v2(12, pinned) size mismatch");
        CHECK(!pinned12[11], "curvature_grid_v2(12) must never pin final interior knot");
        bool hit_060 = false;
        bool hit_015 = false;
        for (size_t k = 0; k + 1 < g12_pin.size(); ++k) {
            CHECK(g12_pin[k] > g12_pin[k + 1], "curvature_grid_v2(12, pinned) not strictly decreasing");
            if (k > 0 && k < 11 && pinned12[k]) {
                if (std::fabs(g12_pin[k] - 0.60) < 1e-6) hit_060 = true;
                if (std::fabs(g12_pin[k] - 0.15) < 1e-6) hit_015 = true;
            }
        }
        CHECK(hit_060 && hit_015, "curvature_grid_v2(12) failed to pin end=0.40 and end=0.85 interior knots");

        std::vector<bool> pinned3;
        const auto g3_end85 = build_dual_clock_curvature_grid_v2(3, 0.50f, 12.0f, 3.0f, {0.15f}, &pinned3);
        CHECK(g3_end85.size() == 4u && pinned3.size() == 4u, "curvature_grid_v2(3, end=0.85) size mismatch");
        CHECK(!pinned3[2], "curvature_grid_v2(3, end=0.85) must not pin final interior knot");
        for (size_t k = 0; k + 1 < g3_end85.size(); ++k) {
            CHECK(g3_end85[k] > g3_end85[k + 1], "curvature_grid_v2(3, end=0.85) not strictly decreasing");
        }
        std::vector<float> sigs3(4, 0.0f);
        for (size_t k = 0; k < 4; ++k) {
            sigs3[k] = (g3_end85[k] <= 0.0) ? 0.0f : time_snr_shift_f32(12.0f, static_cast<float>(g3_end85[k]));
        }
        const auto cn3 = compute_controlnet_active_steps(sigs3, 12.0f, 0.0f, 0.85f, 0.70f);
        CHECK(cn3.size() == 3u && cn3[2] == 0u, "curvature_grid_v2(3, end=0.85) final step must exit CN");
    }

    // 7b. Dual-Clock UniPC-3M: consistency, |c2| clamp, r_n > 1.6 fallback, knot-pin restart, ODE accuracy & bh2 compat
    {
        H3UniPcScheduleConfig cfg3{};
        cfg3.steps = 12;
        cfg3.denoise = 1.0f;
        cfg3.shift_v = 12.0f;
        cfg3.shift_a = 3.0f;
        cfg3.lock_audio = false;
        cfg3.use_curvature_grid_v2 = true;
        cfg3.enable_unipc_3m = true;
        cfg3.max_order = 3;
        cfg3.max_step_ratio_3m = 1.6f;
        cfg3.c2_euler_clamp_ratio = 0.20f;
        cfg3.knot_pin_b_values = {0.60f}; // end=0.40

        H3UniPcSchedule sched3{};
        CHECK(build_unipc_schedule(cfg3, sched3, &err), ("build_unipc_schedule(3M) failed: " + err).c_str());
        CHECK(sched3.steps.size() == 12u, "UniPC-3M 12-step size mismatch");

        int32_t order3_count = 0;
        int32_t pin_restart_count = 0;
        for (int32_t n = 0; n < 12; ++n) {
            const auto& st = sched3.steps[static_cast<size_t>(n)];
            // First-order consistency: c0 + c1 + c2 == dt_exact
            CHECK_NEAR(st.video.c0 + st.video.c1 + st.video.c2, st.video.dt_euler, 1e-5,
                       "UniPC-3M video c0+c1+c2 != dt_euler");
            CHECK_NEAR(st.audio.c0 + st.audio.c1 + st.audio.c2, st.audio.dt_euler, 1e-5,
                       "UniPC-3M audio c0+c1+c2 != dt_euler");
            // Guardrail 3: hard clamp |c2| <= 0.20 * |dt_euler|
            CHECK(std::fabs(st.video.c2) <= 0.20f * std::fabs(st.video.dt_euler) + 1e-6f,
                  "UniPC-3M video |c2| exceeded 0.20*|dt_euler|");
            CHECK(std::fabs(st.audio.c2) <= 0.20f * std::fabs(st.audio.dt_euler) + 1e-6f,
                  "UniPC-3M audio |c2| exceeded 0.20*|dt_euler|");
            if (st.video.order == 3) ++order3_count;
            if (st.is_pinned_knot) {
                ++pin_restart_count;
                CHECK(st.video.reset_history && st.video.order == 1,
                      "UniPC-3M pinned knot must force order-1 restart");
                CHECK(st.audio.reset_history && st.audio.order == 1,
                      "UniPC-3M audio pinned knot must force order-1 restart");
            }
        }
        CHECK(order3_count >= 5, "UniPC-3M should reach order 3 on smooth interior steps");
        CHECK(pin_restart_count == 1, "UniPC-3M should restart exactly once at end=0.40 pinned knot");
        const auto& last3 = sched3.steps.back();
        CHECK(last3.video.is_final_closure && last3.audio.is_final_closure,
              "UniPC-3M final step must set is_final_closure");
        CHECK(std::isfinite(last3.video.c0) && std::isfinite(last3.video.c1) && std::isfinite(last3.video.c2),
              "UniPC-3M final closure coefficients must be finite");
        CHECK(std::fabs(last3.video.c0 / last3.video.dt_euler) < 2.25f,
              "UniPC-3M final closure overshot regularized bound");

        // Guardrail 2: r_n > max_step_ratio_3m (1.6) must automatically drop back to bh2 (c2 == 0, order == 2)
        H3UniPcScheduleConfig cfg_ratio{};
        cfg_ratio.steps = 12;
        cfg_ratio.denoise = 1.0f;
        cfg_ratio.shift_v = 12.0f;
        cfg_ratio.shift_a = 3.0f;
        cfg_ratio.lock_audio = true;
        cfg_ratio.use_curvature_grid_v2 = true;
        cfg_ratio.enable_unipc_3m = true;
        cfg_ratio.max_order = 3;
        cfg_ratio.max_step_ratio_3m = 1.10f; // Triggered on late interior steps where r_n reaches ~1.52
        H3UniPcSchedule sched_ratio{};
        CHECK(build_unipc_schedule(cfg_ratio, sched_ratio, &err),
              ("build_unipc_schedule(ratio fallback) failed: " + err).c_str());
        int32_t fallback_count = 0;
        for (int32_t n = 2; n < 12; ++n) {
            const auto& prev_st = sched_ratio.steps[static_cast<size_t>(n - 1)];
            const auto& cur_st = sched_ratio.steps[static_cast<size_t>(n)];
            const double rn = static_cast<double>(cur_st.video.delta_lambda) /
                              std::max(static_cast<double>(prev_st.video.delta_lambda), 1e-12);
            if (rn > 1.1001) {
                ++fallback_count;
                CHECK(cur_st.video.order == 2, "r_n > max_step_ratio_3m must fall back to order 2");
                CHECK_NEAR(cur_st.video.c2, 0.0f, 1e-7, "r_n > max_step_ratio_3m fallback must set c2 == 0");
                CHECK_NEAR(cur_st.video.c0 + cur_st.video.c1, cur_st.video.dt_euler, 1e-5,
                           "r_n fallback must preserve c0 + c1 == dt_euler");
            }
        }
        CHECK(fallback_count >= 2, "Expected at least 2 r_n > max_step_ratio_3m fallback steps");

        // Analytic ODE accuracy: UniPC-3M beats Euler cleanly on exp(0.8 * sigma) & sin(2.5 * sigma)
        auto run_ode = [&](bool use_3m, bool use_v2) -> double {
            H3UniPcScheduleConfig scfg{};
            scfg.steps = 12;
            scfg.denoise = 1.0f;
            scfg.shift_v = 12.0f;
            scfg.shift_a = 3.0f;
            scfg.lock_audio = true;
            scfg.use_curvature_grid_v2 = use_v2;
            scfg.enable_unipc_3m = use_3m;
            scfg.max_order = use_3m ? 3 : 1;
            H3UniPcSchedule s{};
            if (!build_unipc_schedule(scfg, s, &err)) return 1e9;
            float x = static_cast<float>(std::exp(0.8 * 1.0));
            float vp1 = 0.0f, vp2 = 0.0f;
            for (const auto& st : s.steps) {
                const float vc = static_cast<float>(0.8 * std::exp(0.8 * static_cast<double>(st.sigma_v)));
                unipc_step_host(&x, &vc, &vp1, &vp2, 1, st.video, nullptr, true);
            }
            return std::fabs(static_cast<double>(x) - 1.0);
        };
        const double err_euler_lin = run_ode(false, false);
        const double err_euler_v2 = run_ode(false, true);
        const double err_3m_v2 = run_ode(true, true);
        CHECK(err_3m_v2 < err_euler_v2 * 0.25, "UniPC-3M must beat Euler on Curvature-Grid 2.0");
        CHECK(err_3m_v2 < err_euler_lin * 0.10, "UniPC-3M + Curvature-Grid 2.0 must vastly beat linear Euler");

        // Bit-compatibility: enable_unipc_3m == false && !use_curvature_grid_v2 matches bh2+ identically
        H3UniPcScheduleConfig cfg_bh2_a{};
        cfg_bh2_a.steps = 14;
        cfg_bh2_a.denoise = 1.0f;
        cfg_bh2_a.shift_v = 12.0f;
        cfg_bh2_a.shift_a = 3.0f;
        cfg_bh2_a.max_order = 2;
        cfg_bh2_a.enable_unipc_3m = false;
        cfg_bh2_a.use_curvature_grid_v2 = false;
        H3UniPcScheduleConfig cfg_bh2_b = cfg_bh2_a;
        cfg_bh2_b.max_order = 3; // Still bh2+ when enable_unipc_3m == false
        H3UniPcSchedule sa{}, sb{};
        CHECK(build_unipc_schedule(cfg_bh2_a, sa, &err) && build_unipc_schedule(cfg_bh2_b, sb, &err),
              "bh2+ compatibility schedule build failed");
        for (size_t n = 0; n < sa.steps.size(); ++n) {
            CHECK(sa.steps[n].video.c0 == sb.steps[n].video.c0 &&
                  sa.steps[n].video.c1 == sb.steps[n].video.c1 &&
                  sa.steps[n].video.c2 == sb.steps[n].video.c2 &&
                  sa.steps[n].video.order == sb.steps[n].video.order,
                  "enable_unipc_3m==false must remain 100% bit-compatible with UniPC-bh2+");
        }
    }

    // 7c. U-shaped Layer-Adaptive Spark Top-K (Red-team Veto #22: forbids tail < 0.16)
    {
        std::vector<uint8_t> omask(50, 0u);
        omask[20] = 1u;
        omask[31] = 1u;
        const auto prof = build_u_shaped_layer_spark_topk(50, 0.20f, false, 0.36f, omask);
        CHECK(prof.size() == 50u, "build_u_shaped_layer_spark_topk(50) size != 50");
        CHECK(prof[0] >= 0.36f - 1e-6f && prof[49] >= 0.36f - 1e-6f, "L00 and L49 must be >= 0.36");
        CHECK(prof[20] >= 0.36f - 1e-6f && prof[31] >= 0.36f - 1e-6f, "outlier_mask layers must be >= 0.36");
        for (int32_t l = 0; l < 50; ++l) {
            CHECK(prof[static_cast<size_t>(l)] >= 0.05f && prof[static_cast<size_t>(l)] <= 1.0f,
                  "U-shaped topk out of [0.05, 1.0]");
        }
        for (int32_t l = 1; l <= 9; ++l) {
            CHECK(prof[static_cast<size_t>(l)] >= 0.17f - 1e-6f, "shallow L01..09 must be >= 0.17");
        }
        for (int32_t l = 38; l <= 48; ++l) {
            CHECK(prof[static_cast<size_t>(l)] >= 0.17f - 1e-6f, "tail L38..48 must be >= 0.17 (Veto #22)");
        }
        CHECK(prof[48] >= 0.18f - 1e-6f, "tail L48 must smoothly ascend to >= 0.18");
        for (int32_t l = 10; l <= 37; ++l) {
            CHECK(prof[static_cast<size_t>(l)] >= 0.12f - 1e-6f, "mid L10..37 must be >= 0.12");
        }

        // Action / CN mode: even with low base_topk & low outlier_topk, all-layer mean must be >= 0.150
        const auto prof_act = build_u_shaped_layer_spark_topk(50, 0.12f, true, 0.18f);
        CHECK(prof_act.size() == 50u, "action U-shaped topk size != 50");
        double mean_act = 0.0;
        for (int32_t l = 0; l < 50; ++l) {
            const float v = prof_act[static_cast<size_t>(l)];
            CHECK(v >= 0.05f && v <= 1.0f, "action topk out of [0.05, 1.0]");
            if (l >= 38 && l <= 48) {
                CHECK(v >= 0.16f - 1e-6f, "action tail layer violated Veto #22 (< 0.16)");
            }
            mean_act += static_cast<double>(v);
        }
        mean_act /= 50.0;
        CHECK(mean_act >= 0.150 - 1e-6, "action/CN U-shaped layer topk mean must be >= 0.150");
    }

    std::printf("[PASS] Test 7: v0.6.0 Wave 3 Curvature-Grid 2.0, Dual-Clock UniPC-3M & U-shaped Layer-Adaptive Top-K\n");
    return true;
}

} // namespace

int main() {
    std::printf("=== r9700-h3-engine v0.4.2 Gate 2 CPU Verification ===\n");
    if (!test_cube_permutation_bijection_and_phase_alignment()) return 1;
    if (!test_segment_order_decoupling_and_full_seq_perm()) return 1;
    if (!test_abm32_redteam_guardrails()) return 1;
    if (!test_5batch_forward_compaction_non_overlap()) return 1;
    if (!test_cube_keep_v042_defaults_and_override()) return 1;
    if (!test_v050_sampler_unipc_curvature_and_lora_compat()) return 1;
    if (!test_v060_wave3_unipc3m_curvature_v2_and_u_topk()) return 1;
    std::printf("ALL v0.6.0 WAVE 3 CPU GATE 2 TESTS PASSED!\n");
    return 0;
}

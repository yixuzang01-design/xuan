#include "codecs/qwen3vl/h3_ref_image_packer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace r9700::codecs::qwen3vl {

namespace {

struct AxisTap {
    int32_t begin = 0;
    int32_t count = 0;
    size_t weight_offset = 0;
};

struct AxisFilterPlan {
    std::vector<AxisTap> taps;
    std::vector<float> weights;
};

// Build exact 1D filter plan:
//   - dst == src: identity
//   - dst <  src: exact Area / Box downsample
//   - dst >  src: align_corners=False Bilinear upsample
AxisFilterPlan build_axis_filter_plan(int32_t src_len, int32_t dst_len) {
    AxisFilterPlan plan;
    plan.taps.resize(static_cast<size_t>(dst_len));

    if (dst_len == src_len) {
        plan.weights.assign(static_cast<size_t>(dst_len), 1.0f);
        for (int32_t o = 0; o < dst_len; ++o) {
            plan.taps[static_cast<size_t>(o)] = AxisTap{o, 1, static_cast<size_t>(o)};
        }
        return plan;
    }

    if (dst_len < src_len) {
        // Exact Area downsample over [o * scale, (o + 1) * scale].
        const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
        plan.weights.reserve(static_cast<size_t>(src_len) + static_cast<size_t>(dst_len) * 2u);
        for (int32_t o = 0; o < dst_len; ++o) {
            const double s0 = static_cast<double>(o) * scale;
            const double s1 = static_cast<double>(o + 1) * scale;
            const int32_t i_start = std::clamp(static_cast<int32_t>(std::floor(s0)), 0, src_len - 1);
            const int32_t i_end = std::clamp(static_cast<int32_t>(std::ceil(s1)) - 1, i_start, src_len - 1);
            const size_t w_off = plan.weights.size();
            double w_sum = 0.0;
            for (int32_t i = i_start; i <= i_end; ++i) {
                const double lo = std::max(s0, static_cast<double>(i));
                const double hi = std::min(s1, static_cast<double>(i + 1));
                const double w = std::max(0.0, hi - lo);
                plan.weights.push_back(static_cast<float>(w));
                w_sum += w;
            }
            const int32_t cnt = i_end - i_start + 1;
            if (w_sum > 0.0) {
                const float inv_sum = static_cast<float>(1.0 / w_sum);
                for (int32_t k = 0; k < cnt; ++k) {
                    plan.weights[w_off + static_cast<size_t>(k)] *= inv_sum;
                }
            } else {
                plan.weights[w_off] = 1.0f;
            }
            plan.taps[static_cast<size_t>(o)] = AxisTap{i_start, cnt, w_off};
        }
        return plan;
    }

    // Bilinear upsample (align_corners = false).
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    plan.weights.reserve(static_cast<size_t>(dst_len) * 2u);
    for (int32_t o = 0; o < dst_len; ++o) {
        double coord = (static_cast<double>(o) + 0.5) * scale - 0.5;
        coord = std::clamp(coord, 0.0, static_cast<double>(src_len - 1));
        const int32_t i0 = static_cast<int32_t>(std::floor(coord));
        const int32_t i1 = std::min(i0 + 1, src_len - 1);
        const size_t w_off = plan.weights.size();
        if (i0 == i1) {
            plan.weights.push_back(1.0f);
            plan.taps[static_cast<size_t>(o)] = AxisTap{i0, 1, w_off};
        } else {
            const float w1 = static_cast<float>(coord - static_cast<double>(i0));
            const float w0 = 1.0f - w1;
            plan.weights.push_back(w0);
            plan.weights.push_back(w1);
            plan.taps[static_cast<size_t>(o)] = AxisTap{i0, 2, w_off};
        }
    }
    return plan;
}

QwenVisionPatchOutput patchify_single_image_chw(
    const std::vector<float>& norm_chw,
    int32_t h_bar,
    int32_t w_bar,
    int32_t patch_size,
    int32_t temporal_patch_size,
    int32_t merge_size,
    bool build_flatten_patches)
{
    QwenVisionPatchOutput out;
    out.resized_h = h_bar;
    out.resized_w = w_bar;
    out.grid_t = 1;
    out.grid_h = h_bar / patch_size;
    out.grid_w = w_bar / patch_size;
    out.merged_tokens = (out.grid_t * out.grid_h * out.grid_w) / (merge_size * merge_size);

    if (!build_flatten_patches) {
        return out;
    }

    const int32_t gh_m = out.grid_h / merge_size;
    const int32_t gw_m = out.grid_w / merge_size;
    const size_t patch_dim = 3u * static_cast<size_t>(temporal_patch_size) *
                             static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size);
    const size_t total_patches = static_cast<size_t>(out.grid_t) * out.grid_h * out.grid_w;
    out.flatten_patches.resize(total_patches * patch_dim);

    const size_t plane_stride = static_cast<size_t>(h_bar) * static_cast<size_t>(w_bar);
    size_t dst_idx = 0;
    // Exact Qwen2-VL / Qwen3-VL permute(0, 3, 6, 4, 7, 2, 1, 5, 8) layout.
    // Single image is repeated across temporal_patch_size frames.
    for (int32_t hb = 0; hb < gh_m; ++hb) {
        for (int32_t wb = 0; wb < gw_m; ++wb) {
            for (int32_t mh = 0; mh < merge_size; ++mh) {
                for (int32_t mw = 0; mw < merge_size; ++mw) {
                    for (int32_t c = 0; c < 3; ++c) {
                        const float* c_ptr = norm_chw.data() + static_cast<size_t>(c) * plane_stride;
                        for (int32_t tp = 0; tp < temporal_patch_size; ++tp) {
                            (void)tp;
                            for (int32_t ph = 0; ph < patch_size; ++ph) {
                                const int32_t y = (hb * merge_size + mh) * patch_size + ph;
                                const int32_t x0 = (wb * merge_size + mw) * patch_size;
                                const float* row = c_ptr + static_cast<size_t>(y) * static_cast<size_t>(w_bar) + x0;
                                std::memcpy(out.flatten_patches.data() + dst_idx,
                                            row,
                                            static_cast<size_t>(patch_size) * sizeof(float));
                                dst_idx += static_cast<size_t>(patch_size);
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

std::string build_vision_slot(int32_t num_image_pads) {
    static constexpr const char* kStart = "<|vision_start|>";
    static constexpr const char* kPad = "<|image_pad|>";
    static constexpr const char* kEnd = "<|vision_end|>";
    const int32_t n = std::max(1, num_image_pads);
    std::string s;
    s.reserve(16u + static_cast<size_t>(n) * 13u + 14u);
    s.append(kStart);
    for (int32_t i = 0; i < n; ++i) {
        s.append(kPad);
    }
    s.append(kEnd);
    return s;
}

} // namespace

bool resize_rgb24_hq(
    const uint8_t* src_rgb24,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    std::vector<float>& out_rgb_hwc_01)
{
    if (!src_rgb24 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0) {
        return false;
    }
    constexpr float kInv255 = 1.0f / 255.0f;
    out_rgb_hwc_01.resize(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u);

    if (src_h == dst_h && src_w == dst_w) {
        const size_t n = out_rgb_hwc_01.size();
        for (size_t i = 0; i < n; ++i) {
            out_rgb_hwc_01[i] = static_cast<float>(src_rgb24[i]) * kInv255;
        }
        return true;
    }

    const AxisFilterPlan x_plan = build_axis_filter_plan(src_w, dst_w);
    const AxisFilterPlan y_plan = build_axis_filter_plan(src_h, dst_h);

    // Horizontal pass: [src_h, src_w, 3] u8 -> [src_h, dst_w, 3] f32 in [0, 1].
    std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3u, 0.0f);
    for (int32_t sy = 0; sy < src_h; ++sy) {
        const uint8_t* src_row = src_rgb24 + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3u;
        float* tmp_row = tmp.data() + static_cast<size_t>(sy) * static_cast<size_t>(dst_w) * 3u;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            const AxisTap& tap = x_plan.taps[static_cast<size_t>(dx)];
            const float* w_ptr = x_plan.weights.data() + tap.weight_offset;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t k = 0; k < tap.count; ++k) {
                const float w = w_ptr[k];
                const uint8_t* p = src_row + static_cast<size_t>(tap.begin + k) * 3u;
                r += w * static_cast<float>(p[0]);
                g += w * static_cast<float>(p[1]);
                b += w * static_cast<float>(p[2]);
            }
            tmp_row[static_cast<size_t>(dx) * 3u + 0u] = r * kInv255;
            tmp_row[static_cast<size_t>(dx) * 3u + 1u] = g * kInv255;
            tmp_row[static_cast<size_t>(dx) * 3u + 2u] = b * kInv255;
        }
    }

    // Vertical pass: [src_h, dst_w, 3] f32 -> [dst_h, dst_w, 3] f32 in [0, 1].
    const size_t row_elems = static_cast<size_t>(dst_w) * 3u;
    for (int32_t dy = 0; dy < dst_h; ++dy) {
        const AxisTap& tap = y_plan.taps[static_cast<size_t>(dy)];
        const float* w_ptr = y_plan.weights.data() + tap.weight_offset;
        float* dst_row = out_rgb_hwc_01.data() + static_cast<size_t>(dy) * row_elems;
        std::fill(dst_row, dst_row + row_elems, 0.0f);
        for (int32_t k = 0; k < tap.count; ++k) {
            const float w = w_ptr[k];
            const float* tmp_row = tmp.data() + static_cast<size_t>(tap.begin + k) * row_elems;
            for (size_t i = 0; i < row_elems; ++i) {
                dst_row[i] += w * tmp_row[i];
            }
        }
        for (size_t i = 0; i < row_elems; ++i) {
            dst_row[i] = std::clamp(dst_row[i], 0.0f, 1.0f);
        }
    }
    return true;
}

bool resize_rgb24_hq_u8(
    const uint8_t* src_rgb24,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    std::vector<uint8_t>& out_rgb24)
{
    std::vector<float> f01;
    if (!resize_rgb24_hq(src_rgb24, src_h, src_w, dst_h, dst_w, f01)) {
        return false;
    }
    out_rgb24.resize(f01.size());
    for (size_t i = 0; i < f01.size(); ++i) {
        out_rgb24[i] = static_cast<uint8_t>(std::clamp(std::lround(f01[i] * 255.0f), 0L, 255L));
    }
    return true;
}

std::pair<int32_t, int32_t> compute_qwen_aligned_dims(
    int32_t src_h,
    int32_t src_w,
    int32_t max_equiv_side,
    int32_t patch_grid)
{
    const int64_t g = (patch_grid > 0) ? static_cast<int64_t>(patch_grid) : 32LL;
    const int64_t max_side = std::max<int64_t>(g, max_equiv_side);
    const int64_t max_pixels = max_side * max_side;
    const int64_t sh = std::max<int64_t>(1, src_h);
    const int64_t sw = std::max<int64_t>(1, src_w);

    auto round_grid = [g](double v) -> int64_t {
        const int64_t q = std::max<int64_t>(1, static_cast<int64_t>(std::llround(v / static_cast<double>(g))));
        return q * g;
    };

    int64_t h_bar = round_grid(static_cast<double>(sh));
    int64_t w_bar = round_grid(static_cast<double>(sw));

    if (h_bar * w_bar > max_pixels) {
        const double scale = std::sqrt(static_cast<double>(max_pixels) /
                                       (static_cast<double>(sh) * static_cast<double>(sw)));
        h_bar = std::max<int64_t>(g, static_cast<int64_t>(std::floor(static_cast<double>(sh) * scale / static_cast<double>(g))) * g);
        w_bar = std::max<int64_t>(g, static_cast<int64_t>(std::floor(static_cast<double>(sw) * scale / static_cast<double>(g))) * g);
    }

    // Unconditional area cap safety for extreme aspect ratios where one side clamped to g.
    while (h_bar * w_bar > max_pixels && (h_bar > g || w_bar > g)) {
        if (h_bar >= w_bar && h_bar > g) {
            h_bar -= g;
        } else if (w_bar > g) {
            w_bar -= g;
        } else {
            break;
        }
    }

    return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

std::pair<int32_t, int32_t> compute_vae_aligned_dims(
    int32_t src_h,
    int32_t src_w,
    int32_t align,
    int32_t max_short_side)
{
    const int64_t a = std::max<int64_t>(1, align);
    const int64_t max_short = std::max<int64_t>(a, (static_cast<int64_t>(max_short_side) / a) * a);
    const double sh = static_cast<double>(std::max(1, src_h));
    const double sw = static_cast<double>(std::max(1, src_w));

    double scale = 1.0;
    const double short_side = std::min(sh, sw);
    if (short_side > static_cast<double>(max_short)) {
        scale = static_cast<double>(max_short) / short_side;
    }

    auto align_round = [a](double v) -> int64_t {
        const int64_t q = std::max<int64_t>(1, static_cast<int64_t>(std::llround(v / static_cast<double>(a))));
        return q * a;
    };

    int64_t vh = align_round(sh * scale);
    int64_t vw = align_round(sw * scale);

    if (std::min(vh, vw) > max_short) {
        const double fix_scale = static_cast<double>(max_short) / static_cast<double>(std::min(sh, sw));
        vh = std::max<int64_t>(a, static_cast<int64_t>(std::floor(sh * fix_scale / static_cast<double>(a))) * a);
        vw = std::max<int64_t>(a, static_cast<int64_t>(std::floor(sw * fix_scale / static_cast<double>(a))) * a);
    }

    return {static_cast<int32_t>(vh), static_cast<int32_t>(vw)};
}

void H3RefImagePacker::bind_prompt_picture_slots(
    const std::string& user_prompt,
    const std::vector<PackedQwenVisionRef>& qwen_refs,
    std::string& out_compact_prompt,
    std::string& out_expanded_prompt,
    std::vector<RefPromptSlotBinding>& out_bindings)
{
    out_compact_prompt.clear();
    out_expanded_prompt.clear();
    out_bindings.clear();

    if (qwen_refs.empty()) {
        out_compact_prompt = user_prompt;
        out_expanded_prompt = user_prompt;
        return;
    }

    struct InlineInsert {
        size_t insert_pos = 0;
        int32_t ref_index = 0;
    };

    std::vector<int32_t> prepended_indices;
    std::vector<InlineInsert> inline_inserts;
    prepended_indices.reserve(qwen_refs.size());
    inline_inserts.reserve(qwen_refs.size());

    for (size_t i = 0; i < qwen_refs.size(); ++i) {
        const int32_t ord = qwen_refs[i].ordinal;
        const std::string tag = "<Picture " + std::to_string(ord) + ">";
        const size_t pos = user_prompt.find(tag);
        if (pos == std::string::npos) {
            prepended_indices.push_back(static_cast<int32_t>(i));
        } else {
            size_t ins = pos + tag.size();
            // If user wrote "<Picture k>: " or "<Picture k>:", attach vision slot right after the delimiter.
            if (ins < user_prompt.size() && user_prompt[ins] == ':') {
                ++ins;
                if (ins < user_prompt.size() && user_prompt[ins] == ' ') {
                    ++ins;
                }
            }
            inline_inserts.push_back(InlineInsert{ins, static_cast<int32_t>(i)});
        }
    }

    // Sort inline insertions by ascending prompt byte position (stable by ref_index).
    std::sort(inline_inserts.begin(), inline_inserts.end(),
              [](const InlineInsert& a, const InlineInsert& b) {
                  if (a.insert_pos != b.insert_pos) return a.insert_pos < b.insert_pos;
                  return a.ref_index < b.ref_index;
              });

    // 1. Prepend any unreferenced <Picture k> slots in input order.
    for (int32_t ref_idx : prepended_indices) {
        const auto& r = qwen_refs[static_cast<size_t>(ref_idx)];
        const std::string label = "<Picture " + std::to_string(r.ordinal) + ">: ";
        const std::string compact_slot = build_vision_slot(1);
        const std::string expanded_slot = build_vision_slot(r.merged_tokens);

        out_compact_prompt.append(label);
        out_compact_prompt.append(compact_slot);

        out_expanded_prompt.append(label);
        const size_t slot_off = out_expanded_prompt.size();
        out_expanded_prompt.append(expanded_slot);

        RefPromptSlotBinding b{};
        b.ordinal = r.ordinal;
        b.ref_index = ref_idx;
        b.explicit_in_prompt = false;
        b.merged_tokens = r.merged_tokens;
        b.grid_thw = {r.grid_t, r.grid_h, r.grid_w};
        b.expanded_slot_byte_offset = slot_off;
        b.expanded_slot_byte_length = expanded_slot.size();
        out_bindings.push_back(b);
    }

    // 2. Splice explicit inline <Picture k> vision slots into user_prompt.
    size_t cursor = 0;
    for (const auto& ins : inline_inserts) {
        if (ins.insert_pos > cursor) {
            const size_t len = ins.insert_pos - cursor;
            out_compact_prompt.append(user_prompt, cursor, len);
            out_expanded_prompt.append(user_prompt, cursor, len);
            cursor = ins.insert_pos;
        }
        const auto& r = qwen_refs[static_cast<size_t>(ins.ref_index)];
        const std::string compact_slot = build_vision_slot(1);
        const std::string expanded_slot = build_vision_slot(r.merged_tokens);

        out_compact_prompt.append(compact_slot);

        const size_t slot_off = out_expanded_prompt.size();
        out_expanded_prompt.append(expanded_slot);

        RefPromptSlotBinding b{};
        b.ordinal = r.ordinal;
        b.ref_index = ins.ref_index;
        b.explicit_in_prompt = true;
        b.merged_tokens = r.merged_tokens;
        b.grid_thw = {r.grid_t, r.grid_h, r.grid_w};
        b.expanded_slot_byte_offset = slot_off;
        b.expanded_slot_byte_length = expanded_slot.size();
        out_bindings.push_back(b);
    }

    if (cursor < user_prompt.size()) {
        out_compact_prompt.append(user_prompt, cursor, user_prompt.size() - cursor);
        out_expanded_prompt.append(user_prompt, cursor, user_prompt.size() - cursor);
    }
}

bool H3RefImagePacker::pack(
    const std::string& user_prompt,
    const std::vector<H3RefImageRawInput>& refs,
    PackedRefImages& out,
    const H3RefPackOptions& options,
    std::string* err)
{
    out = PackedRefImages{};
    if (static_cast<int32_t>(refs.size()) > r9700::models::h3::H3ImageRequest::kMaxRefImages) {
        if (err) {
            *err = "H3RefImagePacker accepts at most 3 reference images (got " +
                   std::to_string(refs.size()) + ").";
        }
        return false;
    }

    out.qwen_refs.reserve(refs.size());
    out.vae_refs.reserve(refs.size());

    for (size_t i = 0; i < refs.size(); ++i) {
        const auto& item = refs[i];
        if (!item.rgb24_hwc || item.height <= 0 || item.width <= 0) {
            if (err) {
                *err = "Invalid RGB24 reference image at index " + std::to_string(i);
            }
            return false;
        }

        const int32_t ordinal = (item.spec.ordinal >= 1 && item.spec.ordinal <= 3)
            ? item.spec.ordinal
            : static_cast<int32_t>(i + 1);
        const int32_t qwen_grid = (item.spec.qwen_patch_grid > 0) ? item.spec.qwen_patch_grid : 32;
        const int32_t max_qwen_side = std::max(qwen_grid, (item.spec.max_qwen_equiv_side > 0) ? item.spec.max_qwen_equiv_side : 1024);
        const int32_t vae_align = (item.spec.vae_canvas_align > 0) ? item.spec.vae_canvas_align : 32;
        const int32_t temporal_ps = std::max(1, options.temporal_patch_size);
        int32_t merge_sz = (options.spatial_merge_size > 0) ? options.spatial_merge_size : 2;
        if (qwen_grid % merge_sz != 0) {
            merge_sz = 1;
        }
        const int32_t patch_sz = qwen_grid / merge_sz;

        // Branch 1: Qwen3-VL semantic vision branch.
        PackedQwenVisionRef qref{};
        qref.ordinal = ordinal;
        qref.orig_h = item.height;
        qref.orig_w = item.width;
        qref.qwen_patch_grid = qwen_grid;
        qref.patch_size = patch_sz;
        qref.spatial_merge_size = merge_sz;
        qref.temporal_patch_size = temporal_ps;

        const auto [qh, qw] = compute_qwen_aligned_dims(item.height, item.width, max_qwen_side, qwen_grid);
        qref.resized_h = qh;
        qref.resized_w = qw;
        qref.grid_t = 1;
        qref.grid_h = qh / patch_sz;
        qref.grid_w = qw / patch_sz;
        qref.merged_grid_h = qh / qwen_grid;
        qref.merged_grid_w = qw / qwen_grid;
        qref.merged_tokens = qref.grid_t * qref.merged_grid_h * qref.merged_grid_w;

        if (!resize_rgb24_hq(item.rgb24_hwc, item.height, item.width, qh, qw, qref.rgb_hwc_01)) {
            if (err) *err = "Failed resizing reference image for Qwen3-VL branch.";
            return false;
        }

        // Pack normalized CHW [-1, 1] via (v - 0.5) / 0.5 for Qwen3-VL patchify.
        const size_t qhw = static_cast<size_t>(qh) * static_cast<size_t>(qw);
        qref.norm_chw.resize(3u * qhw);
        for (size_t p = 0; p < qhw; ++p) {
            qref.norm_chw[0u * qhw + p] = (qref.rgb_hwc_01[p * 3u + 0u] - 0.5f) * 2.0f;
            qref.norm_chw[1u * qhw + p] = (qref.rgb_hwc_01[p * 3u + 1u] - 0.5f) * 2.0f;
            qref.norm_chw[2u * qhw + p] = (qref.rgb_hwc_01[p * 3u + 2u] - 0.5f) * 2.0f;
        }

        qref.patch_output = patchify_single_image_chw(
            qref.norm_chw, qh, qw, patch_sz, temporal_ps, merge_sz, options.build_flatten_patches);

        out.total_merged_vision_tokens += qref.merged_tokens;
        out.qwen_refs.push_back(std::move(qref));

        // Branch 2: Image VAE latent branch (32px aligned, short side <= max_vae_short_side).
        PackedVaeLatentRef vref{};
        vref.ordinal = ordinal;
        vref.orig_h = item.height;
        vref.orig_w = item.width;
        vref.align = vae_align;
        vref.in_zero_one = options.vae_output_zero_one;

        const auto [vh, vw] = compute_vae_aligned_dims(
            item.height, item.width, vae_align, options.max_vae_short_side);
        vref.vae_h = vh;
        vref.vae_w = vw;

        std::vector<float> vae_hwc_01;
        if (!resize_rgb24_hq(item.rgb24_hwc, item.height, item.width, vh, vw, vae_hwc_01)) {
            if (err) *err = "Failed resizing reference image for Image VAE branch.";
            return false;
        }

        const size_t vhw = static_cast<size_t>(vh) * static_cast<size_t>(vw);
        vref.image_chw.resize(3u * vhw);
        if (options.vae_output_zero_one) {
            for (size_t p = 0; p < vhw; ++p) {
                vref.image_chw[0u * vhw + p] = vae_hwc_01[p * 3u + 0u];
                vref.image_chw[1u * vhw + p] = vae_hwc_01[p * 3u + 1u];
                vref.image_chw[2u * vhw + p] = vae_hwc_01[p * 3u + 2u];
            }
        } else {
            for (size_t p = 0; p < vhw; ++p) {
                vref.image_chw[0u * vhw + p] = vae_hwc_01[p * 3u + 0u] * 2.0f - 1.0f;
                vref.image_chw[1u * vhw + p] = vae_hwc_01[p * 3u + 1u] * 2.0f - 1.0f;
                vref.image_chw[2u * vhw + p] = vae_hwc_01[p * 3u + 2u] * 2.0f - 1.0f;
            }
        }
        out.vae_refs.push_back(std::move(vref));
    }

    bind_prompt_picture_slots(
        user_prompt,
        out.qwen_refs,
        out.bound_prompt_compact,
        out.bound_prompt_expanded,
        out.bindings);
    return true;
}

} // namespace r9700::codecs::qwen3vl

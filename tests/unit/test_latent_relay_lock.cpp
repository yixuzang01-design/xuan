#include "models/h3/h3_latent_relay.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace r9700::models::h3;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                         \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond ")\n";  \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                                           \
    do {                                                                                          \
        const auto _va = (a);                                                                     \
        const auto _vb = (b);                                                                     \
        if (!(_va == _vb)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_EQ(" #a ", " #b     \
                      << ") got " << _va << " vs " << _vb << "\n";                                \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                    \
    do {                                                                                          \
        const double _va = static_cast<double>(a);                                                \
        const double _vb = static_cast<double>(b);                                                \
        if (std::fabs(_va - _vb) > static_cast<double>(tol)) {                                    \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR(" #a ", " #b   \
                      << ") got " << _va << " vs " << _vb << " (tol=" << (tol) << ")\n";          \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while (0)

bool flip_bit_at(const std::string& path, uint64_t offset, uint8_t mask = 0x01u) {
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0;
    bool ok = (::pread(fd, &b, 1, static_cast<off_t>(offset)) == 1);
    if (ok) {
        b ^= mask;
        ok = (::pwrite(fd, &b, 1, static_cast<off_t>(offset)) == 1);
    }
    ::close(fd);
    return ok;
}

uint16_t test_f32_to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

bool write_legacy_safetensors(
    const std::string& path,
    const std::string& vid_key,
    const std::string& vid_dtype_str,
    const std::vector<int64_t>& vid_shape,
    const std::vector<uint8_t>& vid_bytes,
    const std::string& aud_key,
    const std::string& aud_dtype_str,
    const std::vector<int64_t>& aud_shape,
    const std::vector<uint8_t>& aud_bytes,
    const std::string& extra_meta_json)
{
    auto fmt_shape = [](const std::vector<int64_t>& sh) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < sh.size(); ++i) {
            if (i > 0) os << ",";
            os << sh[i];
        }
        os << "]";
        return os.str();
    };

    const uint64_t v_begin = 0;
    const uint64_t v_end = vid_bytes.size();
    const uint64_t a_begin = v_end;
    const uint64_t a_end = a_begin + aud_bytes.size();

    std::ostringstream hdr;
    hdr << "{";
    if (!extra_meta_json.empty()) {
        hdr << "\"__metadata__\":" << extra_meta_json << ",";
    }
    hdr << "\"" << vid_key << "\":{\"dtype\":\"" << vid_dtype_str << "\",\"shape\":"
        << fmt_shape(vid_shape) << ",\"data_offsets\":[" << v_begin << "," << v_end << "]}";
    if (!aud_key.empty() && !aud_bytes.empty()) {
        hdr << ",\"" << aud_key << "\":{\"dtype\":\"" << aud_dtype_str << "\",\"shape\":"
            << fmt_shape(aud_shape) << ",\"data_offsets\":[" << a_begin << "," << a_end << "]}";
    }
    hdr << "}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = hstr.size();

    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return false;
    bool ok = true;
    uint64_t off = 0;
    ok &= (::pwrite(fd, &hlen, 8, static_cast<off_t>(off)) == 8); off += 8;
    ok &= (::pwrite(fd, hstr.data(), hstr.size(), static_cast<off_t>(off)) == static_cast<ssize_t>(hstr.size())); off += hstr.size();
    ok &= (::pwrite(fd, vid_bytes.data(), vid_bytes.size(), static_cast<off_t>(off)) == static_cast<ssize_t>(vid_bytes.size())); off += vid_bytes.size();
    if (!aud_key.empty() && !aud_bytes.empty()) {
        ok &= (::pwrite(fd, aud_bytes.data(), aud_bytes.size(), static_cast<off_t>(off)) == static_cast<ssize_t>(aud_bytes.size()));
    }
    ::close(fd);
    return ok;
}

void test_v2_container_io_and_crc(const fs::path& tmp_dir) {
    std::cout << "[TEST] v2 container streaming I/O, SHA-256, CRC32C tamper & slicing...\n";
    // Exact MiniMax-H3 {1,4,4,4,4} period-5 temporal grid checks
    static_assert(relay_pixel_frames_h3(2) == 5, "vt=2 -> 5 px");
    static_assert(relay_pixel_frames_h3(7) == 22, "vt=7 -> 22 px");
    static_assert(relay_pixel_frames_h3(12) == 39, "vt=12 -> 39 px");
    static_assert(relay_pixel_frames_h3(22) == 73, "vt=22 -> 73 px");
    static_assert(relay_pixel_frames_h3(27) == 90, "vt=27 -> 90 px");
    static_assert(relay_pixel_frames_h3(37) == 124, "vt=37 -> 124 px");
    static_assert(relay_pixel_frames_h3(57) == 192, "vt=57 -> 192 px");
    static_assert(relay_audio_latents_for_video_span(7, 24, 40) == 37, "vt=7 -> 37 aud");
    static_assert(relay_audio_latents_for_video_span(12, 24, 40) == 65, "vt=12 -> 65 aud");
    static_assert(relay_audio_latents_for_video_span(22, 24, 40) == 122, "vt=22 -> 122 aud");
    static_assert(relay_audio_latents_for_video_span(27, 24, 40) == 150, "vt=27 -> 150 aud");
    static_assert(relay_audio_latents_for_video_span(37, 24, 40) == 207, "vt=37 -> 207 aud");
    static_assert(relay_audio_latents_for_video_span(57, 24, 40) == 320, "vt=57 -> 320 aud");

    const std::array<int32_t, 4> vsh = {24, 12, 4, 6}; // 12 latents => 39 px frames, 65 audio latents
    const std::array<int32_t, 3> ash = {32, 2, 65};
    const size_t v_numel = 24u * 12u * 4u * 6u;
    const size_t a_numel = 32u * 2u * 65u;

    std::vector<float> vid(v_numel);
    for (size_t i = 0; i < v_numel; ++i) {
        vid[i] = std::sin(static_cast<float>(i) * 0.013f) * 2.5f;
    }
    std::vector<float> aud(a_numel);
    for (size_t i = 0; i < a_numel; ++i) {
        aud[i] = std::cos(static_cast<float>(i) * 0.017f) * 1.25f;
    }

    H3LatentV2Metadata meta{};
    meta.fps = 24;
    meta.aud_hz = 40;
    meta.pixel_frames = relay_pixel_frames_h3(vsh[1]);
    meta.overlap_k_lat = 0;
    meta.overlap_aud_lat = 0;
    meta.segment_index = 0;
    meta.sigma_floor = 0.042f;
    meta.rope_mode = LatentRopeMode::SEGMENT_LOCAL;
    meta.parent_sha256 = "";
    meta.prompt_hash = "deadbeef01234567";
    meta.seed = 424242;
    meta.stage = "base";

    const std::string p_bf16 = (tmp_dir / "seg0_bf16.latent").string();
    std::string err;
    EXPECT_TRUE(write_latent_container_v2(
        p_bf16, vid.data(), vsh, aud.data(), ash, meta,
        LatentPayloadDType::BF16, LatentPayloadDType::F32, &err));
    EXPECT_TRUE(err.empty());

    // Streaming SHA-256
    const std::string sha1 = compute_file_sha256_streaming(p_bf16, &err);
    const std::string sha2 = compute_file_sha256_streaming(p_bf16, &err);
    EXPECT_EQ(sha1.size(), 64u);
    EXPECT_EQ(sha1, sha2);

    // Probe & verify 64B alignment and metadata
    H3LatentSegmentInfo info{};
    EXPECT_TRUE(probe_latent_segment(p_bf16, info, &err));
    EXPECT_FALSE(info.is_legacy_safetensors);
    EXPECT_EQ(std::memcmp(info.header.magic, kLatentContainerV2Magic, 8), 0);
    EXPECT_EQ(info.header.version, 2u);
    EXPECT_EQ(info.header.vid_c, 24);
    EXPECT_EQ(info.header.vid_t, 12);
    EXPECT_EQ(info.header.vid_h, 4);
    EXPECT_EQ(info.header.vid_w, 6);
    EXPECT_EQ(info.header.aud_c, 32);
    EXPECT_EQ(info.header.aud_stereo_ch, 2);
    EXPECT_EQ(info.header.aud_t, 65);
    EXPECT_EQ(info.header.pixel_frames, 39);
    EXPECT_EQ(info.header.video_data_offset % 64u, 0u);
    EXPECT_EQ(info.header.audio_data_offset % 64u, 0u);
    EXPECT_EQ(info.meta.seed, 424242);
    EXPECT_EQ(info.meta.prompt_hash, "deadbeef01234567");
    EXPECT_EQ(info.meta.stage, "base");
    EXPECT_NEAR(info.meta.sigma_floor, 0.042f, 1e-6f);

    // Full streaming readback (BF16 video, F32 audio)
    std::vector<float> vid_rd, aud_rd;
    H3LatentSegmentInfo rd_info{};
    EXPECT_TRUE(read_latent_segment_streaming(p_bf16, vid_rd, aud_rd, rd_info, &err));
    EXPECT_EQ(vid_rd.size(), v_numel);
    EXPECT_EQ(aud_rd.size(), a_numel);
    for (size_t i = 0; i < v_numel; ++i) {
        EXPECT_NEAR(vid_rd[i], vid[i], 0.025f);
    }
    for (size_t i = 0; i < a_numel; ++i) {
        EXPECT_EQ(aud_rd[i], aud[i]);
    }

    // F16 + F16 round-trip with parent_sha256 chaining
    H3LatentV2Metadata meta1 = meta;
    meta1.segment_index = 1;
    meta1.overlap_k_lat = 7;
    meta1.overlap_aud_lat = 37;
    meta1.parent_sha256 = sha1;
    const std::string p_f16 = (tmp_dir / "seg1_f16.latent").string();
    EXPECT_TRUE(write_latent_container_v2(
        p_f16, vid.data(), vsh, aud.data(), ash, meta1,
        LatentPayloadDType::F16, LatentPayloadDType::F16, &err));
    std::vector<float> vid_f16, aud_f16;
    H3LatentSegmentInfo info_f16{};
    EXPECT_TRUE(read_latent_segment_streaming(p_f16, vid_f16, aud_f16, info_f16, &err));
    EXPECT_EQ(info_f16.meta.parent_sha256, sha1);
    EXPECT_EQ(info_f16.meta.overlap_k_lat, 7);
    EXPECT_EQ(info_f16.meta.overlap_aud_lat, 37);
    for (size_t i = 0; i < v_numel; ++i) {
        EXPECT_NEAR(vid_f16[i], vid[i], 0.005f);
    }
    for (size_t i = 0; i < a_numel; ++i) {
        EXPECT_NEAR(aud_f16[i], aud[i], 0.003f);
    }

    // F32 lossless exact write & streaming slice tests (:tail, :head, :at=3)
    const std::string p_f32 = (tmp_dir / "seg_f32.latent").string();
    EXPECT_TRUE(write_latent_container_v2(
        p_f32, vid.data(), vsh, aud.data(), ash, meta,
        LatentPayloadDType::F32, LatentPayloadDType::F32, &err));

    auto check_slice = [&](const std::string& raw, int32_t exp_t_start, int32_t exp_k, int32_t exp_a_start, int32_t exp_ka) {
        ExtendSliceSpec sp{};
        std::string serr;
        EXPECT_TRUE(parse_extend_slice_spec(raw, sp, &serr));
        std::vector<float> sv, sa;
        std::array<int32_t, 4> svsh{};
        std::array<int32_t, 3> sash{};
        H3LatentSegmentInfo sinfo{};
        EXPECT_TRUE(read_latent_slice_streaming(sp.path, sp, sv, svsh, sa, sash, sinfo, &serr));
        EXPECT_EQ(svsh[1], exp_k);
        EXPECT_EQ(sash[2], exp_ka);
        const size_t spat = 4u * 6u;
        for (int32_t c = 0; c < 24; ++c) {
            for (int32_t t = 0; t < exp_k; ++t) {
                for (size_t s = 0; s < spat; ++s) {
                    const size_t src_idx = (static_cast<size_t>(c) * 12u + static_cast<size_t>(exp_t_start + t)) * spat + s;
                    const size_t dst_idx = (static_cast<size_t>(c) * static_cast<size_t>(exp_k) + static_cast<size_t>(t)) * spat + s;
                    EXPECT_EQ(sv[dst_idx], vid[src_idx]);
                }
            }
        }
        for (int32_t row = 0; row < 64; ++row) {
            for (int32_t t = 0; t < exp_ka; ++t) {
                EXPECT_EQ(sa[static_cast<size_t>(row * exp_ka + t)], aud[static_cast<size_t>(row * 65 + exp_a_start + t)]);
            }
        }
    };
    check_slice(p_f32 + ":7:tail", 5, 7, 28, 37);
    check_slice(p_f32 + ":2:head", 0, 2, 0, 8);
    check_slice(p_f32 + ":7:at=5", 5, 7, 28, 37);
    check_slice(p_f32 + ":2:at=5", 5, 2, 28, 8);

    // CRC32C tamper interception: flip 1 bit in metadata, video, and audio payloads
    auto check_tamper = [&](const std::string& label, uint64_t flip_off) {
        const std::string p_bad = (tmp_dir / ("tamper_" + label + ".latent")).string();
        fs::copy_file(p_f32, p_bad, fs::copy_options::overwrite_existing);
        EXPECT_TRUE(flip_bit_at(p_bad, flip_off, 0x04u));
        std::vector<float> bv, ba;
        H3LatentSegmentInfo binfo{};
        std::string berr;
        EXPECT_FALSE(read_latent_segment_streaming(p_bad, bv, ba, binfo, &berr));
        EXPECT_TRUE(berr.find("CRC32C") != std::string::npos);

        ExtendSliceSpec sp{};
        parse_extend_slice_spec(p_bad + ":7:tail", sp, nullptr);
        std::array<int32_t, 4> bvsh{};
        std::array<int32_t, 3> bash{};
        berr.clear();
        EXPECT_FALSE(read_latent_slice_streaming(p_bad, sp, bv, bvsh, ba, bash, binfo, &berr));
        EXPECT_TRUE(berr.find("CRC32C") != std::string::npos);
    };

    H3LatentSegmentInfo f32_info{};
    EXPECT_TRUE(probe_latent_segment(p_f32, f32_info, &err));
    check_tamper("meta", f32_info.header.meta_json_offset + 5);
    check_tamper("video", f32_info.header.video_data_offset + 128);
    check_tamper("audio", f32_info.header.audio_data_offset + 64);
}

void test_legacy_safetensors_compat(const fs::path& tmp_dir) {
    std::cout << "[TEST] legacy v0.5.0 .latent.safetensors backward compatibility...\n";
    const size_t v_numel = 24u * 12u * 2u * 3u;
    const size_t a_numel = 32u * 2u * 65u;
    std::vector<float> vf(v_numel), af(a_numel);
    for (size_t i = 0; i < v_numel; ++i) vf[i] = static_cast<float>(i % 97) * 0.05f - 2.0f;
    for (size_t i = 0; i < a_numel; ++i) af[i] = static_cast<float>(i % 53) * 0.03f - 0.8f;

    std::vector<uint8_t> vb(v_numel * 4), ab(a_numel * 4);
    std::memcpy(vb.data(), vf.data(), vb.size());
    std::memcpy(ab.data(), af.data(), ab.size());

    const std::string p_leg1 = (tmp_dir / "legacy_v050.latent.safetensors").string();
    EXPECT_TRUE(write_legacy_safetensors(
        p_leg1, "video_latent", "F32", {1, 24, 12, 2, 3}, vb,
        "audio_latent", "F32", {1, 32, 2, 65}, ab,
        "{\"fps\":\"24\",\"seed\":\"777\",\"stage\":\"b1\"}"));

    H3LatentSegmentInfo info{};
    std::string err;
    EXPECT_TRUE(probe_latent_segment(p_leg1, info, &err));
    EXPECT_TRUE(info.is_legacy_safetensors);
    EXPECT_EQ(info.header.vid_c, 24);
    EXPECT_EQ(info.header.vid_t, 12);
    EXPECT_EQ(info.header.vid_h, 2);
    EXPECT_EQ(info.header.vid_w, 3);
    EXPECT_EQ(info.header.aud_t, 65);
    EXPECT_EQ(info.header.pixel_frames, 39);
    EXPECT_EQ(info.meta.seed, 777);

    std::vector<float> vrd, ard;
    EXPECT_TRUE(read_latent_segment_streaming(p_leg1, vrd, ard, info, &err));
    EXPECT_EQ(vrd.size(), v_numel);
    EXPECT_EQ(ard.size(), a_numel);
    for (size_t i = 0; i < v_numel; ++i) EXPECT_EQ(vrd[i], vf[i]);
    for (size_t i = 0; i < a_numel; ++i) EXPECT_EQ(ard[i], af[i]);

    ExtendSliceSpec sp{};
    EXPECT_TRUE(parse_extend_slice_spec(p_leg1 + ":7:tail", sp, &err));
    std::vector<float> sv, sa;
    std::array<int32_t, 4> svsh{};
    std::array<int32_t, 3> sash{};
    EXPECT_TRUE(read_latent_slice_streaming(p_leg1, sp, sv, svsh, sa, sash, info, &err));
    EXPECT_EQ(svsh[1], 7);
    EXPECT_EQ(sash[2], 37);
    for (size_t s = 0; s < 6; ++s) {
        EXPECT_EQ(sv[s], vf[5 * 6 + s]);
    }
    EXPECT_EQ(sa[0], af[28]);

    std::vector<uint8_t> vb16(v_numel * 2);
    for (size_t i = 0; i < v_numel; ++i) {
        uint16_t h = test_f32_to_bf16(vf[i]);
        std::memcpy(vb16.data() + i * 2, &h, 2);
    }
    const std::string p_leg2 = (tmp_dir / "legacy_bf16.latent.safetensors").string();
    EXPECT_TRUE(write_legacy_safetensors(
        p_leg2, "video", "BF16", {24, 12, 2, 3}, vb16,
        "audio", "F32", {32, 2, 65}, ab, ""));
    std::vector<float> vrd2, ard2;
    EXPECT_TRUE(read_latent_segment_streaming(p_leg2, vrd2, ard2, info, &err));
    EXPECT_TRUE(info.is_legacy_safetensors);
    for (size_t i = 0; i < v_numel; ++i) EXPECT_NEAR(vrd2[i], vf[i], 0.02f);
}

void test_extend_syntax_and_compatibility() {
    std::cout << "[TEST] --extend syntax parsing, K_lat auto-alignment & compatibility guard...\n";
    ExtendSliceSpec sp{};
    std::string err;

    EXPECT_TRUE(parse_extend_slice_spec("seg1.latent", sp, &err));
    EXPECT_EQ(sp.path, "seg1.latent");
    EXPECT_EQ(sp.requested_k_lat, 7);
    EXPECT_EQ(sp.aligned_k_lat, 7);
    EXPECT_EQ(static_cast<int>(sp.anchor_mode), static_cast<int>(ExtendAnchorMode::Tail));
    EXPECT_FALSE(sp.was_auto_aligned);
    EXPECT_TRUE(sp.warning_msg.empty());

    EXPECT_TRUE(parse_extend_slice_spec("/data/run:2026:v1/seg1.latent:12:head", sp, &err));
    EXPECT_EQ(sp.path, "/data/run:2026:v1/seg1.latent");
    EXPECT_EQ(sp.aligned_k_lat, 12);
    EXPECT_EQ(static_cast<int>(sp.anchor_mode), static_cast<int>(ExtendAnchorMode::Head));
    EXPECT_FALSE(sp.was_auto_aligned);

    EXPECT_TRUE(parse_extend_slice_spec("C:\\proj\\seg1.latent:17:at=12", sp, &err));
    EXPECT_EQ(sp.path, "C:\\proj\\seg1.latent");
    EXPECT_EQ(sp.aligned_k_lat, 17);
    EXPECT_EQ(static_cast<int>(sp.anchor_mode), static_cast<int>(ExtendAnchorMode::AtIndex));
    EXPECT_EQ(sp.at_index, 12);
    EXPECT_FALSE(sp.was_auto_aligned);

    EXPECT_TRUE(parse_extend_slice_spec("seg0.latent:2:tail", sp, &err));
    EXPECT_EQ(sp.aligned_k_lat, 2);
    EXPECT_FALSE(sp.was_auto_aligned);

    EXPECT_TRUE(parse_extend_slice_spec("D:/clips/seg0.latent", sp, &err));
    EXPECT_EQ(sp.path, "D:/clips/seg0.latent");
    EXPECT_EQ(sp.aligned_k_lat, 7);

    // Non-phase-locked K_lat must snap upward to (K_lat - 2) % 5 == 0 ({2, 7, 12, 17, ...})
    const std::pair<int32_t, int32_t> cases[] = {{1, 2}, {3, 7}, {4, 7}, {5, 7}, {6, 7}, {8, 12}, {9, 12}, {10, 12}, {11, 12}, {13, 17}};
    for (auto [req_k, exp_k] : cases) {
        EXPECT_TRUE(parse_extend_slice_spec("seg.latent:" + std::to_string(req_k) + ":tail", sp, &err));
        EXPECT_EQ(sp.requested_k_lat, req_k);
        EXPECT_EQ(sp.aligned_k_lat, exp_k);
        EXPECT_TRUE(sp.was_auto_aligned);
        EXPECT_FALSE(sp.warning_msg.empty());
    }

    EXPECT_FALSE(parse_extend_slice_spec("", sp, &err));
    EXPECT_FALSE(parse_extend_slice_spec("seg.latent:tail:head", sp, &err));
    EXPECT_FALSE(parse_extend_slice_spec("seg.latent:at=-2", sp, &err));
    EXPECT_FALSE(parse_extend_slice_spec("seg.latent:at=xyz", sp, &err));
    EXPECT_FALSE(parse_extend_slice_spec("seg.latent:0:tail", sp, &err));
    EXPECT_FALSE(parse_extend_slice_spec(":7:tail", sp, &err));

    H3LatentSegmentInfo prev{};
    prev.path = "seg0.latent";
    prev.header.vid_c = 24;
    prev.header.vid_h = 34;
    prev.header.vid_w = 60;
    prev.header.aud_c = 32;
    prev.header.fps = 24;

    EXPECT_TRUE(validate_extend_compatibility(prev, 24, 34, 60, 32, 24, &err));
    EXPECT_FALSE(validate_extend_compatibility(prev, 24, 68, 120, 32, 24, &err));
    EXPECT_TRUE(err.find("resolution") != std::string::npos);
    EXPECT_FALSE(validate_extend_compatibility(prev, 24, 34, 60, 32, 30, &err));
    EXPECT_TRUE(err.find("FPS") != std::string::npos);
    EXPECT_FALSE(validate_extend_compatibility(prev, 16, 34, 60, 32, 24, &err));
    EXPECT_TRUE(err.find("video channels") != std::string::npos);
    EXPECT_FALSE(validate_extend_compatibility(prev, 24, 34, 60, 16, 24, &err));
    EXPECT_TRUE(err.find("audio channels") != std::string::npos);
    EXPECT_EQ(kLatentCompatMismatchExitCode, 2);
}

void test_anti_burn_and_4seg_phase_lock() {
    std::cout << "[TEST] Three-in-one anti-burn stabilizer & 4-segment 0ms phase-lock stitcher...\n";

    std::vector<float> eps1, eps2, eps3;
    generate_deterministic_prefix_noise(12345, 10007, 4096, eps1);
    generate_deterministic_prefix_noise(12345, 10007, 4096, eps2);
    generate_deterministic_prefix_noise(12345, 10008, 4096, eps3);
    EXPECT_EQ(eps1.size(), 4096u);
    for (size_t i = 0; i < eps1.size(); ++i) EXPECT_EQ(eps1[i], eps2[i]);
    bool differs = false;
    double mean = 0.0, var = 0.0;
    for (size_t i = 0; i < eps1.size(); ++i) {
        if (eps1[i] != eps3[i]) differs = true;
        mean += eps1[i];
    }
    mean /= static_cast<double>(eps1.size());
    for (float x : eps1) var += (x - mean) * (x - mean);
    var /= static_cast<double>(eps1.size());
    EXPECT_TRUE(differs);
    EXPECT_NEAR(mean, 0.0, 0.06);
    EXPECT_NEAR(var, 1.0, 0.12);

    const int32_t C = 4, T = 10, K = 4, SP = 6;
    std::vector<float> z_lat(static_cast<size_t>(C * T * SP), 9.0f);
    std::vector<float> z_anc(static_cast<size_t>(C * K * SP));
    std::vector<float> eps_fix;
    generate_deterministic_prefix_noise(99, 10007, z_anc.size(), eps_fix);
    for (size_t i = 0; i < z_anc.size(); ++i) z_anc[i] = -1.0f + 0.05f * static_cast<float>(i);

    AntiBurnConfig cfg{};
    cfg.sigma_prefix = 0.20f; // clamps to 0.050f
    std::string err;
    EXPECT_TRUE(apply_prefix_soft_anchor_step(z_lat.data(), z_anc.data(), eps_fix.data(), C, T, K, SP, 0.80f, cfg, &err));
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < K; ++t) {
            for (int32_t s = 0; s < SP; ++s) {
                const size_t full_i = static_cast<size_t>((c * T + t) * SP + s);
                const size_t pre_i = static_cast<size_t>((c * K + t) * SP + s);
                const float expected = (1.0f - 0.050f) * z_anc[pre_i] + 0.050f * eps_fix[pre_i];
                EXPECT_NEAR(z_lat[full_i], expected, 1e-6f);
            }
        }
        for (int32_t t = K; t < T; ++t) {
            for (int32_t s = 0; s < SP; ++s) {
                EXPECT_EQ(z_lat[static_cast<size_t>((c * T + t) * SP + s)], 9.0f);
            }
        }
    }

    cfg.sigma_prefix = 0.01f; // clamps to 0.035f
    EXPECT_TRUE(apply_prefix_soft_anchor_step(z_lat.data(), z_anc.data(), eps_fix.data(), C, T, K, SP, 0.50f, cfg, &err));
    EXPECT_NEAR(z_lat[0], (1.0f - 0.035f) * z_anc[0] + 0.035f * eps_fix[0], 1e-6f);

    // Annealing when t_sigma <= sigma_pre
    EXPECT_TRUE(apply_prefix_soft_anchor_step(z_lat.data(), z_anc.data(), eps_fix.data(), C, T, K, SP, 0.020f, cfg, &err));
    EXPECT_NEAR(z_lat[0], (1.0f - 0.020f) * z_anc[0] + 0.020f * eps_fix[0], 1e-6f);

    EXPECT_TRUE(apply_prefix_soft_anchor_step(z_lat.data(), z_anc.data(), eps_fix.data(), C, T, K, SP, 0.0f, cfg, &err));
    EXPECT_EQ(z_lat[0], z_anc[0]);

    auto rope = build_segment_local_rope_time_indices(31);
    EXPECT_EQ(rope.size(), 31u);
    for (int32_t i = 0; i < 31; ++i) EXPECT_EQ(rope[static_cast<size_t>(i)], i);

    auto w7 = compute_cosine_sq_blend_weights(7);
    EXPECT_EQ(w7.size(), 7u);
    for (size_t i = 0; i < w7.size(); ++i) {
        EXPECT_TRUE(w7[i] > 0.0f && w7[i] < 1.0f);
        EXPECT_NEAR(w7[i] + w7[w7.size() - 1 - i], 1.0f, 1e-6f);
        if (i > 0) EXPECT_TRUE(w7[i] > w7[i - 1]);
    }
    EXPECT_NEAR(w7[3], 0.5f, 1e-6f);

    // 4-segment stitching: vt = 12, 22, 22, 22 with K_lat = 7 (K_aud = 37) => vt=57, 192px, 320a, 0.0ms drift
    constexpr int32_t kSeg0VidT = 12;
    constexpr int32_t kSeg0AudT = relay_audio_latents_for_video_span(kSeg0VidT, 24, 40);
    static_assert(kSeg0AudT == 65, "vt=12 -> 39px -> 65 audio latents");
    constexpr int32_t kSegNVidT = 22;
    constexpr int32_t kSegNAudT = relay_audio_latents_for_video_span(kSegNVidT, 24, 40);
    static_assert(kSegNAudT == 122, "vt=22 -> 73px -> 122 audio latents");
    constexpr int32_t kOvAud7 = relay_audio_latents_for_video_span(7, 24, 40);
    static_assert(kOvAud7 == 37, "K_lat=7 -> 22px -> 37 audio latents");
    constexpr int32_t kVidC = 4, kVidH = 2, kVidW = 2, kAudC = 4, kAudCh = 2;

    std::vector<LatentSegmentTensor> segs(4);
    for (int s = 0; s < 4; ++s) {
        auto& seg = segs[static_cast<size_t>(s)];
        const int32_t vt = (s == 0) ? kSeg0VidT : kSegNVidT;
        const int32_t at = (s == 0) ? kSeg0AudT : kSegNAudT;
        seg.vid_shape = {kVidC, vt, kVidH, kVidW};
        seg.aud_shape = {kAudC, kAudCh, at};
        seg.overlap_k_lat = (s == 0) ? 0 : 7;
        seg.overlap_aud_lat = (s == 0) ? 0 : kOvAud7;
        seg.fps = 24;
        seg.aud_hz = 40;
        seg.video_f32.assign(static_cast<size_t>(kVidC * vt * kVidH * kVidW), static_cast<float>(s + 1));
        seg.audio_f32.assign(static_cast<size_t>(kAudC * kAudCh * at), static_cast<float>(s + 1));
    }

    std::vector<float> out_v, out_a;
    std::array<int32_t, 4> out_vsh{};
    std::array<int32_t, 3> out_ash{};
    int32_t out_px = 0;
    EXPECT_TRUE(stitch_latent_segments_f32(segs, out_v, out_vsh, out_a, out_ash, out_px, &err));
    EXPECT_EQ(out_vsh[1], 57);
    EXPECT_EQ(out_ash[2], 320);
    EXPECT_EQ(out_px, 192);
    EXPECT_NEAR(compute_av_phase_drift_ms(out_vsh[1], out_ash[2], 24, 40), 0.0, 1e-12);

    const size_t sp = kVidH * kVidW;
    EXPECT_NEAR(out_v[4 * sp], 1.0f, 1e-6f);
    for (int j = 0; j < 7; ++j) {
        EXPECT_NEAR(out_v[static_cast<size_t>((5 + j) * sp)], 1.0f + w7[static_cast<size_t>(j)], 1e-6f);
    }
    EXPECT_NEAR(out_v[12 * sp], 2.0f, 1e-6f);

    auto w37 = compute_cosine_sq_blend_weights(37);
    EXPECT_NEAR(out_a[27], 1.0f, 1e-6f);
    for (int j = 0; j < 37; ++j) {
        EXPECT_NEAR(out_a[static_cast<size_t>(28 + j)], 1.0f + w37[static_cast<size_t>(j)], 1e-6f);
    }
    EXPECT_NEAR(out_a[65], 2.0f, 1e-6f);

    // Mixed phase-locked overlaps across 4 segments: K = 2, 7, 12 with exact (delta_vt=15, delta_aud=85)
    std::vector<LatentSegmentTensor> mix_segs(4);
    const std::array<int32_t, 4> mix_vt = {12, 17, 22, 27};
    const std::array<int32_t, 4> mix_k  = {0, 2, 7, 12};
    for (int s = 0; s < 4; ++s) {
        auto& seg = mix_segs[static_cast<size_t>(s)];
        const int32_t vt = mix_vt[static_cast<size_t>(s)];
        const int32_t at = relay_audio_latents_for_video_span(vt, 24, 40);
        seg.vid_shape = {kVidC, vt, kVidH, kVidW};
        seg.aud_shape = {kAudC, kAudCh, at};
        seg.overlap_k_lat = mix_k[static_cast<size_t>(s)];
        seg.overlap_aud_lat = 0; // auto-derive
        seg.fps = 24;
        seg.aud_hz = 40;
        seg.video_f32.assign(static_cast<size_t>(kVidC * vt * kVidH * kVidW), static_cast<float>(s + 1));
        seg.audio_f32.assign(static_cast<size_t>(kAudC * kAudCh * at), static_cast<float>(s + 1));
    }
    EXPECT_TRUE(stitch_latent_segments_f32(mix_segs, out_v, out_vsh, out_a, out_ash, out_px, &err));
    EXPECT_EQ(out_vsh[1], 57);
    EXPECT_EQ(out_ash[2], 320);
    EXPECT_EQ(out_px, 192);
    EXPECT_NEAR(compute_av_phase_drift_ms(out_vsh[1], out_ash[2], 24, 40), 0.0, 1e-12);

    // Reject non-phase-locked overlap_k_lat (e.g. 6) and mismatched audio overlap
    segs[1].overlap_k_lat = 6;
    EXPECT_FALSE(stitch_latent_segments_f32(segs, out_v, out_vsh, out_a, out_ash, out_px, &err));
    segs[1].overlap_k_lat = 7;
    segs[1].overlap_aud_lat = 36;
    EXPECT_FALSE(stitch_latent_segments_f32(segs, out_v, out_vsh, out_a, out_ash, out_px, &err));
}

} // namespace

int main() {
    const fs::path tmp_dir(std::string("/home/xblerw/.hermes/cache/scratch/w1_relay_ut_") +
                           std::to_string(static_cast<long long>(::getpid())));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    test_v2_container_io_and_crc(tmp_dir);
    test_legacy_safetensors_compat(tmp_dir);
    test_extend_syntax_and_compatibility();
    test_anti_burn_and_4seg_phase_lock();

    fs::remove_all(tmp_dir, ec);

    if (g_failures == 0) {
        std::cout << "[PASS] test_latent_relay_lock: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_latent_relay_lock: " << g_failures << " assertion(s) failed.\n";
    return 1;
}

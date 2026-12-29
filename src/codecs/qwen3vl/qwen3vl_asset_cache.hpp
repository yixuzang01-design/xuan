#pragma once

#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "r9700/paths.hpp"
#include "r9700/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace r9700::codecs::qwen3vl {

namespace detail {

// Self-contained FIPS 180-4 SHA-256 (zero external dependencies).
class AssetSha256 {
public:
    AssetSha256() { reset(); }

    void reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t nbytes) noexcept {
        if (!data || nbytes == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(nbytes) * 8ULL;
        if (buf_len_ > 0) {
            const size_t take = std::min<size_t>(64 - buf_len_, nbytes);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            nbytes -= take;
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
        while (nbytes >= 64) {
            transform(p);
            p += 64;
            nbytes -= 64;
        }
        if (nbytes > 0) {
            std::memcpy(buf_, p, nbytes);
            buf_len_ = nbytes;
        }
    }

    void update_str(std::string_view sv) noexcept {
        const uint64_t len = static_cast<uint64_t>(sv.size());
        update(&len, sizeof(len));
        update(sv.data(), sv.size());
    }

    template <typename T>
    void update_pod(const T& v) noexcept {
        update(&v, sizeof(T));
    }

    std::string final_hex() noexcept {
        uint8_t pad[64];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const size_t rem = buf_len_;
        const size_t pad_len = (rem < 56) ? (56 - rem) : (120 - rem);
        const uint64_t bits_be = total_bits_;
        uint8_t len_bytes[8];
        for (int i = 0; i < 8; ++i) {
            len_bytes[i] = static_cast<uint8_t>((bits_be >> (56 - i * 8)) & 0xFFu);
        }
        if (pad_len <= 64) {
            update_raw_no_bits(pad, pad_len);
        } else {
            update_raw_no_bits(pad, 64);
            uint8_t zeros[64]{};
            update_raw_no_bits(zeros, pad_len - 64);
        }
        update_raw_no_bits(len_bytes, 8);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8; ++i) {
            const uint32_t w = state_[i];
            for (size_t j = 0; j < 8; ++j) {
                out[i * 8 + j] = kHex[(w >> (28 - j * 4)) & 0xFu];
            }
        }
        reset();
        return out;
    }

private:
    void update_raw_no_bits(const uint8_t* p, size_t nbytes) noexcept {
        while (nbytes > 0) {
            const size_t take = std::min<size_t>(64 - buf_len_, nbytes);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            nbytes -= take;
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t total_bits_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline bool is_valid_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

} // namespace detail

// ============================================================================
// Single-Asset Vision Feature Disk Cache (Lossless FP32 merged + DeepStack)
// Default directory: r9700::default_cache_dir("asset_vision"), 8 GiB LRU.
// ============================================================================
struct AssetVisionCacheKeyInput {
    std::string model_signature;   // e.g. safetensors filename + size + mtime or full path
    int32_t vision_depth = 27;
    int32_t vision_hidden_size = 1152;
    int32_t out_hidden_size = 5120;
    int32_t num_deepstack = 3;
    int32_t grid_t = 0;
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    int32_t resized_h = 0;
    int32_t resized_w = 0;
    int32_t merged_tokens = 0;
    bool is_video_block = false;
    const float* flatten_patches = nullptr;
    size_t flatten_patches_count = 0;
    std::string extra_tag;
};

struct CachedAssetVisionFeatures {
    std::string cache_key_hex;
    int32_t merged_tokens = 0;
    int32_t hidden_size = 0;
    int32_t num_deepstack = 0;
    std::vector<float> merged_f32;                  // [merged_tokens * hidden_size] lossless FP32
    std::vector<std::vector<float>> deepstack_f32;  // [num_deepstack][merged_tokens * hidden_size] lossless FP32

    size_t payload_bytes() const noexcept {
        size_t nb = merged_f32.size() * sizeof(float);
        for (const auto& ds : deepstack_f32) nb += ds.size() * sizeof(float);
        return nb;
    }
};

struct AssetVisionCacheStats {
    uint64_t mem_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t misses = 0;
    uint64_t puts = 0;
    size_t mem_entries = 0;
    size_t mem_bytes = 0;
};

class Qwen3VLAssetVisionCache {
public:
    static constexpr uint32_t kFormatVersion = 2;
    static constexpr uint64_t kDefaultDiskBudgetBytes = r9700::kDefaultCacheMaxBytes; // 8 GiB

    explicit Qwen3VLAssetVisionCache(
        std::string cache_dir = r9700::default_cache_dir("asset_vision").string(),
        size_t max_mem_entries = 32,
        size_t max_mem_bytes = 256ULL << 20,
        uint64_t max_disk_bytes = kDefaultDiskBudgetBytes)
        : cache_dir_(std::move(cache_dir)),
          max_mem_entries_(max_mem_entries),
          max_mem_bytes_(max_mem_bytes),
          max_disk_bytes_(max_disk_bytes) {}

    Qwen3VLAssetVisionCache(const Qwen3VLAssetVisionCache&) = delete;
    Qwen3VLAssetVisionCache& operator=(const Qwen3VLAssetVisionCache&) = delete;

    static std::string compute_patch_key(const AssetVisionCacheKeyInput& in) {
        detail::AssetSha256 h;
        h.update_str("qwen3vl_asset_vision_v2");
        h.update_str(in.model_signature);
        h.update_pod(in.vision_depth);
        h.update_pod(in.vision_hidden_size);
        h.update_pod(in.out_hidden_size);
        h.update_pod(in.num_deepstack);
        h.update_pod(in.grid_t);
        h.update_pod(in.grid_h);
        h.update_pod(in.grid_w);
        h.update_pod(in.resized_h);
        h.update_pod(in.resized_w);
        h.update_pod(in.merged_tokens);
        const uint8_t vid = in.is_video_block ? 1u : 0u;
        h.update_pod(vid);
        h.update_str(in.extra_tag);
        const uint64_t n_floats = static_cast<uint64_t>(in.flatten_patches_count);
        h.update_pod(n_floats);
        if (in.flatten_patches && in.flatten_patches_count > 0) {
            h.update(in.flatten_patches, in.flatten_patches_count * sizeof(float));
        }
        return h.final_hex();
    }

    // Compute content hash for a raw media file + target patch geometry (usable by runner front-end).
    static bool compute_file_key(
        std::string_view model_signature,
        const std::string& file_path,
        int32_t grid_t,
        int32_t grid_h,
        int32_t grid_w,
        bool is_video_block,
        std::string& out_hex,
        std::string_view extra_tag = "",
        std::string* err = nullptr)
    {
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "AssetVisionCache failed to open file: " + file_path;
            return false;
        }
        detail::AssetSha256 h;
        h.update_str("qwen3vl_asset_file_v1");
        h.update_str(model_signature);
        h.update_pod(grid_t);
        h.update_pod(grid_h);
        h.update_pod(grid_w);
        const uint8_t vid = is_video_block ? 1u : 0u;
        h.update_pod(vid);
        h.update_str(extra_tag);
        char buf[65536];
        while (ifs) {
            ifs.read(buf, sizeof(buf));
            const std::streamsize got = ifs.gcount();
            if (got > 0) h.update(buf, static_cast<size_t>(got));
        }
        if (ifs.bad()) {
            if (err) *err = "AssetVisionCache read error on file: " + file_path;
            return false;
        }
        out_hex = h.final_hex();
        return true;
    }

    bool get(
        const std::string& key_hex,
        CachedAssetVisionFeatures& out,
        std::string* err = nullptr)
    {
        if (!detail::is_valid_hex64(key_hex)) {
            if (err) *err = "AssetVisionCache invalid hex key";
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(key_hex);
            if (it != index_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                out = *it->second;
                ++mem_hits_;
                return true;
            }
        }
        const std::string path = entry_path(key_hex);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::lock_guard<std::mutex> lk(mu_);
            ++misses_;
            return false;
        }
        FileHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || std::memcmp(hdr.magic, "Q3VA", 4) != 0 || hdr.version != kFormatVersion ||
            hdr.merged_tokens <= 0 || hdr.hidden_size <= 0 || hdr.num_deepstack < 0 || hdr.num_deepstack > 16) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            std::lock_guard<std::mutex> lk(mu_);
            ++misses_;
            return false;
        }
        const size_t n_el = static_cast<size_t>(hdr.merged_tokens) * static_cast<size_t>(hdr.hidden_size);
        CachedAssetVisionFeatures loaded;
        loaded.cache_key_hex = key_hex;
        loaded.merged_tokens = hdr.merged_tokens;
        loaded.hidden_size = hdr.hidden_size;
        loaded.num_deepstack = hdr.num_deepstack;
        loaded.merged_f32.resize(n_el);
        ifs.read(reinterpret_cast<char*>(loaded.merged_f32.data()), static_cast<std::streamsize>(n_el * sizeof(float)));
        loaded.deepstack_f32.resize(static_cast<size_t>(hdr.num_deepstack));
        for (int32_t d = 0; d < hdr.num_deepstack; ++d) {
            loaded.deepstack_f32[d].resize(n_el);
            ifs.read(reinterpret_cast<char*>(loaded.deepstack_f32[d].data()), static_cast<std::streamsize>(n_el * sizeof(float)));
        }
        if (!ifs || ifs.peek() != std::ifstream::traits_type::eof()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            std::lock_guard<std::mutex> lk(mu_);
            ++misses_;
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            upsert_lru_locked(loaded);
            ++disk_hits_;
        }
        out = std::move(loaded);
        return true;
    }

    bool put(
        const CachedAssetVisionFeatures& entry,
        std::string* err = nullptr)
    {
        if (!detail::is_valid_hex64(entry.cache_key_hex) || entry.merged_tokens <= 0 || entry.hidden_size <= 0) {
            if (err) *err = "AssetVisionCache invalid entry metadata";
            return false;
        }
        const size_t n_el = static_cast<size_t>(entry.merged_tokens) * static_cast<size_t>(entry.hidden_size);
        if (entry.merged_f32.size() != n_el ||
            static_cast<int32_t>(entry.deepstack_f32.size()) != entry.num_deepstack) {
            if (err) *err = "AssetVisionCache entry tensor size mismatch";
            return false;
        }
        for (const auto& ds : entry.deepstack_f32) {
            if (ds.size() != n_el) {
                if (err) *err = "AssetVisionCache deepstack tensor size mismatch";
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::create_directories(cache_dir_, ec);
        if (ec) {
            if (err) *err = "AssetVisionCache failed to create cache dir: " + ec.message();
            return false;
        }
        const std::string final_path = entry_path(entry.cache_key_hex);
        const std::string tmp_path = final_path + ".tmp." + std::to_string(reinterpret_cast<uintptr_t>(this));
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                if (err) *err = "AssetVisionCache failed to open temp file: " + tmp_path;
                return false;
            }
            FileHeader hdr{};
            std::memcpy(hdr.magic, "Q3VA", 4);
            hdr.version = kFormatVersion;
            hdr.merged_tokens = entry.merged_tokens;
            hdr.hidden_size = entry.hidden_size;
            hdr.num_deepstack = entry.num_deepstack;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(entry.merged_f32.data()), static_cast<std::streamsize>(n_el * sizeof(float)));
            for (const auto& ds : entry.deepstack_f32) {
                ofs.write(reinterpret_cast<const char*>(ds.data()), static_cast<std::streamsize>(n_el * sizeof(float)));
            }
            ofs.flush();
            if (!ofs) {
                std::filesystem::remove(tmp_path, ec);
                if (err) *err = "AssetVisionCache write failed: " + tmp_path;
                return false;
            }
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            if (err) *err = "AssetVisionCache atomic rename failed: " + ec.message();
            return false;
        }
        (void)r9700::enforce_cache_lru_budget(cache_dir_, max_disk_bytes_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            upsert_lru_locked(entry);
            ++puts_;
        }
        return true;
    }

    AssetVisionCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return AssetVisionCacheStats{mem_hits_, disk_hits_, misses_, puts_, lru_.size(), mem_bytes_};
    }

    void clear_memory() {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.clear();
        index_.clear();
        mem_bytes_ = 0;
    }

    const std::string& cache_dir() const noexcept { return cache_dir_; }

private:
    struct FileHeader {
        char magic[4];
        uint32_t version = 0;
        int32_t merged_tokens = 0;
        int32_t hidden_size = 0;
        int32_t num_deepstack = 0;
    };

    std::string entry_path(const std::string& key_hex) const {
        return (std::filesystem::path(cache_dir_) / (key_hex + ".q3va")).string();
    }

    void upsert_lru_locked(CachedAssetVisionFeatures entry) {
        const size_t nb = entry.payload_bytes();
        auto it = index_.find(entry.cache_key_hex);
        if (it != index_.end()) {
            mem_bytes_ -= it->second->payload_bytes();
            lru_.erase(it->second);
            index_.erase(it);
        }
        if (max_mem_entries_ == 0 || nb > max_mem_bytes_) return;
        while (!lru_.empty() && (lru_.size() >= max_mem_entries_ || mem_bytes_ + nb > max_mem_bytes_)) {
            mem_bytes_ -= lru_.back().payload_bytes();
            index_.erase(lru_.back().cache_key_hex);
            lru_.pop_back();
        }
        lru_.push_front(std::move(entry));
        index_[lru_.front().cache_key_hex] = lru_.begin();
        mem_bytes_ += nb;
    }

    std::string cache_dir_;
    size_t max_mem_entries_ = 32;
    size_t max_mem_bytes_ = 256ULL << 20;
    uint64_t max_disk_bytes_ = kDefaultDiskBudgetBytes;

    mutable std::mutex mu_;
    std::list<CachedAssetVisionFeatures> lru_;
    std::unordered_map<std::string, std::list<CachedAssetVisionFeatures>::iterator> index_;
    size_t mem_bytes_ = 0;
    uint64_t mem_hits_ = 0;
    uint64_t disk_hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t puts_ = 0;
};

// ============================================================================
// Transient In-VRAM 50-Layer Causal PrefixKvCache
// STRICT INVARIANT: NEVER written to disk! 100% freed on release_gpu() / dtor
// to guarantee Stage A unload leaves post_free <= +32 MiB.
// ============================================================================
struct PrefixVisionSpanSig {
    int32_t embed_start = 0;
    int32_t embed_size = 0;
    std::string asset_key_hex;
};

struct PrefixKvCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cached_tokens_reused = 0;
    size_t vram_bytes = 0;
    int32_t active_prefix_tokens = 0;
    int32_t active_slots = 0;
    uint64_t evictions = 0;
};

struct PrefixMatchResult {
    int32_t slot_index = -1;
    int32_t prefix_len = 0;
};

class Qwen3VLPrefixKvCache {
public:
    // 4-Slot Visual Prefix LRU (<= 1 GiB total VRAM budget across all slots).
    // Stores [0, last_vis_end & ~15) (16-token aligned visual prefix, or general prefix capped to budget).
    static constexpr int32_t kMaxSlots = 4;
    static constexpr int32_t kVisualPrefixAlign = 16;
    static constexpr size_t kDefaultMaxVramBytes = 1024ULL << 20;
    static constexpr size_t kMinFreeHeadroomBytes = 3200ULL << 20; // Keep total VRAM < 29.0 GiB on 32 GiB GPU

    Qwen3VLPrefixKvCache() = default;
    ~Qwen3VLPrefixKvCache() noexcept { release_gpu(); }

    Qwen3VLPrefixKvCache(const Qwen3VLPrefixKvCache&) = delete;
    Qwen3VLPrefixKvCache& operator=(const Qwen3VLPrefixKvCache&) = delete;

    void set_max_vram_bytes(size_t max_bytes) noexcept { max_vram_bytes_ = max_bytes; }
    size_t max_vram_bytes() const noexcept { return max_vram_bytes_; }

    static size_t calc_slab_bytes(int32_t num_layers, int32_t kv_dim, int32_t hidden_size, int32_t seq_len) noexcept {
        if (num_layers <= 0 || kv_dim <= 0 || hidden_size <= 0 || seq_len <= 0) return 0;
        const size_t kv_layer = align256(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_dim) * sizeof(uint16_t));
        const size_t out_bytes = align256(static_cast<size_t>(seq_len) * static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        return static_cast<size_t>(num_layers) * 2ULL * kv_layer + out_bytes;
    }

    // Compute 16-token aligned visual prefix length [0, last_vis_end & ~15) when vision spans exist,
    // or full sequence length for text-only prompts.
    static int32_t compute_visual_prefix_len(const H3EncodedPrompt& prompt) noexcept {
        const int32_t S = static_cast<int32_t>(prompt.expanded_token_ids.size());
        if (S <= 0) return 0;
        if (prompt.vision_spans.empty()) return S;
        int32_t last_vis_end = 0;
        for (const auto& sp : prompt.vision_spans) {
            const int32_t sp_end = sp.embed_start + sp.embed_size;
            if (sp_end > last_vis_end) last_vis_end = sp_end;
        }
        last_vis_end = std::min(last_vis_end, S);
        return (last_vis_end > 0) ? (last_vis_end & ~(kVisualPrefixAlign - 1)) : 0;
    }

    // Compute target prefix length to store, capped to max_vram_bytes_ (16-token aligned when capped).
    int32_t compute_store_len(
        const H3EncodedPrompt& prompt,
        int32_t num_layers,
        int32_t kv_dim,
        int32_t hidden_size) const noexcept
    {
        const int32_t len = compute_visual_prefix_len(prompt);
        if (len <= 0 || num_layers <= 0 || kv_dim <= 0 || hidden_size <= 0 || max_vram_bytes_ == 0) {
            return 0;
        }
        if (calc_slab_bytes(num_layers, kv_dim, hidden_size, len) <= max_vram_bytes_) {
            return len;
        }
        const size_t approx_per_tok =
            (static_cast<size_t>(num_layers) * 2ULL * static_cast<size_t>(kv_dim) +
             static_cast<size_t>(hidden_size)) * sizeof(uint16_t);
        if (approx_per_tok == 0) return 0;
        int32_t cap = static_cast<int32_t>(max_vram_bytes_ / approx_per_tok);
        cap = std::min(cap, len) & ~(kVisualPrefixAlign - 1);
        while (cap > 0 && calc_slab_bytes(num_layers, kv_dim, hidden_size, cap) > max_vram_bytes_) {
            cap -= kVisualPrefixAlign;
        }
        return std::max<int32_t>(0, cap);
    }

    // Search all 4 LRU slots for the longest valid causal prefix match. Updates active slot & LRU clock on hit.
    PrefixMatchResult match_prefix(
        const H3EncodedPrompt& prompt,
        const std::vector<std::string>& span_keys,
        int32_t num_layers,
        int32_t kv_dim,
        int32_t hidden_size) noexcept
    {
        int32_t best_slot = -1;
        int32_t best_len = 0;
        uint64_t best_tick = 0;
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            const auto& sl = slots_[i];
            if (!sl.valid || sl.cached_tokens <= 0 ||
                sl.num_layers != num_layers || sl.kv_dim != kv_dim || sl.hidden_size != hidden_size) {
                continue;
            }
            const int32_t p = match_slot_prefix_len(sl, prompt, span_keys);
            if (p > best_len || (p > 0 && p == best_len && sl.lru_tick > best_tick)) {
                best_len = p;
                best_slot = i;
                best_tick = sl.lru_tick;
            }
        }
        active_slot_ = best_slot;
        if (best_slot >= 0) {
            slots_[best_slot].lru_tick = ++lru_clock_;
        }
        return PrefixMatchResult{best_slot, best_len};
    }

    // Compute longest valid causal prefix length P in [0, S] across the 4-slot LRU.
    int32_t match_prefix_len(
        const H3EncodedPrompt& prompt,
        const std::vector<std::string>& span_keys,
        int32_t num_layers,
        int32_t kv_dim,
        int32_t hidden_size) noexcept
    {
        return match_prefix(prompt, span_keys, num_layers, kv_dim, hidden_size).prefix_len;
    }

    // Pure-CPU metadata-only slot reservation (zero GPU calls; used by CPU unit tests).
    bool prepare_store_metadata_only(
        int32_t num_layers,
        int32_t kv_dim,
        int32_t hidden_size,
        int32_t seq_len,
        int32_t protect_slot = -1) noexcept
    {
        pending_store_slot_ = -1;
        const size_t need = calc_slab_bytes(num_layers, kv_dim, hidden_size, seq_len);
        if (need == 0 || need > max_vram_bytes_) {
            return false;
        }
        const int32_t victim = select_victim_slot(protect_slot);
        if (victim < 0) return false;
        clear_slot_metadata(victim, /*free_gpu_slab=*/false);
        while (total_vram_bytes() + need > max_vram_bytes_) {
            const int32_t ev = select_oldest_allocated_slot(victim, protect_slot);
            if (ev < 0) return false;
            clear_slot_metadata(ev, /*free_gpu_slab=*/false);
        }
        auto& sl = slots_[victim];
        sl.slab_capacity = need;
        sl.num_layers = num_layers;
        sl.kv_dim = kv_dim;
        sl.hidden_size = hidden_size;
        sl.cached_tokens = 0;
        sl.valid = false;
        sl.kv_layer_stride_bytes = align256(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_dim) * sizeof(uint16_t));
        pending_store_slot_ = victim;
        return true;
    }

#ifndef R9700_QWEN3VL_CPU_ONLY
    bool prepare_store(
        int32_t num_layers,
        int32_t kv_dim,
        int32_t hidden_size,
        int32_t seq_len,
        std::string* err = nullptr,
        int32_t protect_slot = -1)
    {
        pending_store_slot_ = -1;
        const size_t need = calc_slab_bytes(num_layers, kv_dim, hidden_size, seq_len);
        if (need == 0 || need > max_vram_bytes_) {
            return false;
        }
        const int32_t victim = select_victim_slot(protect_slot);
        if (victim < 0) return false;

        auto& sl = slots_[victim];
        const bool can_reuse = (sl.d_slab != nullptr && sl.slab_capacity >= need &&
                                sl.slab_capacity <= need + (64ULL << 20) &&
                                total_vram_bytes() <= max_vram_bytes_);
        if (can_reuse) {
            if (sl.valid) {
                ++evictions_;
            }
            sl.valid = false;
            sl.cached_tokens = 0;
            sl.token_ids.clear();
            sl.mrope_pos_3xs.clear();
            sl.vision_spans.clear();
        } else {
            clear_slot_metadata(victim, /*free_gpu_slab=*/true);
            while (total_vram_bytes() + need > max_vram_bytes_) {
                const int32_t ev = select_oldest_allocated_slot(victim, protect_slot);
                if (ev < 0) return false;
                clear_slot_metadata(ev, /*free_gpu_slab=*/true);
            }
            size_t free_b = 0, total_b = 0;
            while (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                   free_b < need + kMinFreeHeadroomBytes) {
                const int32_t ev = select_oldest_allocated_slot(victim, protect_slot);
                if (ev < 0) return false;
                clear_slot_metadata(ev, /*free_gpu_slab=*/true);
            }
            if (hipMalloc(&sl.d_slab, need) != hipSuccess || !sl.d_slab) {
                sl.d_slab = nullptr;
                sl.slab_capacity = 0;
                if (err) *err = "PrefixKvCache transient hipMalloc failed";
                return false;
            }
            sl.slab_capacity = need;
        }
        sl.num_layers = num_layers;
        sl.kv_dim = kv_dim;
        sl.hidden_size = hidden_size;
        sl.cached_tokens = 0; // Marked valid only after commit_metadata().
        sl.valid = false;
        sl.kv_layer_stride_bytes = align256(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_dim) * sizeof(uint16_t));
        pending_store_slot_ = victim;
        return true;
    }

    // Active (matched) slot device pointers (read path for prefix_len > 0).
    __hip_bfloat16* layer_k_ptr(int32_t layer) noexcept { return slot_layer_k_ptr(active_slot_, layer); }
    const __hip_bfloat16* layer_k_ptr(int32_t layer) const noexcept { return slot_layer_k_ptr(active_slot_, layer); }
    __hip_bfloat16* layer_v_ptr(int32_t layer) noexcept { return slot_layer_v_ptr(active_slot_, layer); }
    const __hip_bfloat16* layer_v_ptr(int32_t layer) const noexcept { return slot_layer_v_ptr(active_slot_, layer); }
    __hip_bfloat16* out_bf16_ptr() noexcept { return slot_out_bf16_ptr(active_slot_); }
    const __hip_bfloat16* out_bf16_ptr() const noexcept { return slot_out_bf16_ptr(active_slot_); }

    // Pending store slot device pointers (write path after prepare_store()).
    __hip_bfloat16* store_layer_k_ptr(int32_t layer) noexcept { return slot_layer_k_ptr(pending_store_slot_, layer); }
    __hip_bfloat16* store_layer_v_ptr(int32_t layer) noexcept { return slot_layer_v_ptr(pending_store_slot_, layer); }
    __hip_bfloat16* store_out_bf16_ptr() noexcept { return slot_out_bf16_ptr(pending_store_slot_); }
#endif

    void commit_metadata(
        const H3EncodedPrompt& prompt,
        const std::vector<std::string>& span_keys,
        int32_t seq_len)
    {
        if (pending_store_slot_ < 0 || pending_store_slot_ >= kMaxSlots || seq_len <= 0) {
            pending_store_slot_ = -1;
            return;
        }
        auto& sl = slots_[pending_store_slot_];
        sl.token_ids.assign(prompt.expanded_token_ids.begin(), prompt.expanded_token_ids.begin() + seq_len);
        const int32_t S_full = static_cast<int32_t>(prompt.expanded_token_ids.size());
        if (prompt.mrope_position_ids.size() == static_cast<size_t>(3) * static_cast<size_t>(S_full)) {
            sl.mrope_pos_3xs.resize(static_cast<size_t>(3) * static_cast<size_t>(seq_len));
            for (int32_t ax = 0; ax < 3; ++ax) {
                std::memcpy(
                    sl.mrope_pos_3xs.data() + static_cast<size_t>(ax) * seq_len,
                    prompt.mrope_position_ids.data() + static_cast<size_t>(ax) * S_full,
                    static_cast<size_t>(seq_len) * sizeof(int64_t));
            }
        } else {
            sl.mrope_pos_3xs.clear();
        }
        sl.vision_spans.clear();
        for (size_t i = 0; i < prompt.vision_spans.size(); ++i) {
            const auto& sp = prompt.vision_spans[i];
            if (sp.embed_start < seq_len) {
                PrefixVisionSpanSig sig{};
                sig.embed_start = sp.embed_start;
                sig.embed_size = sp.embed_size;
                sig.asset_key_hex = (i < span_keys.size()) ? span_keys[i] : std::string{};
                sl.vision_spans.push_back(std::move(sig));
            }
        }
        sl.cached_tokens = seq_len;
        sl.valid = true;
        sl.lru_tick = ++lru_clock_;
        active_slot_ = pending_store_slot_;
        pending_store_slot_ = -1;
    }

    void record_hit(int32_t reused_tokens) noexcept {
        ++hits_;
        cached_tokens_reused_ += static_cast<uint64_t>(reused_tokens);
    }
    void record_miss() noexcept { ++misses_; }

    int32_t active_slot_index() const noexcept { return active_slot_; }
    int32_t pending_store_slot_index() const noexcept { return pending_store_slot_; }

    void release_gpu() noexcept {
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            free_slot_uncounted(i);
        }
        active_slot_ = -1;
        pending_store_slot_ = -1;
    }

    PrefixKvCacheStats stats() const noexcept {
        size_t total_vram = 0;
        int32_t active_slots = 0;
        int32_t active_tokens = 0;
        for (const auto& sl : slots_) {
            total_vram += sl.slab_capacity;
            if (sl.valid) {
                ++active_slots;
            }
        }
        if (active_slot_ >= 0 && active_slot_ < kMaxSlots && slots_[active_slot_].valid) {
            active_tokens = slots_[active_slot_].cached_tokens;
        }
        return PrefixKvCacheStats{
            hits_, misses_, cached_tokens_reused_, total_vram, active_tokens, active_slots, evictions_};
    }

private:
    struct Slot {
        void* d_slab = nullptr;
        size_t slab_capacity = 0;
        size_t kv_layer_stride_bytes = 0;
        int32_t num_layers = 0;
        int32_t kv_dim = 0;
        int32_t hidden_size = 0;
        int32_t cached_tokens = 0;
        uint64_t lru_tick = 0;
        bool valid = false;
        std::vector<int32_t> token_ids;
        std::vector<int64_t> mrope_pos_3xs;
        std::vector<PrefixVisionSpanSig> vision_spans;
    };

    static constexpr size_t align256(size_t n) noexcept {
        return (n + 255ULL) & ~255ULL;
    }

    size_t total_vram_bytes() const noexcept {
        size_t total = 0;
        for (const auto& sl : slots_) total += sl.slab_capacity;
        return total;
    }

    int32_t select_victim_slot(int32_t protect_slot) const noexcept {
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            if (i == protect_slot) continue;
            if (!slots_[i].valid && slots_[i].slab_capacity == 0) return i;
        }
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            if (i == protect_slot) continue;
            if (!slots_[i].valid) return i;
        }
        int32_t victim = -1;
        uint64_t oldest_tick = UINT64_MAX;
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            if (i == protect_slot) continue;
            if (slots_[i].lru_tick < oldest_tick) {
                oldest_tick = slots_[i].lru_tick;
                victim = i;
            }
        }
        return victim;
    }

    int32_t select_oldest_allocated_slot(int32_t exclude_a, int32_t exclude_b) const noexcept {
        int32_t victim = -1;
        uint64_t oldest_tick = UINT64_MAX;
        for (int32_t i = 0; i < kMaxSlots; ++i) {
            if (i == exclude_a || i == exclude_b) continue;
            if (slots_[i].slab_capacity == 0) continue;
            if (!slots_[i].valid) return i;
            if (slots_[i].lru_tick < oldest_tick) {
                oldest_tick = slots_[i].lru_tick;
                victim = i;
            }
        }
        return victim;
    }

    void free_slot_uncounted(int32_t idx) noexcept {
        auto& sl = slots_[idx];
#ifndef R9700_QWEN3VL_CPU_ONLY
        if (sl.d_slab) {
            (void)hipFree(sl.d_slab);
            sl.d_slab = nullptr;
        }
#else
        sl.d_slab = nullptr;
#endif
        sl.slab_capacity = 0;
        sl.kv_layer_stride_bytes = 0;
        sl.num_layers = 0;
        sl.kv_dim = 0;
        sl.hidden_size = 0;
        sl.cached_tokens = 0;
        sl.lru_tick = 0;
        sl.valid = false;
        sl.token_ids.clear();
        sl.mrope_pos_3xs.clear();
        sl.vision_spans.clear();
    }

    void clear_slot_metadata(int32_t idx, bool free_gpu_slab) noexcept {
        auto& sl = slots_[idx];
        if (sl.valid) {
            ++evictions_;
        }
        if (active_slot_ == idx) {
            active_slot_ = -1;
        }
        if (free_gpu_slab) {
            free_slot_uncounted(idx);
        } else {
            sl.d_slab = nullptr;
            sl.slab_capacity = 0;
            sl.kv_layer_stride_bytes = 0;
            sl.num_layers = 0;
            sl.kv_dim = 0;
            sl.hidden_size = 0;
            sl.cached_tokens = 0;
            sl.lru_tick = 0;
            sl.valid = false;
            sl.token_ids.clear();
            sl.mrope_pos_3xs.clear();
            sl.vision_spans.clear();
        }
    }

    static int32_t match_slot_prefix_len(
        const Slot& sl,
        const H3EncodedPrompt& prompt,
        const std::vector<std::string>& span_keys) noexcept
    {
        const int32_t S = static_cast<int32_t>(prompt.expanded_token_ids.size());
        const int32_t lim = std::min(sl.cached_tokens, S);
        if (lim <= 0) return 0;

        const bool cur_has_mrope = (prompt.mrope_position_ids.size() == static_cast<size_t>(3) * static_cast<size_t>(S));
        const bool cache_has_mrope = (sl.mrope_pos_3xs.size() == static_cast<size_t>(3) * static_cast<size_t>(sl.cached_tokens));
        if (cur_has_mrope != cache_has_mrope) return 0;

        int32_t p = 0;
        while (p < lim && sl.token_ids[p] == prompt.expanded_token_ids[p]) {
            if (cur_has_mrope) {
                if (sl.mrope_pos_3xs[p] != prompt.mrope_position_ids[p] ||
                    sl.mrope_pos_3xs[static_cast<size_t>(sl.cached_tokens) + p] != prompt.mrope_position_ids[static_cast<size_t>(S) + p] ||
                    sl.mrope_pos_3xs[static_cast<size_t>(2) * sl.cached_tokens + p] != prompt.mrope_position_ids[static_cast<size_t>(2) * S + p]) {
                    break;
                }
            }
            ++p;
        }
        if (p == 0) return 0;

        // Verify all vision spans intersecting [0, p) match identically (start, size, asset key).
        // A matching span may straddle the 16-token-aligned visual prefix boundary p.
        size_t ci = 0, pi = 0;
        const size_t n_cached_sp = sl.vision_spans.size();
        const size_t n_cur_sp = prompt.vision_spans.size();
        while (ci < n_cached_sp || pi < n_cur_sp) {
            const bool c_in = (ci < n_cached_sp && sl.vision_spans[ci].embed_start < p);
            const bool p_in = (pi < n_cur_sp && prompt.vision_spans[pi].embed_start < p);
            if (!c_in && !p_in) break;
            if (c_in != p_in) {
                const int32_t cut = c_in ? sl.vision_spans[ci].embed_start : prompt.vision_spans[pi].embed_start;
                p = std::min(p, cut);
                break;
            }
            const auto& cs = sl.vision_spans[ci];
            const auto& ps = prompt.vision_spans[pi];
            const std::string_view pkey = (pi < span_keys.size()) ? std::string_view(span_keys[pi]) : std::string_view{};
            if (cs.embed_start != ps.embed_start || cs.embed_size != ps.embed_size ||
                pkey.empty() || cs.asset_key_hex != pkey) {
                p = std::min(p, std::min(cs.embed_start, ps.embed_start));
                break;
            }
            ++ci;
            ++pi;
        }
        p = std::max<int32_t>(0, p);
        if (p < S) {
            p &= ~(kVisualPrefixAlign - 1);
        }
        return p;
    }

#ifndef R9700_QWEN3VL_CPU_ONLY
    __hip_bfloat16* slot_layer_k_ptr(int32_t slot_idx, int32_t layer) noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab || layer < 0 || layer >= sl.num_layers) return nullptr;
        return reinterpret_cast<__hip_bfloat16*>(
            static_cast<uint8_t*>(sl.d_slab) + static_cast<size_t>(layer) * 2ULL * sl.kv_layer_stride_bytes);
    }
    const __hip_bfloat16* slot_layer_k_ptr(int32_t slot_idx, int32_t layer) const noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab || layer < 0 || layer >= sl.num_layers) return nullptr;
        return reinterpret_cast<const __hip_bfloat16*>(
            static_cast<const uint8_t*>(sl.d_slab) + static_cast<size_t>(layer) * 2ULL * sl.kv_layer_stride_bytes);
    }
    __hip_bfloat16* slot_layer_v_ptr(int32_t slot_idx, int32_t layer) noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab || layer < 0 || layer >= sl.num_layers) return nullptr;
        return reinterpret_cast<__hip_bfloat16*>(
            static_cast<uint8_t*>(sl.d_slab) + (static_cast<size_t>(layer) * 2ULL + 1ULL) * sl.kv_layer_stride_bytes);
    }
    const __hip_bfloat16* slot_layer_v_ptr(int32_t slot_idx, int32_t layer) const noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab || layer < 0 || layer >= sl.num_layers) return nullptr;
        return reinterpret_cast<const __hip_bfloat16*>(
            static_cast<const uint8_t*>(sl.d_slab) + (static_cast<size_t>(layer) * 2ULL + 1ULL) * sl.kv_layer_stride_bytes);
    }
    __hip_bfloat16* slot_out_bf16_ptr(int32_t slot_idx) noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab) return nullptr;
        return reinterpret_cast<__hip_bfloat16*>(
            static_cast<uint8_t*>(sl.d_slab) + static_cast<size_t>(sl.num_layers) * 2ULL * sl.kv_layer_stride_bytes);
    }
    const __hip_bfloat16* slot_out_bf16_ptr(int32_t slot_idx) const noexcept {
        if (slot_idx < 0 || slot_idx >= kMaxSlots) return nullptr;
        const auto& sl = slots_[slot_idx];
        if (!sl.d_slab) return nullptr;
        return reinterpret_cast<const __hip_bfloat16*>(
            static_cast<const uint8_t*>(sl.d_slab) + static_cast<size_t>(sl.num_layers) * 2ULL * sl.kv_layer_stride_bytes);
    }
#endif

    std::array<Slot, kMaxSlots> slots_{};
    size_t max_vram_bytes_ = kDefaultMaxVramBytes;
    int32_t active_slot_ = -1;
    int32_t pending_store_slot_ = -1;
    uint64_t lru_clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t cached_tokens_reused_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace r9700::codecs::qwen3vl

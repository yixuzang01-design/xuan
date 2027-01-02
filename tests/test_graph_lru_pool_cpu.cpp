#include "r9700/graph_lru_pool.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using r9700::GraphExecLruPool;
using r9700::GraphPoolKey;
using r9700::GraphPoolKeyHash;
using r9700::GraphPoolStats;
using r9700::GraphRunner;

GraphPoolKey make_key(uint64_t shape, uint64_t epoch, uint32_t flags = 0, uint32_t aux = 0) {
    GraphPoolKey k{};
    k.shape_hash = shape;
    k.arena_epoch_digest = epoch;
    k.variant_flags = flags;
    k.aux_id = aux;
    return k;
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __func__ << ": " << (msg) << "\n";           \
            return false;                                                          \
        }                                                                          \
    } while (0)

bool test_hits_misses_and_lru_eviction() {
    GraphExecLruPool pool(/*max_entries=*/3, /*allow_capture=*/true);
    CHECK(pool.capacity() == 3, "initial capacity should be 3");
    CHECK(pool.allow_capture(), "allow_capture should be true");
    CHECK(pool.empty(), "pool should start empty");

    const auto k1 = make_key(0x101, 0xA001, 1, 0);
    const auto k2 = make_key(0x102, 0xA001, 1, 0);
    const auto k3 = make_key(0x103, 0xA001, 2, 0);
    const auto k4 = make_key(0x104, 0xA001, 2, 1);

    CHECK(pool.find(k1) == nullptr, "miss on empty pool");
    auto st = pool.stats();
    CHECK(st.hits == 0 && st.misses == 1, "miss count should be 1");

    GraphRunner* r1 = pool.emplace(k1, GraphRunner{});
    GraphRunner* r2 = pool.emplace(k2, GraphRunner{});
    GraphRunner* r3 = pool.emplace(k3, GraphRunner{});
    CHECK(r1 != nullptr && r2 != nullptr && r3 != nullptr, "emplace should succeed");
    CHECK(pool.size() == 3, "size should be 3");

    // Access k1 -> promotes k1 to MRU; LRU order is now k1 (MRU), k3, k2 (LRU).
    GraphRunner* hit1 = pool.find(k1);
    CHECK(hit1 == r1, "find(k1) should return same runner pointer");
    CHECK(pool.find(k3) == r3, "find(k3) should hit");
    // LRU order: k3 (MRU), k1, k2 (LRU). Inserting k4 must evict k2.
    GraphRunner* r4 = pool.emplace(k4, GraphRunner{});
    CHECK(r4 != nullptr, "emplace(k4) should succeed");
    CHECK(pool.size() == 3, "size should remain 3 after eviction");

    CHECK(pool.find(k2) == nullptr, "k2 should have been evicted as LRU");
    CHECK(pool.find(k1) == r1, "k1 should still be present");
    CHECK(pool.find(k3) == r3, "k3 should still be present");
    CHECK(pool.find(k4) == r4, "k4 should be present");

    // Replacing existing key should not evict others.
    GraphRunner* r1_rep = pool.emplace(k1, GraphRunner{});
    CHECK(r1_rep == r1, "emplace on existing key should reuse entry slot");
    CHECK(pool.size() == 3, "size should remain 3 after replace");

    st = pool.stats();
    CHECK(st.hits == 5, "expected 5 hits");
    CHECK(st.misses == 2, "expected 2 misses");
    CHECK(st.evictions == 1, "expected 1 eviction");
    CHECK(st.live_entries == 3, "expected 3 live entries");
    CHECK(st.capacity == 3, "expected capacity 3");
    return true;
}

bool test_allow_capture_false_eager_passthrough() {
    GraphExecLruPool pool(/*max_entries=*/4, /*allow_capture=*/false);
    CHECK(!pool.allow_capture(), "allow_capture should be false");

    const auto k1 = make_key(0x201, 0xB001);
    CHECK(pool.emplace(k1, GraphRunner{}) == nullptr, "emplace must return nullptr when allow_capture=false");
    CHECK(pool.empty(), "pool must remain empty when allow_capture=false");
    CHECK(pool.find(k1) == nullptr, "find must return nullptr when allow_capture=false");
    CHECK(pool.stats().misses == 1 && pool.stats().hits == 0, "miss recorded on eager pass-through");

    // Enable capture, populate, then disable -> must clear cached entries and increment invalidations.
    pool.set_allow_capture(true);
    CHECK(pool.emplace(k1, GraphRunner{}) != nullptr, "emplace should succeed after enabling capture");
    CHECK(pool.size() == 1, "size should be 1");
    CHECK(pool.find(k1) != nullptr, "find should hit when capture enabled");

    pool.set_allow_capture(false);
    CHECK(!pool.allow_capture(), "allow_capture should be false again");
    CHECK(pool.empty(), "disabling allow_capture must clear existing entries");
    CHECK(pool.find(k1) == nullptr, "find must return nullptr after disabling capture");
    CHECK(pool.emplace(k1, GraphRunner{}) == nullptr, "emplace must return nullptr after disabling capture");
    CHECK(pool.stats().invalidations == 1, "disabling capture should count 1 invalidation");
    return true;
}

bool test_epoch_invalidation_anti_uaf() {
    GraphExecLruPool pool(/*max_entries=*/8, /*allow_capture=*/true);

    const uint64_t epoch_a = 0x1111222233334444ULL;
    const uint64_t epoch_b = 0x5555666677778888ULL;
    const uint64_t epoch_c = 0x9999AAAABBBBCCCCULL;

    const auto ka1 = make_key(1, epoch_a, 0, 0);
    const auto ka2 = make_key(2, epoch_a, 1, 0);
    const auto kb1 = make_key(1, epoch_b, 0, 0);
    const auto kc1 = make_key(3, epoch_c, 0, 1);

    CHECK(pool.emplace(ka1, GraphRunner{}) != nullptr, "emplace ka1");
    CHECK(pool.emplace(ka2, GraphRunner{}) != nullptr, "emplace ka2");
    CHECK(pool.emplace(kb1, GraphRunner{}) != nullptr, "emplace kb1");
    CHECK(pool.emplace(kc1, GraphRunner{}) != nullptr, "emplace kc1");
    CHECK(pool.size() == 4, "size should be 4");

    // Invalidate matching stale epoch_b (1 entry removed)
    const size_t rem_match = pool.invalidate_matching_epoch(epoch_b);
    CHECK(rem_match == 1, "invalidate_matching_epoch(epoch_b) should remove 1 entry");
    CHECK(pool.size() == 3, "size should be 3");
    CHECK(pool.find(kb1) == nullptr, "kb1 must be gone");
    CHECK(pool.find(ka1) != nullptr, "ka1 must remain");
    CHECK(pool.find(kc1) != nullptr, "kc1 must remain");

    // Invalidate mismatching epoch relative to current epoch_a (removes kc1)
    const size_t rem_mismatch = pool.invalidate_mismatching_epoch(epoch_a);
    CHECK(rem_mismatch == 1, "invalidate_mismatching_epoch(epoch_a) should remove 1 entry");
    CHECK(pool.size() == 2, "size should be 2");
    CHECK(pool.find(kc1) == nullptr, "kc1 must be gone");
    CHECK(pool.find(ka1) != nullptr && pool.find(ka2) != nullptr, "epoch_a entries must survive");

    // Erase single key
    CHECK(pool.erase(ka1), "erase(ka1) should return true");
    CHECK(!pool.erase(ka1), "second erase(ka1) should return false");
    CHECK(pool.size() == 1, "size should be 1");

    // Clear remaining
    pool.clear();
    CHECK(pool.empty(), "pool should be empty after clear");
    const auto st = pool.stats();
    CHECK(st.invalidations == 4, "expected 4 total invalidations (1+1+1+1)");
    return true;
}

bool test_set_capacity_shrink_and_zero() {
    GraphExecLruPool pool(/*max_entries=*/5, /*allow_capture=*/true);
    std::vector<GraphPoolKey> keys;
    for (uint32_t i = 0; i < 5; ++i) {
        keys.push_back(make_key(0x500 + i, 0xE001, 0, i));
        CHECK(pool.emplace(keys.back(), GraphRunner{}) != nullptr, "emplace key");
    }
    // MRU -> LRU: 4, 3, 2, 1, 0. Touch 0 and 1 so MRU -> LRU becomes: 1, 0, 4, 3, 2.
    CHECK(pool.find(keys[0]) != nullptr, "touch key 0");
    CHECK(pool.find(keys[1]) != nullptr, "touch key 1");

    // Shrink capacity from 5 -> 2: must evict 2, 3, 4 and retain 1, 0.
    pool.set_capacity(2);
    CHECK(pool.capacity() == 2 && pool.size() == 2, "size and capacity should be 2");
    CHECK(pool.stats().evictions == 3, "shrink 5->2 should evict 3 entries");
    CHECK(pool.find(keys[0]) != nullptr, "key 0 should survive shrink");
    CHECK(pool.find(keys[1]) != nullptr, "key 1 should survive shrink");
    CHECK(pool.find(keys[2]) == nullptr, "key 2 should be evicted");
    CHECK(pool.find(keys[3]) == nullptr, "key 3 should be evicted");
    CHECK(pool.find(keys[4]) == nullptr, "key 4 should be evicted");

    // Shrink capacity to 0 -> evicts all and disables caching.
    pool.set_capacity(0);
    CHECK(pool.empty(), "capacity 0 must evict all entries");
    CHECK(pool.stats().evictions == 5, "total evictions should be 5");
    CHECK(pool.emplace(keys[0], GraphRunner{}) == nullptr, "emplace with capacity 0 returns nullptr");
    CHECK(pool.find(keys[0]) == nullptr, "find with capacity 0 returns nullptr");

    // Grow capacity back to 2 -> caching works again.
    pool.set_capacity(2);
    CHECK(pool.emplace(keys[0], GraphRunner{}) != nullptr, "emplace after regrow should succeed");
    CHECK(pool.size() == 1, "size should be 1 after regrow");
    return true;
}

bool test_key_hash_distinguishes_fields() {
    GraphPoolKeyHash hasher{};
    const auto k0 = make_key(10, 20, 1, 0);
    const auto k1 = make_key(11, 20, 1, 0);
    const auto k2 = make_key(10, 21, 1, 0);
    const auto k3 = make_key(10, 20, 2, 0);
    const auto k4 = make_key(10, 20, 1, 1);
    CHECK(hasher(k0) != hasher(k1), "shape_hash should affect hash");
    CHECK(hasher(k0) != hasher(k2), "arena_epoch_digest should affect hash");
    CHECK(hasher(k0) != hasher(k3), "variant_flags should affect hash");
    CHECK(hasher(k0) != hasher(k4), "aux_id should affect hash");
    return true;
}

} // namespace

int main() {
    if (!test_hits_misses_and_lru_eviction()) return 1;
    if (!test_allow_capture_false_eager_passthrough()) return 1;
    if (!test_epoch_invalidation_anti_uaf()) return 1;
    if (!test_set_capacity_shrink_and_zero()) return 1;
    if (!test_key_hash_distinguishes_fields()) return 1;
    std::cout << "[PASS] test_graph_lru_pool_cpu (5/5 suites passed)\n";
    return 0;
}

// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_pools.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Tests for rt_page_pool.{h,cpp} and rt_snapshot_store.{h,cpp}. PROPOSED.
//
// Generation wrap-to-retire is exercised at the end of this file through the
// RT_TESTING-only debug_set_generation hooks (run_tests.sh defines RT_TESTING).
#include "../rt_page_pool.h"
#include "../rt_sha256.h"
#include "../rt_snapshot_store.h"
#include "rt_test.h"

using namespace rt;

namespace {

constexpr uint64_t kFloats = 8;

struct Counts {
    uint32_t free, used, pinned, host_free;
};

bool counts_are(const PagePool& p, Counts c) {
    bool ok = p.free_count() == c.free && p.used_count() == c.used && p.pinned_count() == c.pinned &&
              p.host_free_count() == c.host_free;
    if (!ok) {
        std::fprintf(stderr, "  counts free=%u used=%u pinned=%u host_free=%u, want %u %u %u %u\n",
                     p.free_count(), p.used_count(), p.pinned_count(), p.host_free_count(), c.free,
                     c.used, c.pinned, c.host_free);
    }
    return ok;
}

void fill(float* d, uint64_t n, float base) {
    for (uint64_t i = 0; i < n; ++i) d[i] = base + float(i);
}

bool holds(const float* d, uint64_t n, float base) {
    for (uint64_t i = 0; i < n; ++i) {
        if (d[i] != base + float(i)) return false;
    }
    return true;
}

bool zeros(const float* d, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        if (d[i] != 0.0f) return false;
    }
    return true;
}

}  // namespace

// ================================================================ PagePool

RT_TEST(pool_initial_state) {
    PagePool p(4, 2, kFloats);
    CHECK(p.page_count() == 4);
    CHECK(p.page_floats() == kFloats);
    CHECK(counts_are(p, {4, 0, 0, 2}));
}

RT_TEST(pool_alloc_zero_and_generations) {
    PagePool p(4, 0, kFloats);
    CHECK(p.alloc(0).empty());
    CHECK(counts_are(p, {4, 0, 0, 0}));
    auto a = p.alloc(4);
    CHECK(a.size() == 4);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(a[i].generation != 0);
        for (uint32_t j = i + 1; j < 4; ++j) CHECK(a[i].index != a[j].index);
        p.check(a[i]);
    }
    CHECK(counts_are(p, {0, 4, 0, 0}));
    CHECK(p.alloc(0).empty());  // zero count succeeds on a full pool
}

RT_TEST(pool_alloc_all_or_nothing) {
    PagePool p(4, 0, kFloats);
    auto a = p.alloc(3);
    CHECK_FAILS(p.alloc(2), RT_OUT_OF_PAGES);
    CHECK(counts_are(p, {1, 3, 0, 0}));
    for (auto r : a) p.check(r);
    auto b = p.alloc(1);
    CHECK(counts_are(p, {0, 4, 0, 0}));
    CHECK_FAILS(p.alloc(1), RT_OUT_OF_PAGES);
    CHECK_FAILS(p.alloc(0xFFFFFFFFu), RT_OUT_OF_PAGES);
    CHECK(counts_are(p, {0, 4, 0, 0}));
}

RT_TEST(pool_empty_pool) {
    PagePool p(0, 0, kFloats);
    CHECK(p.alloc(0).empty());
    CHECK_FAILS(p.alloc(1), RT_OUT_OF_PAGES);
    CHECK_FAILS(p.check({0, 1}), RT_STALE_REF);
    CHECK(counts_are(p, {0, 0, 0, 0}));
}

RT_TEST(pool_zero_fill_on_alloc_and_realloc) {
    PagePool p(1, 0, kFloats);
    auto a = p.alloc(1);
    CHECK(zeros(p.data(a[0]), kFloats));
    fill(p.data(a[0]), kFloats, 3.0f);
    p.free(a.data(), 1);
    auto b = p.alloc(1);
    CHECK(b[0].index == a[0].index);
    CHECK(b[0].generation != a[0].generation);
    CHECK(zeros(p.data(b[0]), kFloats));
}

RT_TEST(pool_stale_after_free) {
    PagePool p(2, 1, kFloats);
    auto a = p.alloc(2);
    rt_page_ref old = a[0];
    p.free(&old, 1);
    CHECK(counts_are(p, {1, 1, 0, 1}));
    CHECK_FAILS(p.check(old), RT_STALE_REF);
    CHECK_FAILS(p.data(old), RT_STALE_REF);
    CHECK_FAILS(p.free(&old, 1), RT_STALE_REF);
    CHECK_FAILS(p.copy(old, a[1]), RT_STALE_REF);
    CHECK_FAILS(p.copy(a[1], old), RT_STALE_REF);
    CHECK_FAILS(p.spill(old), RT_STALE_REF);
    CHECK_FAILS(p.pin({old}), RT_STALE_REF);
    CHECK_FAILS(p.unpin({old}), RT_STALE_REF);
    // The slot is reused with a new generation; the old ref stays stale.
    auto b = p.alloc(1);
    CHECK(b[0].index == old.index);
    CHECK_FAILS(p.check(old), RT_STALE_REF);
    p.check(b[0]);
    CHECK(counts_are(p, {0, 2, 0, 1}));
}

RT_TEST(pool_unknown_refs_are_stale) {
    PagePool p(2, 1, kFloats);
    auto a = p.alloc(1);
    CHECK_FAILS(p.check({a[0].index, 0}), RT_STALE_REF);           // generation 0
    CHECK_FAILS(p.check({a[0].index, a[0].generation + 1}), RT_STALE_REF);
    CHECK_FAILS(p.check({2, 1}), RT_STALE_REF);                    // index out of range
    CHECK_FAILS(p.check({0xFFFFFFFFu, 1}), RT_STALE_REF);
    CHECK_FAILS(p.check({1, 1}), RT_STALE_REF);                    // never allocated
}

RT_TEST(pool_spill_restore_roundtrip) {
    PagePool p(2, 2, kFloats);
    auto a = p.alloc(1);
    fill(p.data(a[0]), kFloats, 10.0f);
    rt_host_ref h = p.spill(a[0]);
    CHECK(h.generation != 0);
    CHECK(counts_are(p, {2, 0, 0, 1}));
    CHECK_FAILS(p.check(a[0]), RT_STALE_REF);  // device ref stale after spill
    CHECK_FAILS(p.spill(a[0]), RT_STALE_REF);

    // Dirty the freed device slot so restore must carry host data, not reuse.
    auto d = p.alloc(1);
    fill(p.data(d[0]), kFloats, 99.0f);
    p.free(d.data(), 1);
    CHECK(counts_are(p, {2, 0, 0, 1}));

    rt_page_ref r = p.restore(h);
    CHECK(counts_are(p, {1, 1, 0, 2}));
    p.check(r);
    CHECK(holds(p.data(r), kFloats, 10.0f));
    CHECK(!(r.index == a[0].index && r.generation == a[0].generation));
    CHECK_FAILS(p.check(a[0]), RT_STALE_REF);
    // Host ref stale after restore.
    CHECK_FAILS(p.restore(h), RT_STALE_REF);
    CHECK(counts_are(p, {1, 1, 0, 2}));
}

RT_TEST(pool_restore_stale_host_refs) {
    PagePool p(2, 1, kFloats);
    CHECK_FAILS(p.restore({0, 0}), RT_STALE_REF);
    CHECK_FAILS(p.restore({0, 1}), RT_STALE_REF);  // slot unused
    CHECK_FAILS(p.restore({1, 1}), RT_STALE_REF);  // out of range
    auto a = p.alloc(1);
    rt_host_ref h = p.spill(a[0]);
    CHECK_FAILS(p.restore({h.slot, h.generation + 1}), RT_STALE_REF);
    rt_page_ref r = p.restore(h);
    // Reusing the host slot gives a new generation; the first host ref stays stale.
    rt_host_ref h2 = p.spill(r);
    CHECK(h2.slot == h.slot && h2.generation != h.generation);
    CHECK_FAILS(p.restore(h), RT_STALE_REF);
    p.restore(h2);
    CHECK(counts_are(p, {1, 1, 0, 1}));
}

RT_TEST(pool_spill_without_host_slot) {
    PagePool p(2, 1, kFloats);
    auto a = p.alloc(2);
    fill(p.data(a[1]), kFloats, 5.0f);
    rt_host_ref h = p.spill(a[0]);
    CHECK_FAILS(p.spill(a[1]), RT_OUT_OF_PAGES);
    p.check(a[1]);  // untouched on failure
    CHECK(holds(p.data(a[1]), kFloats, 5.0f));
    CHECK(counts_are(p, {1, 1, 0, 0}));
    (void)h;
}

RT_TEST(pool_restore_without_device_page) {
    PagePool p(1, 1, kFloats);
    auto a = p.alloc(1);
    fill(p.data(a[0]), kFloats, 7.0f);
    rt_host_ref h = p.spill(a[0]);
    auto b = p.alloc(1);
    CHECK_FAILS(p.restore(h), RT_OUT_OF_PAGES);
    CHECK(counts_are(p, {0, 1, 0, 0}));
    p.free(b.data(), 1);
    rt_page_ref r = p.restore(h);  // host ref still valid after the failed restore
    CHECK(holds(p.data(r), kFloats, 7.0f));
    CHECK(counts_are(p, {0, 1, 0, 1}));
}

RT_TEST(pool_spill_pinned_is_busy) {
    PagePool p(1, 1, kFloats);
    auto a = p.alloc(1);
    p.pin(a);
    CHECK_FAILS(p.spill(a[0]), RT_BUSY);
    CHECK(counts_are(p, {0, 1, 1, 1}));
    p.unpin(a);
    p.spill(a[0]);
    CHECK(counts_are(p, {1, 0, 0, 0}));
}

RT_TEST(pool_copy) {
    PagePool p(3, 0, kFloats);
    auto a = p.alloc(3);
    fill(p.data(a[0]), kFloats, 1.0f);
    fill(p.data(a[1]), kFloats, 50.0f);
    p.copy(a[0], a[1]);
    CHECK(holds(p.data(a[1]), kFloats, 1.0f));
    CHECK(holds(p.data(a[0]), kFloats, 1.0f));

    CHECK_FAILS(p.copy(a[0], a[0]), RT_INVALID_ARGUMENT);

    fill(p.data(a[2]), kFloats, 30.0f);
    p.pin({a[0]});
    CHECK_FAILS(p.copy(a[0], a[2]), RT_BUSY);  // pinned src
    CHECK(holds(p.data(a[2]), kFloats, 30.0f));
    p.unpin({a[0]});
    p.pin({a[2]});
    CHECK_FAILS(p.copy(a[0], a[2]), RT_BUSY);  // pinned dst
    CHECK(holds(p.data(a[2]), kFloats, 30.0f));
    p.unpin({a[2]});

    rt_page_ref gone = a[1];
    p.free(&gone, 1);
    CHECK_FAILS(p.copy(gone, a[2]), RT_STALE_REF);
    CHECK_FAILS(p.copy(a[2], gone), RT_STALE_REF);
    CHECK_FAILS(p.copy({0, 0}, a[2]), RT_STALE_REF);
    CHECK(counts_are(p, {1, 2, 0, 0}));
}

RT_TEST(pool_free_validates_all_first) {
    PagePool p(4, 0, kFloats);
    auto a = p.alloc(4);
    // Duplicate.
    rt_page_ref dup[] = {a[0], a[1], a[0]};
    CHECK_FAILS(p.free(dup, 3), RT_INVALID_ARGUMENT);
    CHECK(counts_are(p, {0, 4, 0, 0}));
    for (auto r : a) p.check(r);
    // Pinned page last in the list.
    p.pin({a[3]});
    rt_page_ref busy[] = {a[0], a[1], a[3]};
    CHECK_FAILS(p.free(busy, 3), RT_BUSY);
    CHECK(counts_are(p, {0, 4, 1, 0}));
    for (auto r : a) p.check(r);
    p.unpin({a[3]});
    // Stale ref last in the list.
    rt_page_ref stale[] = {a[0], {a[1].index, a[1].generation + 1}};
    CHECK_FAILS(p.free(stale, 2), RT_STALE_REF);
    CHECK(counts_are(p, {0, 4, 0, 0}));
    // NULL with a count; NULL with zero is a no-op.
    CHECK_FAILS(p.free(nullptr, 1), RT_INVALID_ARGUMENT);
    p.free(nullptr, 0);
    CHECK(counts_are(p, {0, 4, 0, 0}));
    // Then a valid batch frees everything.
    p.free(a.data(), 4);
    CHECK(counts_are(p, {4, 0, 0, 0}));
    for (auto r : a) CHECK_FAILS(p.check(r), RT_STALE_REF);
}

RT_TEST(pool_pin_all_or_nothing) {
    PagePool p(3, 0, kFloats);
    auto a = p.alloc(2);
    CHECK_FAILS(p.pin({a[0], a[1], {2, 1}}), RT_STALE_REF);
    CHECK(counts_are(p, {1, 2, 0, 0}));
    // Proof nothing was pinned: both pages can still be freed.
    rt_page_ref only = a[0];
    p.free(&only, 1);
    CHECK_FAILS(p.pin({a[1], a[0]}), RT_STALE_REF);
    CHECK(counts_are(p, {2, 1, 0, 0}));
    p.free(&a[1], 1);
    CHECK(counts_are(p, {3, 0, 0, 0}));
    p.pin({});
    p.unpin({});
}

RT_TEST(pool_pin_counts_stack) {
    PagePool p(2, 1, kFloats);
    auto a = p.alloc(2);
    p.pin({a[0]});
    p.pin({a[0], a[1]});
    CHECK(counts_are(p, {0, 2, 2, 1}));
    p.unpin({a[0]});
    CHECK(counts_are(p, {0, 2, 2, 1}));  // a[0] still pinned once
    CHECK_FAILS(p.free(&a[0], 1), RT_BUSY);
    p.unpin({a[0]});
    CHECK(counts_are(p, {0, 2, 1, 1}));
    p.free(&a[0], 1);
    CHECK(counts_are(p, {1, 1, 1, 1}));
    // Duplicate refs in one pin call stack too.
    p.pin({a[1], a[1]});
    p.unpin({a[1], a[1]});
    CHECK(counts_are(p, {1, 1, 1, 1}));
    p.unpin({a[1]});
    CHECK(counts_are(p, {1, 1, 0, 1}));
    // Unpinning more than pinned is rejected without changing any count.
    p.pin({a[1]});
    CHECK_FAILS(p.unpin({a[1], a[1]}), RT_INVALID_ARGUMENT);
    CHECK(counts_are(p, {1, 1, 1, 1}));
    p.unpin({a[1]});
    CHECK_FAILS(p.unpin({a[1]}), RT_INVALID_ARGUMENT);
    CHECK(counts_are(p, {1, 1, 0, 1}));
}

RT_TEST(pool_counters_through_lifecycle) {
    PagePool p(3, 2, kFloats);
    CHECK(counts_are(p, {3, 0, 0, 2}));
    auto a = p.alloc(3);
    CHECK(counts_are(p, {0, 3, 0, 2}));
    p.pin({a[2]});
    CHECK(counts_are(p, {0, 3, 1, 2}));
    rt_host_ref h0 = p.spill(a[0]);
    CHECK(counts_are(p, {1, 2, 1, 1}));
    rt_host_ref h1 = p.spill(a[1]);
    CHECK(counts_are(p, {2, 1, 1, 0}));
    rt_page_ref r0 = p.restore(h0);
    CHECK(counts_are(p, {1, 2, 1, 1}));
    p.copy(r0, p.alloc(1)[0]);
    CHECK(counts_are(p, {0, 3, 1, 1}));
    CHECK_FAILS(p.restore(h1), RT_OUT_OF_PAGES);
    CHECK(counts_are(p, {0, 3, 1, 1}));
    p.unpin({a[2]});
    CHECK(counts_are(p, {0, 3, 0, 1}));
    p.free(&a[2], 1);
    CHECK(counts_are(p, {1, 2, 0, 1}));
    p.restore(h1);
    CHECK(counts_are(p, {0, 3, 0, 2}));
}

// ================================================================ SnapshotStore

RT_TEST(snap_initial_and_alloc_all_or_nothing) {
    SnapshotStore s(3, kFloats);
    CHECK(s.count() == 3 && s.floats_per_snapshot() == kFloats && s.free_count() == 3);
    CHECK(s.alloc(0).empty());
    auto a = s.alloc(2);
    CHECK(a.size() == 2 && a[0].index != a[1].index && a[0].generation && a[1].generation);
    CHECK(s.free_count() == 1);
    CHECK_FAILS(s.alloc(2), RT_OUT_OF_PAGES);
    CHECK(s.free_count() == 1);
    for (auto r : a) s.check(r);
    s.alloc(1);
    CHECK(s.free_count() == 0);
    CHECK_FAILS(s.alloc(1), RT_OUT_OF_PAGES);
    CHECK(s.alloc(0).empty());
}

RT_TEST(snap_empty_store) {
    SnapshotStore s(0, kFloats);
    CHECK_FAILS(s.alloc(1), RT_OUT_OF_PAGES);
    CHECK_FAILS(s.check({0, 1}), RT_STALE_REF);
}

RT_TEST(snap_zero_fill_on_realloc) {
    SnapshotStore s(1, kFloats);
    auto a = s.alloc(1);
    CHECK(zeros(s.data(a[0]), kFloats));
    fill(s.data(a[0]), kFloats, 4.0f);
    s.free(a.data(), 1);
    auto b = s.alloc(1);
    CHECK(b[0].index == a[0].index && b[0].generation != a[0].generation);
    CHECK(zeros(s.data(b[0]), kFloats));
}

RT_TEST(snap_stale_refs) {
    SnapshotStore s(2, kFloats);
    auto a = s.alloc(1);
    rt_snapshot_ref old = a[0];
    s.free(&old, 1);
    CHECK(s.free_count() == 2);
    CHECK_FAILS(s.check(old), RT_STALE_REF);
    CHECK_FAILS(s.data(old), RT_STALE_REF);
    CHECK_FAILS(s.free(&old, 1), RT_STALE_REF);
    CHECK_FAILS(s.pin({old}), RT_STALE_REF);
    CHECK_FAILS(s.unpin({old}), RT_STALE_REF);
    CHECK_FAILS(s.check({0, 0}), RT_STALE_REF);
    CHECK_FAILS(s.check({2, 1}), RT_STALE_REF);
    CHECK_FAILS(s.check({0xFFFFFFFFu, 1}), RT_STALE_REF);
    auto b = s.alloc(1);
    CHECK(b[0].index == old.index);
    CHECK_FAILS(s.check(old), RT_STALE_REF);
}

RT_TEST(snap_free_validates_all_first) {
    SnapshotStore s(3, kFloats);
    auto a = s.alloc(3);
    rt_snapshot_ref dup[] = {a[0], a[1], a[1]};
    CHECK_FAILS(s.free(dup, 3), RT_INVALID_ARGUMENT);
    CHECK(s.free_count() == 0);
    s.pin({a[2]});
    rt_snapshot_ref busy[] = {a[0], a[2]};
    CHECK_FAILS(s.free(busy, 2), RT_BUSY);
    CHECK(s.free_count() == 0);
    s.unpin({a[2]});
    rt_snapshot_ref stale[] = {a[0], {a[1].index, a[1].generation + 1}};
    CHECK_FAILS(s.free(stale, 2), RT_STALE_REF);
    CHECK(s.free_count() == 0);
    CHECK_FAILS(s.free(nullptr, 1), RT_INVALID_ARGUMENT);
    s.free(nullptr, 0);
    for (auto r : a) s.check(r);
    s.free(a.data(), 3);
    CHECK(s.free_count() == 3);
}

RT_TEST(snap_pin_all_or_nothing_and_stacking) {
    SnapshotStore s(2, kFloats);
    auto a = s.alloc(1);
    CHECK_FAILS(s.pin({a[0], {1, 1}}), RT_STALE_REF);
    s.free(a.data(), 1);  // would be RT_BUSY if the failed pin had pinned a[0]
    auto b = s.alloc(2);
    s.pin({b[0]});
    s.pin({b[0], b[0]});
    s.unpin({b[0], b[0]});
    CHECK_FAILS(s.free(&b[0], 1), RT_BUSY);
    CHECK_FAILS(s.unpin({b[0], b[0]}), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.free(&b[0], 1), RT_BUSY);  // failed unpin released nothing
    s.unpin({b[0]});
    CHECK_FAILS(s.unpin({b[0]}), RT_INVALID_ARGUMENT);
    s.free(&b[0], 1);
    CHECK(s.free_count() == 1);
}

RT_TEST_MAIN()


// ---- generation wrap-to-retire (needs -DRT_TESTING) ----
#ifdef RT_TESTING
namespace {
constexpr uint32_t kMax = 0xFFFFFFFFu;
}

RT_TEST(page_slot_retires_instead_of_wrapping) {
    rt::PagePool pool(2, 1, 4);
    pool.debug_set_generation(0, kMax - 2);
    auto a = pool.alloc(1);
    CHECK(a.size() == 1 && a[0].index == 0 && a[0].generation == kMax - 1);
    pool.free(a.data(), 1);               // kMax-1 -> kMax: next hand-out would wrap -> retired
    CHECK(pool.free_count() == 1);        // only slot 1 remains usable
    CHECK(pool.used_count() == 0);
    CHECK_FAILS(pool.check(a[0]), RT_STALE_REF);
    auto b = pool.alloc(1);
    CHECK(b[0].index == 1);               // retired slot 0 is never handed out again
    CHECK_FAILS(pool.alloc(1), RT_OUT_OF_PAGES);
    pool.free(b.data(), 1);
    CHECK(pool.free_count() == 1);
}

RT_TEST(page_slot_handing_out_max_generation_then_retires) {
    rt::PagePool pool(1, 0, 4);
    pool.debug_set_generation(0, kMax - 1);
    auto a = pool.alloc(1);
    CHECK(a[0].generation == kMax);       // kMax is a valid (non-zero) generation
    pool.check(a[0]);
    pool.free(a.data(), 1);               // generation already kMax -> retired
    CHECK(pool.free_count() == 0);
    CHECK_FAILS(pool.alloc(1), RT_OUT_OF_PAGES);
}

RT_TEST(spill_then_restore_retires_exhausted_host_slot) {
    rt::PagePool pool(2, 1, 4);
    pool.debug_set_host_generation(0, kMax - 2);
    auto a = pool.alloc(1);
    pool.data(a[0])[0] = 7.0f;
    rt_host_ref h = pool.spill(a[0]);
    CHECK(h.slot == 0 && h.generation == kMax - 1);
    CHECK(pool.host_free_count() == 0);
    rt_page_ref r = pool.restore(h);      // host slot released at kMax-1 -> kMax -> retired
    CHECK(pool.data(r)[0] == 7.0f);
    CHECK(pool.host_free_count() == 0);   // retired, not free
    CHECK_FAILS(pool.spill(r), RT_OUT_OF_PAGES);
}

RT_TEST(snapshot_slot_retires_instead_of_wrapping) {
    rt::SnapshotStore store(2, 3);
    store.debug_set_generation(1, kMax - 2);
    auto s = store.alloc(2);
    CHECK(s[1].index == 1 && s[1].generation == kMax - 1);
    store.free(s.data(), 2);
    CHECK(store.free_count() == 1);
    CHECK_FAILS(store.check(s[1]), RT_STALE_REF);
    auto t = store.alloc(1);
    CHECK(t[0].index == 0);
    CHECK_FAILS(store.alloc(1), RT_OUT_OF_PAGES);
}

RT_TEST(debug_hook_rejects_live_slots) {
    rt::PagePool pool(1, 1, 4);
    auto a = pool.alloc(1);
    CHECK_FAILS(pool.debug_set_generation(0, 5), RT_INVALID_ARGUMENT);
    CHECK_FAILS(pool.debug_set_generation(9, 5), RT_INVALID_ARGUMENT);
    pool.spill(a[0]);
    CHECK_FAILS(pool.debug_set_host_generation(0, 5), RT_INVALID_ARGUMENT);
}

// Packet SV-7, ONE_MIND.md §8.4.9. One corrupted byte, digest left as the write
// recorded it. The next checked read names the slot, the generation and both
// digests, in hex.
RT_TEST(corrupt_page_byte_is_refused_on_the_next_checked_read) {
    rt::PagePool pool(2, 0, 4);
    pool.set_content_check(true);
    auto a = pool.alloc(1);
    float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    pool.write_floats(a[0], in, 4);
    rt::digest_check_enabled() = false;
    float out[4] = {};
    pool.read_floats(a[0], out, 4);
    CHECK(out[0] == 1.0f && out[3] == 4.0f);
    pool.debug_corrupt_byte(a[0].index);
    pool.read_floats(a[0], out, 4);
    CHECK(out[0] != 1.0f);
    rt::digest_check_enabled() = true;
    rt::digest_check_ns() = 0;
    bool threw = false;
    try {
        pool.read_floats(a[0], out, 4);
    } catch (const rt::Failure& e) {
        threw = true;
        CHECK(e.status == RT_INTERNAL);
        const std::string m = e.what();
        CHECK(m.find("page content digest mismatch") != std::string::npos);
        CHECK(m.find("index=" + std::to_string(a[0].index)) != std::string::npos);
        CHECK(m.find("generation=" + std::to_string(a[0].generation)) != std::string::npos);
        CHECK(m.find("recorded=") != std::string::npos);
        CHECK(m.find("read=") != std::string::npos);
        const auto rec = m.find("recorded=");
        const auto rd = m.find("read=");
        CHECK(rec != std::string::npos && rd != std::string::npos && rd > rec);
        CHECK(m.compare(rec + 9, 64, std::string(64, '0')) != 0);
        auto hex64 = [](const std::string& s, size_t at) {
            if (at + 64 > s.size()) return false;
            for (size_t i = 0; i < 64; ++i) {
                const char c = s[at + i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            }
            return true;
        };
        CHECK(hex64(m, rec + 9));
        CHECK(hex64(m, rd + 5));
        CHECK(m.compare(rec + 9, 64, m, rd + 5, 64) != 0);
    }
    CHECK(threw);
    CHECK(rt::digest_check_ns() > 0);
    rt::digest_check_enabled() = false;
    rt::digest_check_ns() = 0;
}

RT_TEST(corrupt_snapshot_byte_is_refused_on_the_next_checked_read) {
    rt::SnapshotStore store(1, 4);
    store.set_content_check(true);
    auto s = store.alloc(1);
    float in[4] = {9.0f, 8.0f, 7.0f, 6.0f};
    store.write_floats(s[0], in, 4);
    store.debug_corrupt_byte(s[0].index);
    rt::digest_check_enabled() = true;
    bool threw = false;
    try {
        float out[4];
        store.read_floats(s[0], out, 4);
    } catch (const rt::Failure& e) {
        threw = true;
        const std::string m = e.what();
        CHECK(m.find("snapshot content digest mismatch") != std::string::npos);
        CHECK(m.find("index=" + std::to_string(s[0].index)) != std::string::npos);
        CHECK(m.find("generation=" + std::to_string(s[0].generation)) != std::string::npos);
        CHECK(m.find("recorded=") != std::string::npos && m.find("read=") != std::string::npos);
    }
    CHECK(threw);
    rt::digest_check_enabled() = false;
}

// Certifier, R15 (PR #48 audit). With content checking off, the default, no
// digest is computed on alloc, write or step commit, and a checked read does
// not hash: a corrupted byte is not seen. This is what keeps SV-7 off the
// decode path. Turning it on digests what is allocated, so the next
// corruption is refused.
RT_TEST(content_check_off_computes_no_digest_and_on_digests_what_is_live) {
    rt::PagePool pool(2, 0, 4);
    rt::SnapshotStore store(1, 4);
    auto a = pool.alloc(1);
    auto s = store.alloc(1);
    float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    pool.write_floats(a[0], in, 4);
    store.write_floats(s[0], in, 4);
    (void)pool.data(a[0]);
    (void)store.data(s[0]);
    pool.commit_open_digests();
    store.commit_open_digests();
    CHECK(pool.debug_digests_computed() == 0);
    CHECK(store.debug_digests_computed() == 0);
    pool.debug_corrupt_byte(a[0].index);
    store.debug_corrupt_byte(s[0].index);
    rt::digest_check_enabled() = true;
    rt::digest_check_ns() = 0;
    float out[4] = {};
    pool.read_floats(a[0], out, 4);
    store.read_floats(s[0], out, 4);
    CHECK(rt::digest_check_ns() == 0);
    pool.set_content_check(true);
    store.set_content_check(true);
    CHECK(pool.debug_digests_computed() == 1);
    CHECK(store.debug_digests_computed() == 1);
    pool.read_floats(a[0], out, 4);
    store.read_floats(s[0], out, 4);
    pool.debug_corrupt_byte(a[0].index);
    store.debug_corrupt_byte(s[0].index);
    CHECK_FAILS(pool.read_floats(a[0], out, 4), RT_INTERNAL);
    CHECK_FAILS(store.read_floats(s[0], out, 4), RT_INTERNAL);
    rt::digest_check_enabled() = false;
    rt::digest_check_ns() = 0;
}

// Packet SV-2, ONE_MIND.md §8.4.9. The source slab is immutable after the copy.
RT_TEST(copy_forward_makes_the_source_immutable) {
    rt::SnapshotStore store(2, 4);
    auto s = store.alloc(2);
    float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    store.write_floats(s[0], in, 4);
    store.copy_forward(s[0], s[1], 7);
    float out[4] = {};
    store.read_floats(s[1], out, 4);
    CHECK(out[0] == 1.0f && out[1] == 2.0f && out[2] == 3.0f && out[3] == 4.0f);
    bool threw = false;
    try {
        store.write_floats(s[0], in, 4);
    } catch (const rt::Failure& e) {
        threw = true;
        CHECK(e.status == RT_INVALID_ARGUMENT);
        const std::string m = e.what();
        CHECK(m.find("immutable checkpoint") != std::string::npos);
        CHECK(m.find("index=" + std::to_string(s[0].index)) != std::string::npos);
        CHECK(m.find("page_id=7") != std::string::npos);
    }
    CHECK(threw);
    store.read_floats(s[0], out, 4);
    CHECK(out[0] == 1.0f && out[3] == 4.0f);
}
#endif

// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_pools.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Tests for rt_page_pool.{h,cpp} and rt_snapshot_store.{h,cpp}. PROPOSED.
//
// Generation wrap-to-retire is exercised at the end of this file through the
// RT_TESTING-only debug_set_generation hooks (run_tests.sh defines RT_TESTING).
#include "../rt_page_pool.h"
#include "../rt_content_tag.h"
#include "../rt_snapshot_store.h"
#include "rt_test.h"

#include <set>
#include <string>
#include <vector>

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

// ---- outside audit 2026-12-19 (ONE_MIND.md 8.4.21) ----

// A pool whose bytes do not fit the address space is refused by name at construction. Before the fix
// page_count * page_floats * element size was multiplied unchecked: 2^32-1 pages of 2^62 floats wrapped to a
// small number and the pool was built with that many bytes behind refs that claimed far more.
RT_TEST(a_pool_whose_bytes_overflow_is_refused_by_name) {
    CHECK_FAILS(PagePool(0xFFFFFFFFu, 0, 1ull << 62), RT_INVALID_ARGUMENT);
    CHECK_FAILS(PagePool(4, 0, 1ull << 62), RT_INVALID_ARGUMENT);          // 2^64 bytes: the product wraps to 0
    CHECK_FAILS(PagePool(2, 0, 1ull << 61), RT_INVALID_ARGUMENT);          // 2^64 bytes at 4 bytes a float
    CHECK_FAILS(PagePool(1, 0, 1ull << 61), RT_INVALID_ARGUMENT);          // 2^63 bytes: above PTRDIFF_MAX
    CHECK_FAILS(PagePool(4, 0, 1ull << 62, true), RT_INVALID_ARGUMENT);    // bf16
    CHECK_FAILS(SnapshotStore(0xFFFFFFFFu, 1ull << 62), RT_INVALID_ARGUMENT);
    CHECK_FAILS(SnapshotStore(4, 1ull << 62), RT_INVALID_ARGUMENT);
    CHECK_FAILS(SnapshotStore(1, 1ull << 61), RT_INVALID_ARGUMENT);
    bool named = false;
    try {
        PagePool p(4, 0, 1ull << 62);
    } catch (const rt::Failure& e) {
        named = std::string(e.what()).find("PagePool") != std::string::npos;
        if (!named) std::fprintf(stderr, "  got: %s\n", e.what());
    }
    CHECK(named);
}

// checked_mul and checked_int (rt_internal.h): the two guards the pools and the executor size with.
RT_TEST(checked_mul_and_checked_int_refuse_what_does_not_fit) {
    CHECK(checked_mul(0, UINT64_MAX, "t") == 0);
    CHECK(checked_mul(UINT64_MAX, 1, "t") == UINT64_MAX);
    CHECK(checked_mul(1ull << 32, 1ull << 31, "t") == 1ull << 63);
    CHECK_FAILS(checked_mul(1ull << 32, 1ull << 32, "t"), RT_INVALID_ARGUMENT);
    CHECK_FAILS(checked_mul(UINT64_MAX, 2, "t"), RT_INVALID_ARGUMENT);
    CHECK(checked_int(0, "t") == 0);
    CHECK(checked_int(2147483647ull, "t") == 2147483647);
    CHECK_FAILS(checked_int(2147483648ull, "t"), RT_INVALID_ARGUMENT);
    CHECK_FAILS(checked_int(UINT64_MAX, "t"), RT_INVALID_ARGUMENT);
}

// A NULL buffer is refused by the pool itself, not only by the C ABI in front of it.
RT_TEST(a_null_buffer_is_refused_by_the_pool) {
    PagePool p(2, 0, kFloats);
    auto a = p.alloc(1);
    std::vector<float> buf(kFloats, 0.0f);
    CHECK_FAILS(p.read_floats(a[0], nullptr, kFloats), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.write_floats(a[0], nullptr, kFloats), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.read_raw(a[0], nullptr, kFloats * 4), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.write_raw(a[0], nullptr, kFloats * 4), RT_INVALID_ARGUMENT);
    SnapshotStore s(2, kFloats);
    auto r = s.alloc(1);
    CHECK_FAILS(s.read_floats(r[0], nullptr, kFloats), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.write_floats(r[0], nullptr, kFloats), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.read_raw(r[0], nullptr, kFloats * 4), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.write_raw(r[0], nullptr, kFloats * 4), RT_INVALID_ARGUMENT);
}

// check_free, check_copy and check_write_raw refuse what free, copy and write_raw refuse, and change nothing.
RT_TEST(the_pool_checks_refuse_what_the_calls_refuse_and_change_nothing) {
    PagePool p(3, 0, kFloats);
    auto a = p.alloc(3);
    fill(p.data(a[0]), kFloats, 1.0f);
    fill(p.data(a[1]), kFloats, 50.0f);
    const rt_page_ref stale{a[1].index, a[1].generation + 1};
    const rt_page_ref dup[] = {a[0], a[1], a[0]};
    CHECK_FAILS(p.check_free(dup, 3), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.check_free(&stale, 1), RT_STALE_REF);
    CHECK_FAILS(p.check_free(nullptr, 1), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.check_copy(a[0], a[0]), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.check_copy(stale, a[0]), RT_STALE_REF);
    CHECK_FAILS(p.check_copy(a[0], stale), RT_STALE_REF);
    p.pin({a[2]});
    CHECK_FAILS(p.check_free(a.data(), 3), RT_BUSY);
    CHECK_FAILS(p.check_copy(a[0], a[2]), RT_BUSY);
    CHECK_FAILS(p.check_copy(a[2], a[0]), RT_BUSY);
    p.unpin({a[2]});
    std::vector<uint8_t> raw(kFloats * 4, 0);
    CHECK_FAILS(p.check_write_raw(nullptr, raw.size()), RT_INVALID_ARGUMENT);
    CHECK_FAILS(p.check_write_raw(raw.data(), raw.size() - 1), RT_INVALID_ARGUMENT);
    // Calls that would pass are passed, and nothing has moved.
    p.check_free(a.data(), 3);
    p.check_copy(a[0], a[1]);
    p.check_write_raw(raw.data(), raw.size());
    CHECK(counts_are(p, {0, 3, 0, 0}));
    CHECK(holds(p.data(a[0]), kFloats, 1.0f));
    CHECK(holds(p.data(a[1]), kFloats, 50.0f));
    for (auto r : a) p.check(r);

    SnapshotStore s(3, kFloats);
    auto r = s.alloc(2);
    const rt_snapshot_ref sstale{r[0].index, r[0].generation + 1};
    const rt_snapshot_ref sdup[] = {r[0], r[0]};
    CHECK_FAILS(s.check_free(sdup, 2), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.check_free(&sstale, 1), RT_STALE_REF);
    CHECK_FAILS(s.check_write(sstale), RT_STALE_REF);
    s.pin({r[1]});
    CHECK_FAILS(s.check_free(r.data(), 2), RT_BUSY);
    CHECK_FAILS(s.check_write(r[1]), RT_BUSY);
    s.unpin({r[1]});
    CHECK_FAILS(s.check_write_raw(nullptr, raw.size()), RT_INVALID_ARGUMENT);
    CHECK_FAILS(s.check_write_raw(raw.data(), raw.size() + 1), RT_INVALID_ARGUMENT);
    s.check_free(r.data(), 2);
    s.check_write(r[0]);
    s.check_write_raw(raw.data(), raw.size());
    CHECK(s.free_count() == 1);
    for (auto x : r) s.check(x);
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

std::shared_ptr<const rt::ContentKey> test_key() {
    std::array<uint8_t, 32> k{};
    for (size_t i = 0; i < k.size(); ++i) k[i] = uint8_t(i);
    return std::make_shared<const rt::ContentKey>(k);
}

// The refusal of `read`, which must come; with checking on for this thread only while it runs.
template <typename Fn>
std::string refusal_of(const Fn& read) {
    std::string text;
    rt::digest_check_enabled() = true;
    rt::digest_check_ns() = 0;
    try {
        read();
    } catch (const rt::Failure& e) {
        CHECK(e.status == RT_INTERNAL);
        text = e.what();
    }
    rt::digest_check_enabled() = false;
    CHECK(!text.empty());
    CHECK(rt::digest_check_ns() > 0);
    rt::digest_check_ns() = 0;
    return text;
}

// No run of 16 hex digits: a refusal may not carry a tag (two tags under one nonce give away the hash key).
bool holds_no_tag(const std::string& s) {
    size_t run = 0;
    for (const char c : s) {
        run = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ? run + 1 : 0;
        if (run == 16) return false;
    }
    return true;
}

// Packet SV-7b, ONE_MIND.md §8.4.9. One byte is flipped in each of the four blocks of a page and of a snapshot,
// the tag left as the write recorded it. The next checked read names the kind, the slot, its generation and the
// one block, and an unchecked read does not refuse. The second snapshot is past the size at which the blocks are
// tagged on other threads.
template <typename Pool, typename Ref>
void flip_each_block(Pool& pool, Ref ref, const char* kind, uint64_t floats) {
    std::vector<float> in(floats), out(floats);
    for (uint64_t i = 0; i < floats; ++i) in[i] = float(i % 4096) * 0.5f;
    const uint64_t bytes = floats * 4;
    for (uint64_t b = 0; b < 4; ++b) {
        for (const uint64_t offset : {bytes / 4 * b, bytes / 4 * (b + 1) - 1}) {
            pool.write_floats(ref, in.data(), floats);
            rt::digest_check_enabled() = true;
            pool.read_floats(ref, out.data(), floats);
            rt::digest_check_enabled() = false;
            CHECK(out == in);
            pool.debug_corrupt_byte(ref.index, offset);
            pool.read_floats(ref, out.data(), floats);
            const std::string m = refusal_of([&] { pool.read_floats(ref, out.data(), floats); });
            CHECK(m.find(std::string(kind) + " content tag mismatch: the stored and the recomputed tag differ") == 0);
            CHECK(m.find("index=" + std::to_string(ref.index) + ",") != std::string::npos);
            CHECK(m.find("generation=" + std::to_string(ref.generation) + ",") != std::string::npos);
            CHECK(m.find("block=" + std::to_string(b) + ",") != std::string::npos);
            CHECK(holds_no_tag(m));
        }
    }
}

RT_TEST(a_flipped_byte_in_any_block_of_a_page_is_refused_by_name) {
    rt::PagePool pool(2, 0, 64);
    pool.set_content_key(test_key());
    pool.set_content_check(true);
    flip_each_block(pool, pool.alloc(2)[1], "page", 64);
}

RT_TEST(a_flipped_byte_in_any_block_of_a_snapshot_is_refused_by_name) {
    for (const uint64_t floats : {uint64_t(64), uint64_t(1) << 20}) {
        rt::SnapshotStore store(2, floats);
        store.set_content_key(test_key());
        store.set_content_check(true);
        flip_each_block(store, store.alloc(2)[1], "snapshot", floats);
    }
}

// Packet SV-7b. Every tag of every block is made under its own nonce, across writes, frees, new allocations,
// copies and the switch going off and on. Read from the slots after each of 10,000 writes.
RT_TEST(no_nonce_repeats_across_ten_thousand_writes) {
    const auto key = test_key();
    rt::PagePool pool(3, 1, 4);
    rt::SnapshotStore store(2, 4);
    pool.set_content_key(key);
    store.set_content_key(key);
    pool.set_content_check(true);
    store.set_content_check(true);
    auto pages = pool.alloc(2);
    auto snaps = store.alloc(2);
    std::set<rt::GmacNonce> seen;
    std::vector<uint64_t> last_page(3), last_snap(2);
    const auto collect = [&] {
        const auto take = [&](rt::ContentKind kind, uint32_t index, uint64_t now, uint64_t& last) {
            CHECK(now >= last);
            for (; last < now; ++last)
                for (uint32_t b = 0; b < rt::kContentBlocks; ++b)
                    CHECK(seen.insert(rt::content_nonce(kind, b, index, last + 1)).second);
        };
        for (uint32_t i = 0; i < 3; ++i) take(rt::ContentKind::kPage, i, pool.debug_tag_write(i), last_page[i]);
        for (uint32_t i = 0; i < 2; ++i) take(rt::ContentKind::kSnapshot, i, store.debug_tag_write(i), last_snap[i]);
    };
    float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (uint32_t w = 0; w < 10000; ++w) {
        in[0] = float(w);
        if (w % 2 == 0) pool.write_floats(pages[w / 2 % 2], in, 4);
        else store.write_floats(snaps[w / 2 % 2], in, 4);
        if (w % 97 == 0) {
            pool.free(pages.data(), 1);
            pages[0] = pool.alloc(1)[0];
            store.free(snaps.data(), 1);
            snaps[0] = store.alloc(1)[0];
        }
        if (w % 1009 == 0) {
            pool.set_content_check(false);
            pool.set_content_check(true);
            store.set_content_check(false);
            store.set_content_check(true);
        }
        collect();
    }
    const uint64_t tags = pool.debug_digests_computed() + store.debug_digests_computed();
    CHECK(tags > 10000);
    CHECK(seen.size() == tags * rt::kContentBlocks);
}

// The write number does not wrap: the slot's last one is used, and the next write is refused.
RT_TEST(a_used_up_write_number_is_refused_by_name) {
    rt::PagePool pool(1, 0, 4);
    pool.set_content_key(test_key());
    pool.set_content_check(true);
    const auto a = pool.alloc(1);
    const float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    pool.debug_set_tag_write(0, rt::kMaxTagWrites - 1);
    pool.write_floats(a[0], in, 4);
    CHECK(pool.debug_tag_write(0) == rt::kMaxTagWrites);
    std::string m;
    try {
        pool.write_floats(a[0], in, 4);
    } catch (const rt::Failure& e) {
        m = e.what();
    }
    CHECK(m.find("page content tag: the slot's write numbers are used up") == 0);
    CHECK(m.find("index=0") != std::string::npos);
    CHECK(pool.debug_tag_write(0) == rt::kMaxTagWrites);
}

RT_TEST(content_check_needs_a_key) {
    rt::PagePool pool(1, 0, 4);
    rt::SnapshotStore store(1, 4);
    CHECK_FAILS(pool.set_content_check(true), RT_INVALID_ARGUMENT);
    CHECK_FAILS(store.set_content_check(true), RT_INVALID_ARGUMENT);
    pool.set_content_key(test_key());
    pool.set_content_check(true);
    CHECK_FAILS(pool.set_content_key(test_key()), RT_BUSY);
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
    pool.commit_open_digests(a);
    store.commit_open_digests(s);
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
    pool.set_content_key(test_key());
    store.set_content_key(test_key());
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

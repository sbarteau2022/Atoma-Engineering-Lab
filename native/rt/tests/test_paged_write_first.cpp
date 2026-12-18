// Provenance: written in this repository, 2026-12-18, for PR-PAGED-5 (ONE_MIND.md section 6), arm W(P).
// Tests native/rt/rt_paged_write_first.h on the CPU: W's address arithmetic, the write-first order, the
// two planted faults refused by name, and PR-PAGED-3's scattered order. The pools are filled by rule
// (each element names its token, head, dimension and plane), so every right answer is known by
// arithmetic. The GPU kernels are checked on the M1 by scripts/bench/paged5_w.mm, not here.
#include "../rt_paged_write_first.h"
#include "rt_test.h"

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace rt;

namespace {

constexpr uint16_t kSentinel = 0x7FC0u;  // bf16 NaN, the fill of an unwritten row (bench_paged_sdpa.cpp)

// The element for token t, head h, dimension d, plane (0 K, 1 V): distinct for the sizes used here and
// never the sentinel.
uint16_t value(uint32_t t, uint32_t h, uint32_t d, uint32_t plane, const WriteFirstGeometry& g) {
    const uint32_t v = 1u + ((t * g.kv_heads + h) * g.head_dim + d) * 2u + plane;
    if (v >= kSentinel) throw std::logic_error("test sizes too large for distinct values");
    return static_cast<uint16_t>(v);
}

std::vector<uint16_t> token_rows(uint32_t t, uint32_t plane, const WriteFirstGeometry& g) {
    std::vector<uint16_t> r(size_t(g.kv_heads) * g.head_dim);
    for (uint32_t h = 0; h < g.kv_heads; ++h)
        for (uint32_t d = 0; d < g.head_dim; ++d) r[size_t(h) * g.head_dim + d] = value(t, h, d, plane, g);
    return r;
}

WriteFirstGeometry geometry(uint32_t P, uint32_t Hkv, uint32_t D) {
    // As bench_paged_sdpa.cpp builds a pool: slot at 64, 32 elements of tail.
    return {P, 64u + 2u * P * Hkv * D + 32u, 64u, Hkv, D};
}

// A pool of n pages, all sentinel, holding tokens [0, ctx) where `bt` puts them.
std::vector<uint16_t> pool_with(const WriteFirstGeometry& g, const std::vector<uint32_t>& bt, uint32_t n, uint32_t ctx) {
    std::vector<uint16_t> pool(size_t(n) * g.page_floats, kSentinel);
    for (uint32_t t = 0; t < ctx; ++t) {
        const auto k = token_rows(t, 0, g), v = token_rows(t, 1, g);
        wf_write_host(pool, g, {bt[t / g.page_tokens], t % g.page_tokens}, k.data(), v.data());
    }
    return pool;
}

bool refused_with(const std::function<void()>& f, const std::string& want) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        const std::string m = e.what();
        if (m.rfind("paged write-first: ", 0) == 0 && m.find(want) != std::string::npos) return true;
        std::fprintf(stderr, "  refused, but not with '%s': %s\n", want.c_str(), e.what());
        return false;
    }
    std::fprintf(stderr, "  not refused (wanted '%s')\n", want.c_str());
    return false;
}

// Runs the write-first step on the CPU for one layout and checks what PR-PAGED-5 asks of W.
void check_layout(uint32_t P, uint32_t ctx, bool scattered) {
    const auto g = geometry(P, 2, 8);
    const uint32_t blocks = wf_blocks(ctx + 1, P), n = blocks + 4;
    const auto bt = scattered ? wf_scattered_table(blocks, n) : wf_adjacent_table(blocks);
    auto pool = pool_with(g, bt, n, ctx);
    const auto before = pool;
    const auto target = wf_target(g, bt, ctx);
    wf_check(g, bt, n, ctx, target);
    // The new token's page is the last block's page (ctx is a multiple of P here, so its row is 0).
    CHECK(target.page == bt.back());
    CHECK(target.slot == ctx % P);
    // Before the write, the read of key ctx finds the sentinel: the write must come first.
    for (uint32_t h = 0; h < g.kv_heads; ++h)
        for (uint32_t plane = 0; plane < 2; ++plane) CHECK(pool[wf_read_row(g, bt, ctx, h, plane)] == kSentinel);
    const auto nk = token_rows(ctx, 0, g), nv = token_rows(ctx, 1, g);
    wf_write_host(pool, g, target, nk.data(), nv.data());
    // The write changed exactly the new token's 2 * Hkv * D elements.
    size_t changed = 0;
    for (size_t e = 0; e < pool.size(); ++e) changed += pool[e] != before[e];
    CHECK(changed == size_t(2) * g.kv_heads * g.head_dim);
    // One loop over all N keys through the table reads every token's rows, in order, the new one last.
    bool all = true;
    for (uint32_t i = 0; i <= ctx; ++i)
        for (uint32_t h = 0; h < g.kv_heads; ++h)
            for (uint32_t plane = 0; plane < 2; ++plane) {
                const uint64_t at = wf_read_row(g, bt, i, h, plane);
                for (uint32_t d = 0; d < g.head_dim; ++d) all = all && pool[at + d] == value(i, h, d, plane, g);
            }
    CHECK(all);
    // The same write again leaves the pool unchanged (every timed round does the same work).
    const auto once = pool;
    wf_write_host(pool, g, target, nk.data(), nv.data());
    CHECK(pool == once);
}

}  // namespace

RT_TEST(read_address_is_the_host_copy_address) {
    // bt[i / P] * page_floats + lane_base + (i % P) * row_stride names the row the host copy writes for
    // token i: page bt[i / P], row i % P.
    for (uint32_t P : {1u, 2u, 16u, 64u, 1024u}) {
        const auto g = geometry(P, 2, 256);
        const auto bt = wf_scattered_table(wf_blocks(5000, P), wf_blocks(5000, P) + 4);
        for (uint32_t i : {0u, 1u, P - 1, P, 2 * P + 1, 4096u, 4999u}) {
            if (i >= 5000) continue;
            for (uint32_t h = 0; h < 2; ++h) {
                CHECK(wf_read_row(g, bt, i, h, 0) == wf_k_row(g, bt[i / P], i % P, h));
                CHECK(wf_read_row(g, bt, i, h, 1) == wf_v_row(g, bt[i / P], i % P, h));
            }
        }
    }
}

RT_TEST(host_copy_offsets_match_the_executor) {
    // rt_mlx_model_executor.cpp: k_off = kv_s.base + slot_start * Hkv * D, v_off = kv_s.base + (P + slot_start) * Hkv * D
    // into the row of page blocks[b].index, and row h of a token at + h * D (rt_scatter_kv_rows).
    const auto g = geometry(64, 2, 256);
    const uint32_t page = 7, slot = 5, h = 1;
    CHECK(wf_k_row(g, page, slot, h) == uint64_t(page) * g.page_floats + 64 + uint64_t(slot) * 2 * 256 + 256);
    CHECK(wf_v_row(g, page, slot, h) == uint64_t(page) * g.page_floats + 64 + uint64_t(64 + slot) * 2 * 256 + 256);
}

RT_TEST(write_first_adjacent) {
    for (uint32_t P : {16u, 64u})
        for (uint32_t ctx : {64u, 128u, 256u}) check_layout(P, ctx, false);
    check_layout(16, 100, false);  // the new token mid-page
}

RT_TEST(write_first_scattered) {
    // ctx 64 at P 64 is left out: its pool of 6 pages has no scattering stride.
    for (uint32_t P : {16u, 64u})
        for (uint32_t ctx : {128u, 256u, 512u}) check_layout(P, ctx, true);
    check_layout(16, 100, true);
}

RT_TEST(planted_fault_wrong_slot_is_refused_by_name) {
    const auto g = geometry(64, 2, 8);
    const uint32_t ctx = 256, blocks = wf_blocks(ctx + 1, 64), n = blocks + 4;
    for (bool scattered : {false, true}) {
        const auto bt = scattered ? wf_scattered_table(blocks, n) : wf_adjacent_table(blocks);
        const auto t = wf_target(g, bt, ctx);
        CHECK(refused_with([&] { wf_check(g, bt, n, ctx, {t.page, t.slot + 1}); }, kWfWrongSlot));
        CHECK(refused_with([&] { wf_check(g, bt, n, ctx, {bt[blocks - 2], t.slot}); }, kWfWrongSlot));
        CHECK(refused_with([&] { wf_check(g, bt, n, ctx, {n - 1, t.slot}); }, kWfWrongSlot));
    }
}

RT_TEST(planted_fault_table_one_page_short_is_refused_by_name) {
    const auto g = geometry(64, 2, 8);
    const uint32_t ctx = 256, blocks = wf_blocks(ctx + 1, 64), n = blocks + 4;
    for (bool scattered : {false, true}) {
        auto bt = scattered ? wf_scattered_table(blocks, n) : wf_adjacent_table(blocks);
        const auto t = wf_target(g, bt, ctx);
        auto one_short = bt;
        one_short.pop_back();
        CHECK(refused_with([&] { wf_check(g, one_short, n, ctx, t); }, std::string(kWfTableShort) + ", one page short"));
        auto two_short = one_short;
        two_short.pop_back();
        CHECK(refused_with([&] { wf_check(g, two_short, n, ctx, t); }, kWfTableShort));
        CHECK(refused_with([&] { (void)wf_target(g, one_short, ctx); }, kWfTableShort));
    }
}

RT_TEST(other_refusals) {
    const auto g = geometry(64, 2, 8);
    const uint32_t ctx = 256, blocks = wf_blocks(ctx + 1, 64), n = blocks + 4;
    const auto bt = wf_adjacent_table(blocks);
    const auto t = wf_target(g, bt, ctx);
    wf_check(g, bt, n, ctx, t);  // the good case passes
    auto outside = bt;
    outside[1] = n;
    CHECK(refused_with([&] { wf_check(g, outside, n, ctx, t); }, "outside the pool"));
    auto twice = bt;
    twice[2] = twice[1];
    CHECK(refused_with([&] { wf_check(g, twice, n, ctx, t); }, "named by two blocks"));
    auto narrow = g;
    narrow.page_floats = g.slot_base + 2 * 64 * 2 * 8 - 1;
    CHECK(refused_with([&] { wf_check(narrow, bt, n, ctx, t); }, "layer slot exceeds page_floats"));
    for (uint32_t P : {0u, 3u, 48u, 2048u}) {
        auto odd = g;
        odd.page_tokens = P;
        CHECK(refused_with([&] { wf_check(odd, bt, n, ctx, t); }, "power of two"));
    }
    auto wide = g;
    wide.page_floats = 0x20000000u;
    CHECK(refused_with([&] { wf_check(wide, bt, n, ctx, t); }, "32-bit element addresses"));
}

RT_TEST(scatter_stride_is_pr_paged_3s) {
    for (uint32_t n = 0; n <= 4; ++n)
        CHECK(refused_with([&] { (void)wf_scatter_stride(n); }, "no scattering stride"));
    for (uint32_t n = 5; n <= 2100; ++n) {
        // PR-PAGED-3: the smallest s >= 3 coprime with n and not congruent to n - 1.
        uint32_t want = 0;
        for (uint32_t s = 3; s < n && want == 0; ++s)
            if (std::gcd(s, n) == 1 && s != n - 1) want = s;
        if (want == 0) {
            CHECK(refused_with([&] { (void)wf_scatter_stride(n); }, "no scattering stride"));
            continue;
        }
        CHECK(wf_scatter_stride(n) == want);
        const auto bt = wf_scattered_table(n - 4, n);
        std::vector<bool> seen(n, false);
        bool distinct = true, apart = true;
        for (size_t b = 0; b < bt.size(); ++b) {
            distinct = distinct && !seen[bt[b]];
            seen[bt[b]] = true;
            if (b + 1 < bt.size()) apart = apart && bt[b + 1] != bt[b] + 1 && bt[b] != bt[b + 1] + 1;
        }
        CHECK(distinct);
        CHECK(apart);
    }
}

RT_TEST(the_sittings_cells) {
    // The contexts and page sizes PR-PAGED-5 sits, over several head geometries (the sitting takes its own
    // from the tensors it loads).
    for (const auto& [Hkv, D] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 64}, {2, 256}, {8, 128}})
    for (uint32_t P : {16u, 64u})
        for (uint32_t ctx : {4096u, 8192u, 16384u, 32768u}) {
            const auto g = geometry(P, Hkv, D);
            const uint32_t blocks = wf_blocks(ctx + 1, P), n = blocks + 4;
            CHECK(blocks == ctx / P + 1);
            for (bool scattered : {false, true}) {
                const auto bt = scattered ? wf_scattered_table(blocks, n) : wf_adjacent_table(blocks);
                const auto t = wf_target(g, bt, ctx);
                wf_check(g, bt, n, ctx, t);
                CHECK(t.page == bt.back());
                CHECK(t.slot == 0);
            }
        }
}

int main() { return rt_test::run_all(); }

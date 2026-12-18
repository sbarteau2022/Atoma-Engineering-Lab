// Provenance: written in this repository, 2026-12-18, for PR-PAGED-5 (ONE_MIND.md section 6, frozen
// 2026-12-17), arm W(P). No source is carried; no sandbox/*/MANIFEST.sha256 lists this file.
// Consumers: scripts/bench/paged5_w.mm (the M1 sitting) and native/rt/tests/test_paged_write_first.cpp
// (the CPU test of the same arithmetic). Nothing on the served path includes it; PR-PAGED-5 decides that.
//
// The host side of W, the paged decode read that writes the new token first. Portable, no MLX, no Metal:
//   - the slot the new token is written to, and its refusal by name before any launch: a wrong slot
//     ("wrong slot") and a block table that does not reach the new token ("block table short");
//   - the write itself as the served executor's host copy does it today
//     (rt_mlx_model_executor.cpp, the committed-K/V write: k_off = base + slot * Hkv * D,
//     v_off = base + (P + slot) * Hkv * D, row h at + h * D), which W's GPU write must equal;
//   - W's read address, bt[i / P] * page_floats + lane_base + (i % P) * row_stride for every i in [0, N),
//     with lane_base = slot_base + plane * P * Hkv * D + h * D and row_stride = Hkv * D;
//   - PR-PAGED-3's scattered page order: block b in physical page (b * s) mod n.
// A page holds a layer's slot at slot_base: P rows of K (Hkv * D each), then P rows of V.
#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

// Names of the two planted faults PR-PAGED-5 requires refused before launch. Every refusal message
// of wf_check starts with "paged write-first: " and then one of these when it is one of them.
inline constexpr const char* kWfWrongSlot = "wrong slot";
inline constexpr const char* kWfTableShort = "block table short";

struct WriteFirstGeometry {
    uint32_t page_tokens = 0;  // P, a power of two in 1..1024 (W compiles it as a constant)
    uint32_t page_floats = 0;  // elements per page row of the pool
    uint32_t slot_base = 0;    // element offset of this layer's slot in a page
    uint32_t kv_heads = 0;     // Hkv
    uint32_t head_dim = 0;     // D
};

// The new token's slot: physical page and row in that page.
struct WriteFirstTarget {
    uint32_t page = 0;
    uint32_t slot = 0;
};

inline uint64_t wf_row_elems(const WriteFirstGeometry& g) { return uint64_t(g.kv_heads) * g.head_dim; }

// Element offset of the K row of head h for the token at row `slot` of physical page `page`.
inline uint64_t wf_k_row(const WriteFirstGeometry& g, uint32_t page, uint32_t slot, uint32_t h) {
    return uint64_t(page) * g.page_floats + g.slot_base + (uint64_t(slot) * g.kv_heads + h) * g.head_dim;
}
// Element offset of the V row: the V plane follows the P rows of K.
inline uint64_t wf_v_row(const WriteFirstGeometry& g, uint32_t page, uint32_t slot, uint32_t h) {
    return uint64_t(page) * g.page_floats + g.slot_base +
           (uint64_t(g.page_tokens + slot) * g.kv_heads + h) * g.head_dim;
}

// W's read address for key i, head h, plane 0 (K) or 1 (V), written as the kernel computes it.
inline uint64_t wf_read_row(const WriteFirstGeometry& g, const std::vector<uint32_t>& bt, uint32_t i, uint32_t h,
                            uint32_t plane) {
    const uint32_t P = g.page_tokens;
    const uint64_t lane_base = uint64_t(g.slot_base) + uint64_t(plane) * P * wf_row_elems(g) + uint64_t(h) * g.head_dim;
    const uint64_t row_stride = wf_row_elems(g);
    return uint64_t(bt.at(i / P)) * g.page_floats + lane_base + uint64_t(i % P) * row_stride;
}

// Blocks a sequence of n tokens needs.
inline uint32_t wf_blocks(uint32_t n, uint32_t page_tokens) {
    return static_cast<uint32_t>((uint64_t(n) + page_tokens - 1) / page_tokens);
}

// The new token (index ctx) sits in block ctx / P at row ctx % P.
inline WriteFirstTarget wf_target(const WriteFirstGeometry& g, const std::vector<uint32_t>& bt, uint32_t ctx) {
    if (g.page_tokens == 0) throw std::invalid_argument("paged write-first: page_tokens is 0");
    const uint32_t b = ctx / g.page_tokens;
    if (b >= bt.size()) {
        throw std::invalid_argument(std::string("paged write-first: ") + kWfTableShort + " (blocks=" +
                                    std::to_string(bt.size()) + ", needed=" + std::to_string(b + 1) +
                                    ", ctx=" + std::to_string(ctx) + ")");
    }
    return {bt[b], ctx % g.page_tokens};
}

// Every check W makes before launch. Throws std::invalid_argument naming what is wrong:
// the geometry, a table that does not reach the new token (kWfTableShort, "one page short" when it
// lacks exactly the last page), a table entry outside the pool or used twice, a pool past 32-bit
// element addresses, and a target that is not the new token's slot (kWfWrongSlot).
inline void wf_check(const WriteFirstGeometry& g, const std::vector<uint32_t>& bt, uint32_t pool_pages,
                     uint32_t ctx, const WriteFirstTarget& target) {
    auto fail = [](const std::string& why) { throw std::invalid_argument("paged write-first: " + why); };
    const uint32_t P = g.page_tokens;
    if (P == 0 || P > 1024 || (P & (P - 1)) != 0) {
        fail("page_tokens must be a power of two in 1..1024 (page_tokens=" + std::to_string(P) + ")");
    }
    if (g.kv_heads == 0 || g.head_dim == 0) fail("kv_heads and head_dim must be positive");
    const uint64_t slot_elems = 2ULL * P * wf_row_elems(g);
    if (uint64_t(g.slot_base) + slot_elems > g.page_floats) {
        fail("layer slot exceeds page_floats (slot_base=" + std::to_string(g.slot_base) +
             ", slot_elems=" + std::to_string(slot_elems) + ", page_floats=" + std::to_string(g.page_floats) + ")");
    }
    if (uint64_t(pool_pages) * g.page_floats > 0xFFFFFFFFull) {
        fail("pool exceeds 32-bit element addresses (pages=" + std::to_string(pool_pages) +
             ", page_floats=" + std::to_string(g.page_floats) + ")");
    }
    if (ctx == 0xFFFFFFFFu) fail("ctx leaves no index for the new token");
    const uint32_t need = wf_blocks(ctx + 1, P);
    if (bt.size() < need) {
        const uint64_t short_by = need - bt.size();
        fail(std::string(kWfTableShort) + (short_by == 1 ? ", one page short" : "") +
             " (blocks=" + std::to_string(bt.size()) + ", needed=" + std::to_string(need) +
             ", ctx=" + std::to_string(ctx) + ", page_tokens=" + std::to_string(P) + ")");
    }
    std::vector<bool> used(pool_pages, false);
    for (uint32_t b = 0; b < need; ++b) {
        if (bt[b] >= pool_pages) {
            fail("block " + std::to_string(b) + " names page " + std::to_string(bt[b]) + " outside the pool (pages=" +
                 std::to_string(pool_pages) + ")");
        }
        if (used[bt[b]]) fail("page " + std::to_string(bt[b]) + " is named by two blocks (second: block " +
                              std::to_string(b) + ")");
        used[bt[b]] = true;
    }
    const WriteFirstTarget want{bt[ctx / P], ctx % P};
    if (target.page != want.page || target.slot != want.slot) {
        fail(std::string(kWfWrongSlot) + " (page=" + std::to_string(target.page) + ", slot=" +
             std::to_string(target.slot) + "; the new token " + std::to_string(ctx) + " is at page=" +
             std::to_string(want.page) + ", slot=" + std::to_string(want.slot) + ")");
    }
}

// The write, as the host copy does it: new_k and new_v are [Hkv, D] bf16 bit patterns (row h at h * D).
// Checks bounds only; wf_check is the gate.
inline void wf_write_host(std::vector<uint16_t>& pool, const WriteFirstGeometry& g, const WriteFirstTarget& t,
                          const uint16_t* new_k, const uint16_t* new_v) {
    const uint64_t last = wf_v_row(g, t.page, t.slot, g.kv_heads - 1) + g.head_dim;
    if (last > pool.size()) throw std::out_of_range("paged write-first: write passes the end of the pool");
    for (uint32_t h = 0; h < g.kv_heads; ++h) {
        const uint64_t k = wf_k_row(g, t.page, t.slot, h), v = wf_v_row(g, t.page, t.slot, h);
        for (uint32_t d = 0; d < g.head_dim; ++d) {
            pool[k + d] = new_k[uint64_t(h) * g.head_dim + d];
            pool[v + d] = new_v[uint64_t(h) * g.head_dim + d];
        }
    }
}

// PR-PAGED-3's scattering stride for a pool of n pages: the smallest s >= 3 coprime with n and not
// congruent to n - 1, so no two neighbouring blocks are physically adjacent. A pool too small to
// have one (n <= 4) is refused by name: that cell's scattered layout decides nothing.
inline uint32_t wf_scatter_stride(uint32_t n) {
    for (uint32_t s = 3; s + 1 < n; ++s) {
        if (std::gcd(s, n) == 1) return s;
    }
    throw std::invalid_argument("paged write-first: no scattering stride for a pool of " + std::to_string(n) +
                                " pages");
}

// Block tables of the two layouts for `blocks` blocks in a pool of n pages.
inline std::vector<uint32_t> wf_adjacent_table(uint32_t blocks) {
    std::vector<uint32_t> bt(blocks);
    std::iota(bt.begin(), bt.end(), 0u);
    return bt;
}
inline std::vector<uint32_t> wf_scattered_table(uint32_t blocks, uint32_t n) {
    const uint32_t s = wf_scatter_stride(n);
    std::vector<uint32_t> bt(blocks);
    for (uint32_t b = 0; b < blocks; ++b) bt[b] = static_cast<uint32_t>((uint64_t(b) * s) % n);
    return bt;
}

}  // namespace rt

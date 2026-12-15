// A static-model rANS coder with real contexts, for the round trips of byte_budget.py (K-10).
// Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-15. The
// construction is the published range variant of ANS (Duda, arXiv 1311.2540); no code was copied.
// Measurement only: outside the model boundary, no engine code calls it.
//
// Symbol i is coded under context ext[i / group] * states + s, where s comes from symbols the
// decoder already has in the same group (kind 1: the previous code; 2: its top half; 3: the
// mean distance from the group's zero point so far). The decoder here recomputes s from what it
// has decoded, so a model that looked ahead would fail the comparison.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {
constexpr uint32_t kBits = 16, kOne = 1u << kBits;

struct Model {
    const uint16_t* ext;
    const uint8_t* zero;  // kind 3 only: the group's zero point, in codes
    uint64_t group;
    int kind, bits;
    uint32_t states() const { return kind == 0 ? 1 : kind == 1 ? (1u << bits) + 1 : kind == 2 ? (1u << (bits / 2)) + 1 : 16; }
};
struct Running {
    uint32_t prev = 0, sum = 0, k = 0;
    uint32_t state(const Model& m) const {
        if (m.kind == 0 || k == 0) return 0;
        if (m.kind == 1) return 1 + prev;
        if (m.kind == 2) return 1 + (prev >> (m.bits - m.bits / 2));
        const uint32_t d = m.bits == 8 ? sum / (4 * k) : 4 * sum / k;
        return 1 + (d < 14 ? d : 14);
    }
    void take(const Model& m, uint64_t g, uint8_t c) {
        prev = c;
        ++k;
        if (m.kind == 3) sum += static_cast<uint32_t>(std::abs(int(c) - int(m.zero[g])));
    }
};
}  // namespace

extern "C" uint32_t coder_states(int kind, int bits) { return Model{nullptr, nullptr, 1, kind, bits}.states(); }

// counts[(ext * states + s) << bits | symbol] += 1
extern "C" void coder_count(const uint8_t* sym, uint64_t n, const uint16_t* ext, const uint8_t* zero,
                            uint64_t group, int kind, int bits, uint64_t* counts) {
    const Model m{ext, zero, group, kind, bits};
    const uint64_t states = m.states();
    for (uint64_t g = 0, i = 0; i < n; ++g) {
        Running r;
        for (const uint64_t end = std::min(n, i + group); i < end; ++i) {
            ++counts[((ext[g] * states + r.state(m)) << bits) | sym[i]];
            r.take(m, g, sym[i]);
        }
    }
}

// Encodes, decodes and compares. Returns the coded bytes (payload and final state, no tables),
// or -1 if any decoded symbol differs, -2 if a context holds a symbol its table lacks.
extern "C" int64_t coder_round_trip(const uint8_t* sym, uint64_t n, const uint16_t* ext, const uint8_t* zero,
                                    uint64_t group, int kind, int bits, const uint64_t* counts, uint64_t contexts) {
    const Model m{ext, zero, group, kind, bits};
    const uint64_t states = m.states();
    const uint32_t ns = 1u << bits;
    // cum[c][s] .. cum[c][s + 1] is the slot range of symbol s; every seen symbol gets a slot.
    std::vector<uint32_t> cum(contexts * (ns + 1), 0);
    for (uint64_t c = 0; c < contexts; ++c) {
        const uint64_t* h = counts + (c << bits);
        uint64_t total = 0, seen = 0;
        for (uint32_t s = 0; s < ns; ++s) { total += h[s]; seen += h[s] != 0; }
        if (total == 0) continue;
        std::vector<uint32_t> f(ns, 0);
        uint64_t used = 0;
        uint32_t top = 0;
        for (uint32_t s = 0; s < ns; ++s) {
            if (h[s] == 0) continue;
            f[s] = 1 + static_cast<uint32_t>(static_cast<unsigned __int128>(h[s]) * (kOne - seen) / total);
            used += f[s];
            if (f[s] > f[top]) top = s;
        }
        f[top] += static_cast<uint32_t>(kOne - used);
        uint32_t* q = &cum[c * (ns + 1)];
        for (uint32_t s = 0; s < ns; ++s) q[s + 1] = q[s] + f[s];
    }
    auto walk = [&](uint64_t g, uint64_t from, uint64_t to, std::vector<uint32_t>& ctx) {
        Running r;
        ctx.clear();
        for (uint64_t i = from; i < to; ++i) {
            ctx.push_back(static_cast<uint32_t>(ext[g] * states + r.state(m)));
            r.take(m, g, sym[i]);
        }
    };
    std::vector<uint32_t> out, ctx;
    uint64_t x = 1ull << 31;
    const uint64_t groups = (n + group - 1) / group;
    for (uint64_t g = groups; g-- > 0;) {
        const uint64_t from = g * group, to = std::min(n, from + group);
        walk(g, from, to, ctx);
        for (uint64_t i = to; i-- > from;) {
            const uint32_t* q = &cum[uint64_t(ctx[i - from]) * (ns + 1)];
            const uint64_t lo = q[sym[i]], f = q[sym[i] + 1] - lo;
            if (f == 0) return -2;
            if (x >= (f << 47)) { out.push_back(static_cast<uint32_t>(x)); x >>= 32; }
            x = ((x / f) << kBits) + x % f + lo;
        }
    }
    const int64_t bytes = static_cast<int64_t>(out.size()) * 4 + 8;
    for (uint64_t g = 0, i = 0; g < groups; ++g) {
        Running r;
        for (const uint64_t end = std::min(n, i + group); i < end; ++i) {
            const uint32_t* q = &cum[(ext[g] * states + r.state(m)) * (ns + 1)];
            const uint32_t slot = static_cast<uint32_t>(x) & (kOne - 1);
            uint32_t lo = 0, hi = ns;
            while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; (q[mid] <= slot ? lo : hi) = mid; }
            if (lo != sym[i]) return -1;
            x = uint64_t(q[lo + 1] - q[lo]) * (x >> kBits) + slot - q[lo];
            if (x < (1ull << 31)) {
                if (out.empty()) return -1;
                x = (x << 32) | out.back();
                out.pop_back();
            }
            r.take(m, g, static_cast<uint8_t>(lo));
        }
    }
    return out.empty() && x == (1ull << 31) ? bytes : -1;
}

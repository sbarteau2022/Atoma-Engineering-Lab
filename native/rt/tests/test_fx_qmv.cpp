// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5, FX-Q). No source
// counterpart. PROPOSED.
//
// The C++ twin of the row-exact quantized product (rt_fx_qmv.h), with no MLX: each row equals an independent exact
// sum (element by element, on the compiler's 128-bit integers, in another order and grouping), requantization is
// one ties-to-even shift of that exact value, the argmax is exact with ties to the lowest index, the load-time
// refusals name the row, no float type appears in the shared text, and one digest over fixed cases that every
// compiler and flag set must give.
#include "rt_fx_qmv.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

typedef __int128 i128;

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// A bfloat16 with a biased exponent in [lo, hi], a random sign and significand; zero one time in 16.
uint16_t bf16(Rng& r, int lo, int hi) {
    if (r.next() % 16 == 0) return 0;
    const uint64_t a = r.next();
    const int e = lo + int(a % uint64_t(hi - lo + 1));
    return uint16_t(((a >> 20) & 1) << 15 | uint32_t(e) << 7 | ((a >> 30) & 0x7f));
}

struct Mat {
    int out = 0, k = 0, bits = 8;
    std::vector<uint32_t> w;
    std::vector<uint16_t> sc, bi;
    std::vector<int32_t> emin;
};

Mat make(Rng& r, int out, int k, int bits, int elo = 115, int ehi = 122) {
    Mat a;
    a.out = out;
    a.k = k;
    a.bits = bits;
    a.w.resize(size_t(out) * k * bits / 32);
    for (uint32_t& v : a.w) v = uint32_t(r.next());
    const int g = k / 64;
    a.sc.resize(size_t(out) * g);
    a.bi.resize(size_t(out) * g);
    for (size_t i = 0; i < a.sc.size(); ++i) {
        a.sc[i] = bf16(r, elo, ehi);
        a.bi[i] = bf16(r, elo, ehi);
    }
    const std::string why = rt::fx_row_exponents(a.sc.data(), a.bi.data(), out, g, a.emin);
    if (!why.empty()) std::fprintf(stderr, "  unexpected refusal: %s\n", why.c_str());
    return a;
}

std::vector<int32_t> make_x(Rng& r, int m, int k, int bits = 30) {
    std::vector<int32_t> x(size_t(m) * k);
    for (int32_t& v : x) {
        const int64_t mag = int64_t(r.next() & ((uint64_t(1) << bits) - 1));
        v = int32_t(r.next() & 1 ? -mag : mag);
    }
    return x;
}

i128 get(const std::vector<uint64_t>& R, size_t i) { return i128((unsigned __int128)R[2 * i + 1] << 64 | R[2 * i]); }

// The exact row, element by element: sum_i x_i (s q_i 2^(se - emin) + b 2^(be - emin)).
i128 reference_row(const Mat& a, const int32_t* x, int r) {
    const int g = a.k / 64, per = 32 / a.bits, wpr = a.k * a.bits / 32;
    i128 acc = 0;
    for (int i = 0; i < a.k; ++i) {
        const uint32_t word = a.w[size_t(r) * wpr + i / per];
        const int64_t q = (word >> (a.bits * (i % per))) & ((1u << a.bits) - 1);
        i128 wi = 0;
        for (int part = 0; part < 2; ++part) {
            const uint16_t b = part == 0 ? a.sc[size_t(r) * g + i / 64] : a.bi[size_t(r) * g + i / 64];
            const int be = (b >> 7) & 0xff;
            if (be == 0) continue;
            i128 sig = 128 | (b & 0x7f);
            if (b & 0x8000) sig = -sig;
            wi += (part == 0 ? sig * q : sig) << (be - a.emin[size_t(r)]);
        }
        acc += wi * x[i];
    }
    return acc;
}

std::vector<uint64_t> rows(const Mat& a, const std::vector<int32_t>& x, int m) {
    std::vector<uint64_t> R(size_t(m) * a.out * 2);
    rt::fx_qmv_rows_cpu(x.data(), a.w.data(), a.sc.data(), a.bi.data(), a.emin.data(), R.data(), m, a.k, a.out,
                        a.bits);
    return R;
}

i128 rne_ref(i128 v, int s) {
    if (s <= 0) return v << -s;
    i128 q = v >> s;
    const i128 rem = v - (q << s), half = i128(1) << (s - 1);
    if (rem > half || (rem == half && (q & 1))) q += 1;
    return q;
}

uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

}  // namespace

RT_TEST(each_row_is_the_exact_sum) {
    Rng r{5};
    for (int bits : {8, 4})
        for (int k : {64, 1024, 3584}) {
            const Mat a = make(r, 48, k, bits);
            const int m = 3;
            const auto x = make_x(r, m, k);
            const auto R = rows(a, x, m);
            int bad = 0;
            for (int v = 0; v < m; ++v)
                for (int row = 0; row < a.out; ++row)
                    if (get(R, size_t(v) * a.out + row) != reference_row(a, x.data() + size_t(v) * k, row)) ++bad;
            std::printf("  bits %d k %d: %d of %d rows differ from the element-wise exact sum\n", bits, k, bad,
                        m * a.out);
            CHECK(bad == 0);
        }
}

RT_TEST(a_vector_alone_or_in_a_batch_has_the_same_rows) {
    Rng r{6};
    const Mat a = make(r, 64, 1024, 4);
    const auto x = make_x(r, 5, 1024);
    const auto all = rows(a, x, 5);
    for (int v = 0; v < 5; ++v) {
        const std::vector<int32_t> one(x.begin() + v * 1024, x.begin() + (v + 1) * 1024);
        const auto R = rows(a, one, 1);
        CHECK(std::equal(R.begin(), R.end(), all.begin() + size_t(v) * 64 * 2));
    }
}

RT_TEST(requantization_is_one_ties_to_even_shift_of_the_exact_value) {
    Rng r{7};
    const Mat a = make(r, 96, 1024, 8);
    const int m = 4;
    const auto x = make_x(r, m, 1024);
    std::vector<int32_t> ex = {-40, 0, 7, -3};
    const auto R = rows(a, x, m);
    std::vector<int32_t> ym(size_t(m) * a.out), ye(m);
    rt::fx_requant_rows_cpu(R.data(), a.emin.data(), ex.data(), ym.data(), ye.data(), m, a.out);
    for (int v = 0; v < m; ++v) {
        int32_t big = 0;
        for (int row = 0; row < a.out; ++row) {
            const i128 exact = get(R, size_t(v) * a.out + row);
            // value = exact 2^(emin - 134 + ex) = ym 2^ye, so ym = exact / 2^(ye - (emin - 134 + ex)), ties to even.
            const int s = ye[size_t(v)] - (a.emin[size_t(row)] - 134 + ex[size_t(v)]);
            CHECK(i128(ym[size_t(v) * a.out + row]) == rne_ref(exact, s));
            big = std::max(big, std::abs(ym[size_t(v) * a.out + row]));
        }
        // The largest lands at bit 29 (or 30 after a carry).
        CHECK(big >= (1 << 29) && big <= (1 << 30));
    }
}

// The grid is the largest row's, wherever it stands: among 96 random rows the last one is seldom the largest, and a
// scan that stopped one row early passed the test above and the digest below.
RT_TEST(the_grid_is_taken_from_the_largest_row_wherever_it_stands) {
    const int out = 5;
    const std::vector<int32_t> emin(size_t(out), 0), ex = {0};
    for (int at = 0; at < out; ++at) {
        std::vector<uint64_t> R(size_t(out) * 2, 0);
        for (int row = 0; row < out; ++row) R[size_t(row) * 2] = row == at ? 1ull << 60 : 1ull << 20;
        std::vector<int32_t> ym(static_cast<size_t>(out)), ye(1);
        rt::fx_requant_rows_cpu(R.data(), emin.data(), ex.data(), ym.data(), ye.data(), 1, out);
        for (int row = 0; row < out; ++row) CHECK(ym[size_t(row)] == (row == at ? 1 << 29 : 0));
        CHECK(ye[0] == 60 - 29 - 134);
    }
}

RT_TEST(argmax_is_exact_with_ties_to_the_lowest_index) {
    Rng r{8};
    Mat a = make(r, 200, 1024, 8);
    // The winner found against a reference on a common grid; then its row copied to rows 37 and 150, a three-way
    // tie that the lowest index wins. Mixed exponents are checked by hand at the end.
    const int g = 1024 / 64, wpr = 1024 * 8 / 32;
    const auto x = make_x(r, 2, 1024);
    auto R = rows(a, x, 2);
    std::vector<uint32_t> idx(2);
    rt::fx_argmax_rows_cpu(R.data(), a.emin.data(), idx.data(), 2, a.out);
    for (int v = 0; v < 2; ++v) {
        // The reference: on a common grid (the smallest emin of the matrix), every value fits 128 bits here.
        int lo = 1000;
        for (int32_t e : a.emin) lo = std::min(lo, int(e));
        uint32_t best = 0;
        i128 bv = get(R, size_t(v) * a.out) << (a.emin[0] - lo);
        for (int row = 1; row < a.out; ++row) {
            const i128 val = get(R, size_t(v) * a.out + row) << (a.emin[size_t(row)] - lo);
            if (val > bv) {
                bv = val;
                best = uint32_t(row);
            }
        }
        CHECK(idx[size_t(v)] == best);
        // Copy the winner's row to rows 37 and 150 (weights, scales, biases): a three-way tie, lowest index wins.
        Mat b = a;
        for (int dst : {150, 37})
            if (uint32_t(dst) != best) {
                std::copy(a.w.begin() + size_t(best) * wpr, a.w.begin() + size_t(best + 1) * wpr,
                          b.w.begin() + size_t(dst) * wpr);
                std::copy(a.sc.begin() + size_t(best) * g, a.sc.begin() + size_t(best + 1) * g,
                          b.sc.begin() + size_t(dst) * g);
                std::copy(a.bi.begin() + size_t(best) * g, a.bi.begin() + size_t(best + 1) * g,
                          b.bi.begin() + size_t(dst) * g);
                b.emin[size_t(dst)] = a.emin[best];
            }
        const std::vector<int32_t> one(x.begin() + v * 1024, x.begin() + (v + 1) * 1024);
        const auto Rb = rows(b, one, 1);
        uint32_t ib = 99;
        rt::fx_argmax_rows_cpu(Rb.data(), b.emin.data(), &ib, 1, b.out);
        CHECK(ib == std::min<uint32_t>(best, 37));
    }
    // The comparison itself, by hand: 3 * 2^5 = 96 = 12 * 2^3; -1 * 2^0 > -1 * 2^1; 0 > -5; 1 * 2^-9 > 0.
    CHECK(!rtfxq_gt(rtfx_from_i64(3), 5, rtfx_from_i64(12), 3) && !rtfxq_gt(rtfx_from_i64(12), 3, rtfx_from_i64(3), 5));
    CHECK(rtfxq_gt(rtfx_from_i64(-1), 0, rtfx_from_i64(-1), 1));
    CHECK(rtfxq_gt(rtfx_from_i64(0), 0, rtfx_from_i64(-5), 0) && !rtfxq_gt(rtfx_from_i64(-5), 0, rtfx_from_i64(0), 0));
    CHECK(rtfxq_gt(rtfx_from_i64(1), -9, rtfx_from_i64(0), 40));
    CHECK(rtfxq_gt(rtfx_from_i64(13), 3, rtfx_from_i64(3), 5) && !rtfxq_gt(rtfx_from_i64(11), 3, rtfx_from_i64(3), 5));
}

RT_TEST(refusals_name_the_row) {
    std::vector<int32_t> emin;
    std::vector<uint16_t> sc = {0x3f80, 0x3f80, 0x3f80, 0x7f80}, bi = {0, 0, 0, 0};
    std::string why = rt::fx_row_exponents(sc.data(), bi.data(), 2, 2, emin);
    CHECK(why.find("row 1") != std::string::npos && why.find("NaN") != std::string::npos);
    // 2^0 and 2^-65 in one row: 65 binades.
    sc = {0x3f80, uint16_t((127 - 65) << 7)};
    bi = {0, 0};
    why = rt::fx_row_exponents(sc.data(), bi.data(), 1, 2, emin);
    CHECK(why.find("65 binades") != std::string::npos);
    sc = {0x3f80, uint16_t((127 - 64) << 7)};
    CHECK(rt::fx_row_exponents(sc.data(), bi.data(), 1, 2, emin).empty() && emin[0] == 127 - 64);
    CHECK(rt::fx_qmv_refusal(1024, 8, 8, 64, 256, 8, 16).empty());
    CHECK(!rt::fx_qmv_refusal(1024, 8, 8, 32, 256, 8, 16).empty());
    CHECK(!rt::fx_qmv_refusal(1024, 8, 6, 64, 192, 8, 16).empty());
    CHECK(!rt::fx_qmv_refusal(1000, 8, 8, 64, 250, 8, 16).empty());
    CHECK(!rt::fx_qmv_refusal(64 * 257, 8, 8, 64, 64 * 257 / 4, 8, 257).empty());
}

RT_TEST(no_float_type_appears_in_the_shared_text) {
    const std::string t = rtfxq_source_text();
    for (const char* bad : {"float", "double", "half", "bfloat"}) CHECK(t.find(bad) == std::string::npos);
}

RT_TEST(the_digest_of_the_fixed_cases) {
    Rng r{31};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int bits : {8, 4})
        for (int k : {1024, 3584}) {
            const Mat a = make(r, 64, k, bits);
            const auto x = make_x(r, 3, k);
            const auto R = rows(a, x, 3);
            for (uint64_t v : R) h = fnv(h, v);
            std::vector<int32_t> ym(size_t(3) * a.out), ye(3), ex = {0, -20, 9};
            rt::fx_requant_rows_cpu(R.data(), a.emin.data(), ex.data(), ym.data(), ye.data(), 3, a.out);
            for (int32_t v : ym) h = fnv(h, uint32_t(v));
            for (int32_t v : ye) h = fnv(h, uint32_t(v));
            std::vector<uint32_t> idx(3);
            rt::fx_argmax_rows_cpu(R.data(), a.emin.data(), idx.data(), 3, a.out);
            for (uint32_t v : idx) h = fnv(h, v);
        }
    std::printf("  digest %016llx\n", (unsigned long long)h);
    CHECK(h == 0x7cc0e2244f51ac66ULL);
}

int main() { return rt_test::run_all(); }

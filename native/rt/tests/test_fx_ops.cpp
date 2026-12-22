// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-2 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The FX-2 twin (rt_fx_ops.h) against definitions and long double: the 128-bit multiply and the division rounded to
// even against the compiler's 128-bit integers; the sigmoid within 2^-34 and monotone; the rounded two-term sum
// against an exact reference on every exponent spread, ties included; the residual add's rule and its bound; the
// norms and SwiGLU against long double within half a grid step plus the stated arithmetic error; no float type in
// the shared text; one digest over fixed cases, equal to fx_digests.txt's ops_cases line under every compiler.
#include "rt_fx_ops.h"
#include "tests/rt_test.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

typedef unsigned __int128 u128;
typedef __int128 i128;

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint64_t sized() {
        const int b = int(next() % 65);
        return b == 0 ? 0 : (b == 64 ? next() : next() & ((uint64_t(1) << b) - 1));
    }
    double normal() {
        const double u1 = (double(next() >> 11) + 0.5) / 9007199254740992.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

u128 to(rtfx_u128 a) { return (u128(a.hi) << 64) | a.lo; }
rtfx_u128 from(u128 a) { return rtfx_mk(uint64_t(a >> 64), uint64_t(a)); }

// Division rounded to nearest, ties to even, by definition.
u128 div_rne_ref(u128 n, u128 d) {
    u128 q = n / d;
    const u128 r = n - q * d, rest = d - r;
    if (rest < r || (rest == r && (q & 1))) q += 1;
    return q;
}

// round(v / 2^s), ties to even, on the compiler's integers.
i128 rne_ref(i128 v, int s) {
    if (s <= 0) return v;
    if (s >= 127) return 0;
    i128 q = v >> s;
    const i128 rem = v - (q << s), half = i128(1) << (s - 1);
    if (rem > half || (rem == half && (q & 1))) q += 1;
    return q;
}

// The exact rounded sum round((a 2^ea + b 2^eb) / 2^y), independent of rtfx_add_round. When the spread fits the
// compiler's 128 bits the exact sum is formed on the finest grid; otherwise the finer operand is below a quarter of
// a step and only its sign can matter, at a tie of the coarser one.
int64_t add_round_ref(int64_t a, int ea, int64_t b, int eb, int y) {
    const int lo = std::min(std::min(ea, eb), y);
    if (std::max(ea, eb) - lo <= 60) {
        const i128 s = (i128(a) << (ea - lo)) + (i128(b) << (eb - lo));
        return int64_t(rne_ref(s, y - lo));
    }
    // The coarser operand c at ec >= y - 2 is an integer number of quarter steps; the finer one f is below a quarter.
    const bool a_coarse = ea >= eb;
    const int64_t c = a_coarse ? a : b, f = a_coarse ? b : a;
    const int ec = a_coarse ? ea : eb, ef = a_coarse ? eb : ea;
    if (ef - (y - 2) > -64) return std::numeric_limits<int64_t>::min();  // not this case: the test asks for it
    const i128 Q = i128(c) << (ec - (y - 2));  // quarter steps
    i128 q = Q >> 2;
    const int r = int(Q - (q << 2));
    if (r == 3 || (r == 2 && (f > 0 || (f == 0 && (q & 1))))) q += 1;
    return int64_t(q);
}

uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint16_t bf(double v) {
    const float f = float(v);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
long double bf_val(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return ((b >> 7) & 0xff) == 0 ? 0.0L : (long double)f;
}
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

RT_TEST(the_128_bit_multiply_and_rounded_division_meet_their_definitions) {
    Rng r{3};
    for (int i = 0; i < 200000; ++i) {
        const u128 a = (u128(r.sized()) << 64) | r.sized(), b = (u128(r.sized()) << 64) | r.sized();
        CHECK(to(rtfx_mul128_lo(from(a), from(b))) == a * b);
        const u128 d = b == 0 ? 1 : b;
        CHECK(to(rtfx_div128_rne(from(a), from(d))) == div_rne_ref(a, d));
    }
    // Ties by hand: 5/2 -> 2, 7/2 -> 4, 1/2 -> 0, 3/2 -> 2, 2^127/2^128-ish divisors.
    CHECK(to(rtfx_div128_rne(from(5), from(2))) == 2 && to(rtfx_div128_rne(from(7), from(2))) == 4);
    CHECK(to(rtfx_div128_rne(from(1), from(2))) == 0 && to(rtfx_div128_rne(from(3), from(2))) == 2);
    const u128 big = ~u128(0);
    CHECK(to(rtfx_div128_rne(from(big), from(big))) == 1 && to(rtfx_div128_rne(from(big >> 1), from(big))) == 0);
}

RT_TEST(the_sigmoid_is_within_2_to_the_minus_34_and_monotone) {
    // The constant is round(log2(e) 2^62).
    const long double log2e = 1.4426950408889634073599246810018921L;
    CHECK(std::fabs((long double)0x5c551d94ae0bf85eULL - std::ldexp(log2e, 62)) <= 0.75L);
    Rng r{5};
    double worst = 0;
    for (int i = 0; i < 300000; ++i) {
        const int64_t m = int64_t(r.next() % (1u << 30)) * ((r.next() & 1) ? 1 : -1);
        const int e = -29 - 40 + int(r.next() % 50);  // |x| from about 2^-40 to 2^10
        const long double x = std::ldexp((long double)m, e);
        const long double want = 1.0L / (1.0L + std::exp(-x));
        const long double got = std::ldexp((long double)rtfx_sigmoid62(m, e), -62);
        worst = std::max(worst, double(std::fabs(got - want)));
    }
    std::printf("  sigmoid worst |error| %.3g (bound 2^-34 = %.3g)\n", worst, std::ldexp(1.0, -34));
    CHECK(worst < std::ldexp(1.0, -34));
    // Exact ends and the middle.
    CHECK(rtfx_sigmoid62(0, 0) == (uint64_t(1) << 61));
    CHECK(rtfx_sigmoid62(int64_t(1) << 29, 0) == (uint64_t(1) << 62));   // x = 2^29
    CHECK(rtfx_sigmoid62(-(int64_t(1) << 29), 0) == 0);                   // x = -2^29
    CHECK(rtfx_sigmoid62(int64_t(1) << 29, 200) == (uint64_t(1) << 62));  // beyond any shift
    CHECK(rtfx_sigmoid62(1, -400) == (uint64_t(1) << 61));                // below any shift
    // Monotone along a fine sweep of x through [-50, 50].
    uint64_t prev = 0;
    bool mono = true;
    for (int64_t m = -(int64_t(50) << 24); m <= (int64_t(50) << 24); m += 4099) {
        const uint64_t v = rtfx_sigmoid62(m, -24);
        mono = mono && v >= prev;
        prev = v;
    }
    CHECK(mono);
}

RT_TEST(the_rounded_sum_is_one_rounding_of_the_exact_sum) {
    Rng r{7};
    int far = 0;
    for (int i = 0; i < 400000; ++i) {
        const int64_t a = int64_t(r.sized() >> 2) * ((r.next() & 1) ? 1 : -1);
        const int64_t b = int64_t(r.sized() >> 2) * ((r.next() & 1) ? 1 : -1);
        const int ea = int(r.next() % 200) - 100;
        const int spread = (i % 4 == 0) ? 64 + int(r.next() % 200) : int(r.next() % 61);
        const int eb = ea - spread;
        // y in the domain: max(ea, eb) >= y - 2, and both operands below 2^62 on the grid y.
        const int ta = a == 0 ? -100000 : 63 - __builtin_clzll(uint64_t(a < 0 ? -a : a)) + ea;
        const int tb = b == 0 ? -100000 : 63 - __builtin_clzll(uint64_t(b < 0 ? -b : b)) + eb;
        const int ylo = std::max(ta, tb) - 61;
        const int y = std::max(ylo, std::max(ea, eb) - int(r.next() % 70));
        if (y > std::max(ea, eb) + 2) continue;
        const bool swap = r.next() & 1;
        const int64_t got = swap ? rtfx_add_round(b, eb, a, ea, y) : rtfx_add_round(a, ea, b, eb, y);
        int64_t want = add_round_ref(a, ea, b, eb, y);
        if (want == std::numeric_limits<int64_t>::min()) continue;  // a spread the reference does not cover
        far += spread > 60;
        if (got != want) {
            std::printf("  a=%lld ea=%d b=%lld eb=%d y=%d: got %lld want %lld\n", (long long)a, ea, (long long)b, eb, y,
                        (long long)got, (long long)want);
            CHECK(false);
            break;
        }
    }
    std::printf("  %d far-spread cases checked\n", far);
    CHECK(far > 10000);
    // Ties by hand on y = 0: 2.5 -> 2, 3.5 -> 4, 2.5 + tiny -> 3, 2.5 - tiny -> 2, -2.5 -> -2.
    CHECK(rtfx_add_round(5, -1, 0, -80, 0) == 2 && rtfx_add_round(7, -1, 0, -80, 0) == 4);
    CHECK(rtfx_add_round(5, -1, 1, -200, 0) == 3 && rtfx_add_round(5, -1, -1, -200, 0) == 2);
    CHECK(rtfx_add_round(-5, -1, 0, -9, 0) == -2 && rtfx_add_round(-5, -1, -1, -300, 0) == -3);
}

RT_TEST(the_residual_add_keeps_its_rule) {
    Rng r{11};
    for (int t = 0; t < 400; ++t) {
        const int n = 1 + int(r.next() % 300);
        std::vector<int64_t> rm(static_cast<size_t>(n)), om(static_cast<size_t>(n));
        std::vector<int32_t> dm(static_cast<size_t>(n));
        const int rbits = 1 + int(r.next() % 61);  // top bit at most 60 on input, as the embedding and adds give
        for (auto& v : rm) v = int64_t(r.next() & ((uint64_t(1) << rbits) - 1)) * ((r.next() & 1) ? 1 : -1);
        for (auto& v : dm) v = int32_t(r.next() & ((1u << 30) - 1)) * ((r.next() & 1) ? 1 : -1);
        if (t % 7 == 0) std::fill(rm.begin(), rm.end(), 0);
        const int re = int(r.next() % 120) - 60, de = re + int(r.next() % 160) - 80;
        int32_t oe = 0;
        rt::fx_residual_add(rm.data(), re, dm.data(), de, n, om.data(), &oe);
        for (int i = 0; i < n; ++i) {
            const int64_t want = add_round_ref(rm[static_cast<size_t>(i)], re, dm[static_cast<size_t>(i)], de, oe);
            if (want != std::numeric_limits<int64_t>::min()) CHECK(om[static_cast<size_t>(i)] == want);
            CHECK(rt::fx_msb_abs64(om[static_cast<size_t>(i)]) <= rt::kFxResidualTop);
        }
    }
}

// x [n] as an int64 block vector of a hidden state (outliers included); the long double reference of each norm.
struct NormCase {
    std::vector<int64_t> xm;
    int xe;
    std::vector<uint16_t> w;
};
NormCase norm_case(Rng& r, int n, int bits, bool weight) {
    NormCase c;
    std::vector<double> x(static_cast<size_t>(n));
    double mx = 0;
    for (auto& v : x) {
        v = r.normal() * ((r.next() % 100) == 0 ? 40.0 : 1.0);
        mx = std::max(mx, std::fabs(v));
    }
    int e2 = 0;
    std::frexp(mx, &e2);
    c.xe = e2 - bits;
    for (double v : x) c.xm.push_back(int64_t(std::llround(std::ldexp(v, -c.xe))));
    if (weight)
        for (int i = 0; i < n; ++i) c.w.push_back(bf(1.0 + 0.3 * r.normal()));
    return c;
}

RT_TEST(the_norms_are_within_half_a_step_and_their_stated_error) {
    Rng r{13};
    const float eps = 1e-6f;
    double worst_rel = 0, worst_steps = 0;
    for (int t = 0; t < 300; ++t) {
        const bool mean = t % 3 != 0, weight = t % 2 == 0;
        const int n = mean ? (t % 5 == 0 ? 3584 : 1024) : 128;
        const int bits = t % 4 == 0 ? 29 : 59;  // an int32 activation or the int64 residual
        NormCase c = norm_case(r, n, bits, weight);
        if (t % 17 == 0) c.xe -= 70;  // tiny x: eps dominates
        std::vector<int32_t> ym(static_cast<size_t>(n));
        int32_t ye = 0;
        CHECK(rt::fx_norm(c.xm.data(), c.xe, n, weight ? c.w.data() : nullptr, f32_bits(eps), mean, ym.data(), &ye));
        long double ss = 0;
        for (int64_t v : c.xm) ss += std::ldexp((long double)v, c.xe) * std::ldexp((long double)v, c.xe);
        const long double denom = std::sqrt((mean ? ss / n : ss) + (long double)eps);
        int top = -1;
        for (int32_t v : ym) top = std::max(top, rt::fx_msb_abs64(v));
        CHECK(top == 29 || top == 30 || top < 0);
        for (int i = 0; i < n; ++i) {
            const long double want =
                std::ldexp((long double)c.xm[static_cast<size_t>(i)], c.xe) * (weight ? bf_val(c.w[static_cast<size_t>(i)]) : 1.0L) / denom;
            const long double got = std::ldexp((long double)ym[static_cast<size_t>(i)], ye);
            const long double step = std::ldexp(1.0L, ye);
            const long double err = std::fabs(got - want) - step / 2;  // beyond the one output rounding
            if (err > 0) worst_rel = std::max(worst_rel, double(err / std::fabs(want)));
            worst_steps = std::max(worst_steps, double(std::fabs(got - want) / step));
        }
    }
    std::printf("  norms: worst error beyond half a step %.3g relative; worst %.3f steps\n", worst_rel, worst_steps);
    CHECK(worst_rel < std::ldexp(1.0, -29));
    // Refusals: a negative, zero, subnormal or non-finite eps; an infinite weight.
    std::vector<int64_t> x{1, 2, 3};
    std::vector<int32_t> y(3);
    int32_t e = 0;
    CHECK(!rt::fx_norm(x.data(), 0, 3, nullptr, f32_bits(-1e-6f), true, y.data(), &e));
    CHECK(!rt::fx_norm(x.data(), 0, 3, nullptr, 0u, true, y.data(), &e));
    CHECK(!rt::fx_norm(x.data(), 0, 3, nullptr, 1u, true, y.data(), &e));
    CHECK(!rt::fx_norm(x.data(), 0, 3, nullptr, 0x7f800000u, true, y.data(), &e));
    std::vector<uint16_t> winf{0x3f80, 0x7f80, 0x3f80};
    CHECK(!rt::fx_norm(x.data(), 0, 3, winf.data(), f32_bits(1e-6f), true, y.data(), &e));
    // All zero: zero out.
    std::vector<int64_t> z(3, 0);
    CHECK(rt::fx_norm(z.data(), 5, 3, nullptr, f32_bits(1e-6f), true, y.data(), &e) && y[0] == 0 && y[2] == 0);
}

RT_TEST(swiglu_is_within_half_a_step_and_the_sigmoid_error) {
    Rng r{17};
    double worst = 0;
    for (int t = 0; t < 200; ++t) {
        const int n = 3584;
        std::vector<int32_t> gm(static_cast<size_t>(n)), um(static_cast<size_t>(n)), ym(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            gm[static_cast<size_t>(i)] = int32_t(std::llround(std::ldexp(r.normal() * 0.25, 29 - 3)));
            um[static_cast<size_t>(i)] = int32_t(std::llround(std::ldexp(r.normal() * 0.25, 29 - 3)));
        }
        const int ge = -29 + int(r.next() % 8) - 2, ue = -29 + int(r.next() % 8) - 2;
        int32_t ye = 0;
        rt::fx_swiglu(gm.data(), ge, um.data(), ue, n, ym.data(), &ye);
        for (int i = 0; i < n; ++i) {
            const long double g = std::ldexp((long double)gm[static_cast<size_t>(i)], ge);
            const long double u = std::ldexp((long double)um[static_cast<size_t>(i)], ue);
            const long double want = g / (1.0L + std::exp(-g)) * u;
            const long double got = std::ldexp((long double)ym[static_cast<size_t>(i)], ye);
            const long double beyond = std::fabs(got - want) - std::ldexp(1.0L, ye) / 2;
            if (beyond > 0) worst = std::max(worst, double(beyond / std::fabs(g * u)));
        }
    }
    std::printf("  swiglu: worst error beyond half a step %.3g of |g u| (sigmoid bound 2^-34 = %.3g)\n", worst,
                std::ldexp(1.0, -34));
    CHECK(worst < std::ldexp(1.0, -34));
}

RT_TEST(no_float_type_appears_in_the_shared_text) {
    const std::string s = rtfxo_source_text();
    for (const char* word : {"float", "half", "double", "bfloat"}) CHECK(s.find(word) == std::string::npos);
    CHECK(std::string(rtfxo_metal_header()).back() == '\n');
}

RT_TEST(the_digest_of_the_fixed_cases) {
    Rng r{31};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t a_hi = r.sized(), a_lo = r.sized(), b_hi = r.sized(), b_lo = r.sized() | 1;
        const rtfx_u128 a = rtfx_mk(a_hi, a_lo), b = rtfx_mk(b_hi, b_lo);
        const rtfx_u128 m = rtfx_mul128_lo(a, b), q = rtfx_div128_rne(a, b);
        h = fnv(fnv(h, m.lo), m.hi);
        h = fnv(fnv(h, q.lo), q.hi);
        const int64_t sm = int64_t(r.next() % (1u << 30)) - (1 << 29);
        const int se = int(r.next() % 60) - 60;
        h = fnv(h, rtfx_sigmoid62(sm, se));
        const int64_t x = int64_t(r.sized() >> 3), z = int64_t(r.sized() >> 3);
        const int ex = int(r.next() % 40), ez = ex - int(r.next() % 100);
        h = fnv(h, uint64_t(rtfx_add_round(x, ex, z, ez, ex - int(r.next() % 3))));
    }
    // The vector ops over fixed vectors, drawn from integers only (no libm: the digest must be the same on the M1).
    for (int t = 0; t < 8; ++t) {
        const int bits = t % 2 ? 29 : 59;
        std::vector<int64_t> xm(1024);
        for (auto& v : xm) {
            // One draw a statement: the order of an expression's draws is unspecified.
            const uint64_t raw = r.next();
            const int drop = int(r.next() % 8);
            const uint64_t mag = raw & ((uint64_t(1) << (bits - drop)) - 1);
            v = (r.next() & 1) ? int64_t(mag) : -int64_t(mag);
        }
        const int xe = -bits + int(r.next() % 9) - 4;
        std::vector<uint16_t> w(1024);
        for (auto& v : w) {
            const uint16_t mag = uint16_t(0x3f00u + (r.next() % 0x100u));
            v = uint16_t(mag | ((r.next() % 16 == 0) ? 0x8000u : 0u));
        }
        std::vector<int32_t> ym(1024), um(1024), sw(1024);
        int32_t ye = 0, se = 0;
        CHECK(rt::fx_norm(xm.data(), xe, 1024, t % 3 == 0 ? nullptr : w.data(), f32_bits(1e-6f), t % 4 != 3,
                          ym.data(), &ye));
        for (int i = 0; i < 1024; ++i) um[static_cast<size_t>(i)] = int32_t(r.next() % (1u << 30)) - (1 << 29);
        rt::fx_swiglu(ym.data(), ye, um.data(), -30, 1024, sw.data(), &se);
        std::vector<int64_t> om(1024);
        int32_t oe = 0;
        rt::fx_residual_add(xm.data(), xe, sw.data(), se, 1024, om.data(), &oe);
        for (int i = 0; i < 1024; ++i) {
            h = fnv(h, uint64_t(uint32_t(ym[static_cast<size_t>(i)])));
            h = fnv(h, uint64_t(uint32_t(sw[static_cast<size_t>(i)])));
            h = fnv(h, uint64_t(om[static_cast<size_t>(i)]));
        }
        h = fnv(fnv(fnv(h, uint64_t(uint32_t(ye))), uint64_t(uint32_t(se))), uint64_t(uint32_t(oe)));
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h);
    std::printf("  digest %s\n", hex);
    std::ifstream f("native/rt/fx_digests.txt");  // run from the repository root, as run_tests.sh does
    CHECK(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    CHECK(ss.str().find(std::string("ops_cases ") + hex) != std::string::npos);
}

}  // namespace

RT_TEST_MAIN()

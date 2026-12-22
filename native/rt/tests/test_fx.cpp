// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-0 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The C++ twin of the fixed-point step's integer library (rt_fx.h), with no MLX: each 128-bit operation against the
// compiler's unsigned __int128, the ties-to-even shifts against their definition, isqrt and the integer 1/sqrt
// against the defining inequalities, the exp2 table against its committed digest and exp2 against a double-double value (tests/rt_dd.h), the
// bfloat16 conversion and requantization, that no float type appears in the shared text, and one digest over fixed
// cases that every compiler and flag set must give (the M1 and CI build it with -O3 -march=native
// -ffp-contract=fast too; nothing in it is float, so that is expected, and checked).
#include "rt_fx.h"
#include "tests/rt_dd.h"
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
    // A value with a random bit length, so small, large and edge magnitudes all appear.
    uint64_t sized() {
        const int b = int(next() % 65);
        return b == 0 ? 0 : (b == 64 ? next() : next() & ((uint64_t(1) << b) - 1));
    }
};

u128 to(rtfx_u128 a) { return (u128(a.hi) << 64) | a.lo; }
rtfx_u128 from(u128 a) { return rtfx_mk(uint64_t(a >> 64), uint64_t(a)); }

// The definition of a right shift by s with ties to even, on the compiler's 128-bit integers.
i128 rne_ref(i128 v, int s) {
    if (s == 0) return v;
    const i128 one = 1;
    i128 q = v >> s;  // floor
    const i128 rem = v - (q << s), half = one << (s - 1);
    if (rem > half || (rem == half && (q & 1))) q += 1;
    return q;
}

uint64_t isqrt_ref(u128 n) {
    uint64_t r = uint64_t(std::sqrt((long double)n));
    while (u128(r) * r > n) --r;
    while (r < UINT64_MAX && u128(r + 1) * (r + 1) <= n) ++r;
    return r;
}

uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

}  // namespace

RT_TEST(the_128_bit_basics_equal_the_compilers) {
    Rng r{1};
    for (int i = 0; i < 200000; ++i) {
        const u128 a = (u128(r.sized()) << 64) | r.sized(), b = (u128(r.sized()) << 64) | r.sized();
        const uint64_t x = r.sized(), y = r.sized();
        const int s = int(r.next() % 128);
        CHECK(to(rtfx_add(from(a), from(b))) == a + b);
        CHECK(to(rtfx_sub(from(a), from(b))) == a - b);
        CHECK(to(rtfx_neg(from(a))) == u128(0) - a);
        CHECK(to(rtfx_shl(from(a), s)) == (a << s));
        CHECK(to(rtfx_shr(from(a), s)) == (a >> s));
        CHECK(to(rtfx_sar(from(a), s)) == u128(i128(a) >> s));
        CHECK(rtfx_lt(from(a), from(b)) == (a < b));
        CHECK(to(rtfx_mul_u64(x, y)) == u128(x) * y);
        CHECK(to(rtfx_mul_i64(int64_t(x), int64_t(y))) == u128(i128(int64_t(x)) * int64_t(y)));
        CHECK(to(rtfx_from_i64(int64_t(x))) == u128(i128(int64_t(x))));
        CHECK(rtfx_msb128(from(a)) == (a == 0 ? -1 : 127 - (a >> 64 ? __builtin_clzll(uint64_t(a >> 64))
                                                                     : 64 + __builtin_clzll(uint64_t(a)))));
        if (b != 0) CHECK(to(rtfx_div128(from(a), from(b))) == a / b);
    }
}

RT_TEST(shifts_round_to_nearest_with_ties_to_even) {
    Rng r{2};
    for (int i = 0; i < 400000; ++i) {
        const int64_t v = int64_t(r.sized());
        const int s = int(r.next() % 64);
        CHECK(rtfx_rne_sar64(v, s) == int64_t(rne_ref(v, s)));
        const i128 w = i128((u128(r.sized()) << 64) | r.sized());
        const int t = int(r.next() % 128);
        CHECK(to(rtfx_rne_sar128(from(u128(w)), t)) == u128(rne_ref(w, t)));
    }
    // The ties, by hand: 5/2 -> 2, 7/2 -> 4, -5/2 -> -2, -7/2 -> -4, 3/4 -> 1, -1/2 -> 0.
    CHECK(rtfx_rne_sar64(5, 1) == 2 && rtfx_rne_sar64(7, 1) == 4);
    CHECK(rtfx_rne_sar64(-5, 1) == -2 && rtfx_rne_sar64(-7, 1) == -4);
    CHECK(rtfx_rne_sar64(3, 2) == 1 && rtfx_rne_sar64(-1, 1) == 0);
    // Shifts past the width give the rounded value, 0 (|v| <= 2^63 or 2^127, so at most a tie at -1/2).
    const int64_t lo64 = std::numeric_limits<int64_t>::min();
    CHECK(rtfx_rne_sar64(lo64, 63) == -1 && rtfx_rne_sar64(lo64, 64) == 0 && rtfx_rne_sar64(-1, 64) == 0);
    const rtfx_u128 top = rtfx_mk(0x7fffffffffffffffull, ~0ull), bottom = rtfx_mk(0x8000000000000000ull, 0);
    CHECK(rtfx_eq(rtfx_rne_sar128(top, 127), rtfx_mk(0, 1)));
    CHECK(rtfx_eq(rtfx_rne_sar128(bottom, 127), rtfx_from_i64(-1)));
    for (int sh : {128, 129, 130, 200, 1000}) {
        CHECK(rtfx_eq(rtfx_rne_sar128(top, sh), rtfx_mk(0, 0)));
        CHECK(rtfx_eq(rtfx_rne_sar128(bottom, sh), rtfx_mk(0, 0)));
        CHECK(rtfx_eq(rtfx_rne_sar128(rtfx_mk(0, 1), sh), rtfx_mk(0, 0)));
        CHECK(rtfx_rne_sar64(std::numeric_limits<int64_t>::max(), sh) == 0 && rtfx_rne_sar64(lo64, sh) == 0);
    }
}

RT_TEST(isqrt_and_the_integer_reciprocal_sqrt_meet_their_definitions) {
    Rng r{3};
    for (int i = 0; i < 20000; ++i) {
        const u128 n = (u128(r.sized()) << 64) | r.sized();
        const uint64_t q = rtfx_isqrt128(from(n));
        CHECK(u128(q) * q <= n);
        CHECK(q == UINT64_MAX || u128(q + 1) * (q + 1) > n);
        CHECK(q == isqrt_ref(n));
        if (n != 0) {
            const int k = int(r.next() % 64);
            const uint64_t rs = rtfx_rsqrt(from(n), k);
            CHECK(rs == isqrt_ref((u128(1) << (2 * k)) / n));
        }
    }
    CHECK(rtfx_isqrt128(rtfx_mk(0, 0)) == 0 && rtfx_isqrt128(rtfx_mk(~0ull, ~0ull)) == UINT64_MAX);
    // 1/sqrt(4) at k = 32 is 2^31 exactly.
    CHECK(rtfx_rsqrt(rtfx_mk(0, 4), 32) == (uint64_t(1) << 31));
}

RT_TEST(the_exp2_table_is_the_committed_one) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; ++i) h = fnv(h, rtfx_exp2_tab[i]);
    std::printf("  exp2 table digest %016llx\n", (unsigned long long)h);
    CHECK(h == RTFX_EXP2_DIGEST);
    // The digests file is the contract; the header's digest must be the one recorded there.
    std::ifstream f("native/rt/fx_digests.txt");  // run from the repository root, as run_tests.sh does
    CHECK(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    CHECK(ss.str().find(std::string("exp2_tab ") + RTFX_EXP2_DIGEST_TEXT) != std::string::npos);
}

RT_TEST(exp2_is_within_its_bound_of_the_exact_value) {
    // The reference is double-double (tests/rt_dd.h, about 2^-104): long double is only 53 bits on Apple arm64,
    // too coarse to resolve a 2^-53 bound (night of 2026-12-22: 2.2e-16 read against 1.1e-16).
    Rng r{4};
    double worst = 0;
    for (int i = 0; i < 300000; ++i) {
        const uint32_t f = uint32_t(r.next());
        const rtdd::dd exact = rtdd::exp2_unit(rtdd::ldexp(rtdd::dd::from_i64(int64_t(f)), -32));
        const rtdd::dd got = rtdd::ldexp(rtdd::dd::from_i64(int64_t(rtfx_exp2_frac(f))), -62);
        const double rel = double(rtdd::fabs(got - exact) / exact);
        if (rel > worst) worst = rel;
    }
    std::printf("  exp2 worst relative error %.3e (bound 2^-53 = %.3e)\n", worst, std::ldexp(1.0, -53));
    CHECK(worst < std::ldexp(1.0, -53));
    // Monotone across table boundaries, and exact at the entries.
    for (uint32_t i = 1; i < 4096; ++i) {
        const uint32_t f = i << 20;
        CHECK(rtfx_exp2_frac(f) == rtfx_exp2_tab[i]);
        CHECK(rtfx_exp2_frac(f - 1) < rtfx_exp2_frac(f));
    }
    // The signed form: 2^-1.5 and 2^3.
    int32_t e = 0;
    const uint64_t m = rtfx_exp2(int64_t(-3) << 31, &e);
    const rtdd::dd want = rtdd::exp2_unit(rtdd::dd(0.5)) * rtdd::dd(0.25);  // 2^-1.5
    CHECK(double(rtdd::fabs(rtdd::ldexp(rtdd::dd::from_i64(int64_t(m)), e) - want)) < std::ldexp(1.0, -53));
    CHECK(rtfx_exp2(int64_t(3) << 32, &e) == (uint64_t(1) << 62) && e == 3 - 62);
}

RT_TEST(bf16_vectors_convert_exactly_and_requantize_with_one_rounding) {
    // bf16 bits of 1.0, -3.0, 0.5, 2^-30 (more than 22 binades down: rounded on the grid), a subnormal (zero).
    const rtfx_u16 x[5] = {0x3f80, 0xc040, 0x3f00, 0x3080, 0x0001};
    rt::FxVec v;
    CHECK(rt::fx_from_bf16(x, 5, v));
    // Largest is -3.0 = -192 * 2^-6; grid 2^-28 (192 << 22 has its top bit at 29).
    CHECK(v.e == 128 - 156);
    CHECK(v.m[0] == (1 << 28) && v.m[1] == -(3 << 28) && v.m[2] == (1 << 27));
    CHECK(v.m[3] == 0 && v.m[4] == 0);  // 2^-30 is a quarter of the grid step: rounds to 0
    const rtfx_u16 bad[2] = {0x3f80, 0x7f80};
    CHECK(!rt::fx_from_bf16(bad, 2, v));
    // Every normal bf16 within 22 binades of the largest is exact on the grid.
    for (uint32_t b = 0x0080; b < 0x7f80; b += 37) {
        const rtfx_u16 p[2] = {rtfx_u16(b), rtfx_u16(b | 0x8000)};
        CHECK(rt::fx_from_bf16(p, 2, v));
        const int be = int((b >> 7) & 0xff);
        const long double want = std::ldexp((long double)(128 | (b & 0x7f)), be - 134);
        CHECK(std::ldexp((long double)v.m[0], v.e) == want && v.m[1] == -v.m[0]);
    }
    // Requantization: wide values onto the bit-29 grid, ties to even, one rounding.
    std::vector<rtfx_u128> w = {rtfx_from_i64(int64_t(3) << 40), rtfx_from_i64(-(int64_t(1) << 40)),
                                rtfx_from_i64((int64_t(1) << 10) + (int64_t(1) << 9))};
    const rt::FxVec q = rt::fx_requant(w, -50);
    // msb of 3 << 40 is 41: shift 12, e = -38.
    CHECK(q.e == -38 && q.m[0] == (3 << 28) && q.m[1] == -(1 << 28));
    CHECK(q.m[2] == 0);  // 1.5 * 2^10 / 2^12 = 0.375 -> 0
    const rt::FxVec n = rt::fx_requant({rtfx_from_i64(5), rtfx_from_i64(-2)}, 7);
    CHECK(n.e == 7 - 27 && n.m[0] == 5 << 27 && n.m[1] == -(2 << 27));  // narrow values: exact left shift
}

RT_TEST(no_float_type_appears_in_the_shared_text) {
    const std::string t = rtfx_source_text();
    for (const char* bad : {"float", "double", "half", "bfloat"}) CHECK(t.find(bad) == std::string::npos);
    // And the Metal text carries the table's values, not the macro's name alone.
    const std::string m = rtfx_metal_header();
    CHECK(m.find("0x4002c5d7bff71dafful") == std::string::npos);
    CHECK(m.find("0x4002c5d7bff71daful") != std::string::npos);
    CHECK(m.find("thread rtfx_i32*") != std::string::npos);
}

// One FNV-1a digest over fixed cases of every function: the contract's bits, the same under every compiler and flag
// set (and, on the M1, the Metal text's).
RT_TEST(the_digest_of_the_fixed_cases) {
    Rng r{29};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; ++i) {
        // One draw a statement: the order of a call's arguments is unspecified, and clang and g++ differ.
        const uint64_t a_hi = r.sized(), a_lo = r.sized(), b_hi = r.sized(), b_lo = r.sized() | 1;
        const rtfx_u128 a = rtfx_mk(a_hi, a_lo), b = rtfx_mk(b_hi, b_lo);
        const int s = int(r.next() % 128);
        const int64_t pa = int64_t(r.next()), pb = int64_t(r.next());
        const rtfx_u128 p = rtfx_mul_i64(pa, pb);
        const rtfx_u128 d = rtfx_div128(a, b);
        const rtfx_u128 q = rtfx_rne_sar128(p, s);
        h = fnv(fnv(h, p.lo), p.hi);
        h = fnv(fnv(h, d.lo), d.hi);
        h = fnv(fnv(h, q.lo), q.hi);
        h = fnv(h, uint64_t(rtfx_rne_sar64(int64_t(r.next()), s % 64)));
        h = fnv(h, rtfx_isqrt128(a));
        h = fnv(h, rtfx_rsqrt(b, s % 64));
        int32_t e = 0;
        h = fnv(h, rtfx_exp2(int64_t(r.next()) >> 20, &e));
        h = fnv(h, uint64_t(uint32_t(e)));
        const rtfx_u16 xb = rtfx_u16(r.next());
        // Within the function's domain: the value's exponent at most 54 above the grid (fx_from_bf16 keeps it <= 22).
        const int ev = int((xb >> 7) & 0xff) - 134 - 54 + int(r.next() % 80);
        h = fnv(h, uint64_t(rtfx_bf16_to_fx(xb, ev)));
    }
    std::printf("  digest %016llx\n", (unsigned long long)h);
    CHECK(h == 0x47a3fa4732b984dcULL);
}

int main() { return rt_test::run_all(); }

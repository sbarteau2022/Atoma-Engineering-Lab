// Provenance: written in Atoma-Engineering-Lab for packet T-S1d (ONE_MIND.md 3.4.5.4). No source counterpart.
// PROPOSED.
//
// The C++ twin of the exact quantized matrix-vector product (rt_exact_qmv.h), with no MLX: its conversion of
// 64-bit integers, its error against a long-double product, that its result does not depend on the order of a
// row's integer adds, and one digest over fixed cases that every compiler and flag set must give (CI and the M1
// build it with -O3 -march=native -ffp-contract=fast too).
#include "rt_exact_qmv.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double u = std::max(unit(), 1e-300), v = unit();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

rtpm_u16 to_bf16(double v) { return rtpm_bf16(float(v)); }

struct Case {
    int k, out, bits;
    std::vector<rtpm_u32> w;
    std::vector<rtpm_u16> scales, biases;
};

// A random affine matrix: q uniform, scales near 1/(2^bits) of a row's range, biases of either sign.
Case make_case(Rng& r, int k, int out, int bits) {
    Case c{k, out, bits, {}, {}, {}};
    const int g_count = k / 64, per_word = 32 / bits;
    c.w.assign(size_t(out) * size_t(k / per_word), 0);
    for (size_t i = 0; i < c.w.size(); ++i) c.w[i] = rtpm_u32(r.next());
    for (int i = 0; i < out * g_count; ++i) {
        c.scales.push_back(to_bf16((0.5 + r.unit()) * 0.02 / double(1 << bits)));
        c.biases.push_back(to_bf16(-0.01 + 0.02 * r.unit()));
    }
    return c;
}

int q_at(const Case& c, int row, int i) {
    const int per_word = 32 / c.bits;
    const rtpm_u32 word = c.w[size_t(row) * size_t(c.k / per_word) + size_t(i / per_word)];
    return int((word >> (c.bits * (i % per_word))) & ((1u << c.bits) - 1));
}

// The contract's value of row `row` for vector x, in long double: the windowed x, the exact weights.
long double reference(const Case& c, const rtpm_u16* x, int row, long double* mag) {
    const rt::ExactVec info = rt::exact_vec_info(x, c.k);
    long double sum = 0, abs_sum = 0;
    for (int i = 0; i < c.k; ++i) {
        const rtex_i32 e = rtex_x_exp(x[i]);
        if (e == 0 || e < info.emax - RTEX_W) continue;
        const int g = i / 64;
        const long double w = (long double)rtpm_bf16_f(c.scales[size_t(row * (c.k / 64) + g)]) * q_at(c, row, i) +
                              (long double)rtpm_bf16_f(c.biases[size_t(row * (c.k / 64) + g)]);
        const long double t = w * (long double)rtpm_bf16_f(x[i]);
        sum += t;
        abs_sum += std::fabs(t);
    }
    *mag = abs_sum;
    return sum;
}

std::vector<rtpm_u16> run(const Case& c, const std::vector<rtpm_u16>& x, int m) {
    std::vector<rtpm_u16> y(size_t(m) * size_t(c.out));
    rt::exact_qmv_cpu(x.data(), c.w.data(), c.scales.data(), c.biases.data(), y.data(), m, c.k, c.out, c.bits);
    return y;
}

// Activations like a hidden state: mostly unit-scale normal values, a few large ones, a few tiny, some zeros.
std::vector<rtpm_u16> make_x(Rng& r, int m, int k) {
    std::vector<rtpm_u16> x(size_t(m) * size_t(k));
    for (auto& v : x) {
        const double u = r.unit();
        double a = r.normal();
        if (u < 0.01) a *= 64.0;
        else if (u < 0.03) a *= 1e-9;
        else if (u < 0.05) a = 0.0;
        v = to_bf16(a);
    }
    return x;
}

RT_TEST(int64_to_float_rounds_to_nearest_even) {
    Rng r{7};
    const int64_t edges[] = {0,          1,          -1,         16777215,   16777216,   16777217,  16777218,
                             16777219,   33554431,   -33554433,  (1LL << 40) + (1LL << 16), (1LL << 40) + (1LL << 16) + 1,
                             (1LL << 62) - 1, -((1LL << 62) - 1), (1LL << 61) + (1LL << 37), (1LL << 61) + 3 * (1LL << 37)};
    for (int64_t v : edges) CHECK(rtpm_bits(rtex_i64_f(v)) == rtpm_bits(float(v)));
    int bad = 0;
    for (int i = 0; i < 2000000; ++i) {
        const int sh = int(r.next() % 63);
        int64_t v = int64_t(r.next() >> (sh + 1));
        if (r.next() & 1) v = -v;
        if (rtpm_bits(rtex_i64_f(v)) != rtpm_bits(float(v))) ++bad;
    }
    CHECK(bad == 0);
}

RT_TEST(ldexp_is_exact_or_a_signed_zero) {
    CHECK(rtex_ldexp(1.5f, 3) == 12.0f);
    CHECK(rtex_ldexp(1.0f, -126) == RTPM_F(0x00800000u));
    CHECK(rtpm_bits(rtex_ldexp(1.0f, -127)) == 0u);
    CHECK(rtpm_bits(rtex_ldexp(-1.0f, -127)) == 0x80000000u);
    CHECK(std::isinf(rtex_ldexp(1.0f, 128)));
    CHECK(rtex_ldexp(0.0f, 50) == 0.0f);
}

RT_TEST(pack_reads_a_bf16_as_its_windowed_integer) {
    // 1.0 is m = 128, biased exponent 127; with emax 127 its shift is RTEX_W.
    const rtpm_u16 one = 0x3f80u, neg_two = 0xc000u;
    CHECK(rtex_x_pack(one, 127) == 128 * 256 + RTEX_W);
    CHECK(rtex_x_pack(neg_two, 128) == -128 * 256 + RTEX_W);
    CHECK(rtex_term(3, rtex_x_pack(one, 127)) == (int64_t(3 * 128) << RTEX_W));
    CHECK(rtex_term(3, rtex_x_pack(neg_two, 128)) == -(int64_t(3 * 128) << RTEX_W));
    CHECK(rtex_x_pack(0x0001u, 127) == 0);                  // subnormal: zero
    CHECK(rtex_x_pack(one, 127 + RTEX_W + 1) == 0);         // below the window: zero
    CHECK(rtex_x_pack(one, 127 + RTEX_W) == 128 * 256 + 0);  // the window's last bit
}

// Each output within half a bfloat16 ulp of the long-double value plus the float rounding of the group values and
// the tree (log2 G + 3 roundings of 2^-24 on the row's magnitude); and how many are the correctly rounded bf16.
RT_TEST(error_against_long_double) {
    Rng r{11};
    for (int bits : {8, 4}) {
        for (int k : {1024, 3584, 2048}) {
            const int out = 96, m = 3;
            const Case c = make_case(r, k, out, bits);
            const auto x = make_x(r, m, k);
            const auto y = run(c, x, m);
            int exact = 0, over = 0;
            double worst = 0;
            for (int v = 0; v < m; ++v)
                for (int row = 0; row < out; ++row) {
                    long double mag = 0;
                    const long double ref = reference(c, x.data() + size_t(v) * size_t(k), row, &mag);
                    const float got = rtpm_bf16_f(y[size_t(v) * size_t(out) + size_t(row)]);
                    const float rounded = rtpm_bf16_f(to_bf16(double(ref)));
                    if (got == rounded) ++exact;
                    const double ulp = std::ldexp(1.0, std::ilogb(double(std::fabs(ref)) + 1e-300) - 7);
                    const double bound = 0.5 * ulp + double(mag) * std::ldexp(1.0, -24) * (std::log2(k / 64.0) + 4);
                    const double err = double(std::fabs((long double)got - ref));
                    worst = std::max(worst, err / bound);
                    if (err > bound) ++over;
                }
            std::printf("  bits=%d k=%d: %d of %d correctly rounded, worst error/bound %.3f\n", bits, k, exact,
                        m * out, worst);
            CHECK(over == 0);
        }
    }
}

// The integer sums are the same in any order: a row computed from a permuted copy of its groups' terms gives the
// same S_g. Shown by summing the terms of rtex_dot8 backwards.
RT_TEST(group_sum_is_order_free) {
    Rng r{13};
    for (int t = 0; t < 2000; ++t) {
        rtpm_u32 w[16];
        rtex_i32 xp[64];
        for (auto& v : w) v = rtpm_u32(r.next());
        std::vector<rtpm_u16> xb(64);
        for (auto& v : xb) v = to_bf16(r.normal() * std::ldexp(1.0, int(r.next() % 40) - 20));
        const rt::ExactVec info = rt::exact_vec_info(xb.data(), 64);
        for (int i = 0; i < 64; ++i) xp[i] = rtex_x_pack(xb[size_t(i)], info.emax);
        rtex_i64 back = 0;
        for (int i = 63; i >= 0; --i) back += rtex_term(int((w[i / 4] >> (8 * (i % 4))) & 0xff), xp[i]);
        CHECK(back == rtex_dot8(w, xp));
    }
}

RT_TEST(a_vector_alone_equals_it_among_others) {
    Rng r{17};
    const Case c = make_case(r, 1024, 64, 4);
    const auto x = make_x(r, 5, 1024);
    const auto all = run(c, x, 5);
    for (int v = 0; v < 5; ++v) {
        const std::vector<rtpm_u16> one(x.begin() + v * 1024, x.begin() + (v + 1) * 1024);
        const auto y = run(c, one, 1);
        CHECK(std::equal(y.begin(), y.end(), all.begin() + v * 64));
    }
}

RT_TEST(a_nonfinite_input_makes_its_vector_nan) {
    Rng r{19};
    const Case c = make_case(r, 1024, 16, 8);
    auto x = make_x(r, 2, 1024);
    x[5] = 0x7f80u;  // +inf in vector 0
    const auto y = run(c, x, 2);
    for (int i = 0; i < 16; ++i) CHECK(y[size_t(i)] == 0x7fc0u);
    bool finite = true;
    for (int i = 16; i < 32; ++i) finite = finite && !std::isnan(rtpm_bf16_f(y[size_t(i)]));
    CHECK(finite);
}

// One FNV-1a digest of the outputs of fixed cases: the contract's bits, the same under every compiler and flag set.
RT_TEST(the_digest_of_the_fixed_cases) {
    Rng r{23};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int bits : {8, 4})
        for (int k : {1024, 3584}) {
            const Case c = make_case(r, k, 128, bits);
            const auto x = make_x(r, 4, k);
            for (rtpm_u16 v : run(c, x, 4)) {
                h ^= v;
                h *= 0x100000001b3ULL;
            }
        }
    std::printf("  digest %016llx\n", (unsigned long long)h);
    CHECK(h == 0x0b0cef958b9c7fe7ULL);
}

RT_TEST(refusals_name_the_hole) {
    CHECK(rt::exact_qmv_refusal(1024, 8, 8, 64, 256, 8, 16).empty());
    CHECK(!rt::exact_qmv_refusal(1024, 8, 8, 32, 256, 8, 16).empty());
    CHECK(!rt::exact_qmv_refusal(1024, 8, 6, 64, 192, 8, 16).empty());
    CHECK(!rt::exact_qmv_refusal(1000, 8, 8, 64, 250, 8, 16).empty());
    CHECK(!rt::exact_qmv_refusal(64 * 257, 8, 8, 64, 64 * 257 / 4, 8, 257).empty());
    CHECK(!rt::exact_qmv_refusal(1024, 8, 8, 64, 256, 8, 15).empty());
}

}  // namespace

RT_TEST_MAIN()

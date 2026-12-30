// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart.
// PROPOSED.
//
// The pinned math (rt_pmath.h) against the digests in pmath_digests.txt, against a float64 reference (by error in
// units in the last place) and on the special values. The error bounds and the digests were first asserted by the
// Rust crate om-pmath, a second implementation giving the same bits, removed when om-fixed superseded it; they are
// asserted here now. Built with whatever flags the caller gives: the M1 packet and CI also build it with -O3
// -march=native -ffp-contract=fast, where a product added outside rtpm_fma would be fused and change a digest.
#include "rt_pmath.h"
#include "tests/pmath_digest.h"
#include "tests/rt_test.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>

namespace {

// The digest of rtpm_div: over the sweep, each value divided by the one 7,919 places further on (so every exponent
// meets many others), then every special value by every special value.
uint64_t pmath_div_digest() {
    const std::vector<uint32_t> in = pmath_sweep();
    const size_t n = in.size();
    std::vector<float> y;
    for (size_t i = 0; i < n; ++i) y.push_back(rtpm_div(rtpm_f(in[i]), rtpm_f(in[(i * 7919 + 1) % n])));
    for (size_t a = n - 12; a < n; ++a)
        for (size_t b = n - 12; b < n; ++b) y.push_back(rtpm_div(rtpm_f(in[a]), rtpm_f(in[b])));
    return pmath_fnv(y.data(), y.size());
}

RT_TEST(the_functions_give_the_digests_in_the_file) {
    const std::map<std::string, uint64_t> want = pmath_digests_file();
    const std::map<std::string, uint64_t> got = {
        {"div", pmath_div_digest()},
        {"exp", pmath_digest([](float x) { return rtpm_exp(x); })},
        {"log", pmath_digest([](float x) { return rtpm_log(x); })},
        {"log1p", pmath_digest([](float x) { return rtpm_log1p(x); })},
        {"recip", pmath_digest([](float x) { return rtpm_recip(x); })},
        {"rsqrt", pmath_digest([](float x) { return rtpm_rsqrt(x); })},
        {"sigmoid", pmath_digest([](float x) { return rtpm_sigmoid(x); })},
        {"silu", pmath_digest([](float x) { return rtpm_silu(x); })},
        {"softplus", pmath_digest([](float x) { return rtpm_softplus(x); })},
    };
    CHECK(want.size() == got.size());
    for (const auto& [name, d] : got) {
        auto it = want.find(name);
        CHECK(it != want.end());
        if (it == want.end()) continue;
        CHECK(it->second == d);
        if (it->second != d)
            std::fprintf(stderr, "  %s: got %016llx, the file says %016llx\n", name.c_str(), (unsigned long long)d,
                         (unsigned long long)it->second);
    }
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The largest error, in units in the last place of the float32 result, over the sweep's finite inputs whose reference
// result is a normal, finite float, against float64 libm (a reference, not a twin). The reference reads its input as
// the contract does: a subnormal as zero.
//
// The bounds are of the sweep. Over all 2^32 inputs, measured once (2026-12-29, x86-64), counting a result only where
// the reference itself is at least 2^-126: exp 0.94, log 0.86, log1p 1.44, recip 0.50, rsqrt 0.85, sigmoid 2.78,
// silu 3.68 and softplus 2.11, which is past the sweep's bound of 2.
double worst(float (*f)(float), double (*r)(double)) {
    double w = 0.0;
    for (uint32_t bits : pmath_sweep()) {
        const float x = rtpm_f(bits);
        if (!std::isfinite(x)) continue;
        const double want = r(static_cast<double>(rtpm_ftz(x)));
        const float narrow = static_cast<float>(want);
        if (!std::isfinite(want) || std::isinf(narrow) || std::fabs(narrow) < FLT_MIN) continue;
        const float ulp = rtpm_f(rtpm_bits(std::fabs(narrow)) + 1) - std::fabs(narrow);
        const double e = std::fabs(static_cast<double>(f(x)) - want) / static_cast<double>(ulp);
        if (e > w) w = e;
    }
    return w;
}

RT_TEST(the_error_is_measured_and_bounded) {
    struct Row {
        const char* name;
        float (*f)(float);
        double (*r)(double);
        double bound;
    };
    const Row rows[8] = {
        {"exp", rtpm_exp, [](double x) { return std::exp(x); }, 1.0},
        {"log", rtpm_log, [](double x) { return std::log(x); }, 1.0},
        {"log1p", rtpm_log1p, [](double x) { return std::log1p(x); }, 2.0},
        {"recip", rtpm_recip, [](double x) { return 1.0 / x; }, 0.5},
        {"rsqrt", rtpm_rsqrt, [](double x) { return 1.0 / std::sqrt(x); }, 1.0},
        {"sigmoid", rtpm_sigmoid, sig, 3.0},
        {"silu", rtpm_silu, [](double x) { return x * sig(x); }, 4.0},
        {"softplus", rtpm_softplus, [](double x) { return std::fmax(x, 0.0) + std::log1p(std::exp(-std::fabs(x))); },
         2.0},
    };
    for (const Row& row : rows) {
        const double w = worst(row.f, row.r);
        std::fprintf(stderr, "  %s: worst %.3f ulp over the sweep\n", row.name, w);
        CHECK(w <= row.bound);
    }
}

RT_TEST(special_values) {
    CHECK(rtpm_exp(0.0f) == 1.0f);
    CHECK(rtpm_exp(-RTPM_INF) == 0.0f);
    CHECK(rtpm_exp(RTPM_INF) == RTPM_INF);
    CHECK(rtpm_log(1.0f) == 0.0f);
    CHECK(rtpm_log(0.0f) == -RTPM_INF);
    CHECK(std::isnan(rtpm_log(-1.0f)));
    CHECK(rtpm_recip(2.0f) == 0.5f);
    CHECK(rtpm_rsqrt(4.0f) == 0.5f);
    CHECK(rtpm_sigmoid(0.0f) == 0.5f);
    CHECK(rtpm_sigmoid(-200.0f) == 0.0f);
    CHECK(rtpm_sigmoid(200.0f) == 1.0f);
    CHECK(rtpm_softplus(200.0f) == 200.0f);
    CHECK(rtpm_div(1.0f, 3.0f) == 1.0f / 3.0f);
}

// The flush-to-zero contract, on the values a device that flushes would change (evidence/m1/ts1c: the M1's GPU).
RT_TEST(subnormals_are_zeros_of_their_sign) {
    const float sub = rtpm_f(1u);
    CHECK(rtpm_bits(rtpm_ftz(sub)) == 0u);
    CHECK(rtpm_bits(rtpm_ftz(-sub)) == 0x80000000u);
    CHECK(rtpm_ftz(FLT_MIN) == FLT_MIN);
    CHECK(rtpm_bits(rtpm_log1p(sub)) == 0u);  // not the subnormal back
    CHECK(rtpm_log(sub) == -RTPM_INF);
    CHECK(rtpm_rsqrt(sub) == RTPM_INF);
    CHECK(rtpm_exp(-100.0f) == 0.0f);  // e^-100 is below the normal range
    CHECK(rtpm_recip(FLT_MAX) == 0.0f);
    CHECK(rtpm_sigmoid(-100.0f) == 0.0f);
    CHECK(rtpm_div(1e-30f, 1e10f) == 0.0f);
    CHECK(rtpm_div(1e-30f, 1e-10f) == 1e-30f / 1e-10f);
}

}  // namespace

int main() { return rt_test::run_all(); }

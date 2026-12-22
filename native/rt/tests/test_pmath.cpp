// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart.
// PROPOSED.
//
// The C++ twin of the pinned math (rt_pmath.h) gives the digests in pmath_digests.txt over the same sweep that
// crates/om-pmath/tests/pmath.rs hashes, so the two are the same bit for bit wherever both run. Built with whatever
// flags the caller gives: the M1 packet and CI also build it with -O3 -march=native -ffp-contract=fast, where a
// product added outside rtpm_fma would be fused and change a digest.
#include "rt_pmath.h"
#include "tests/pmath_digest.h"
#include "tests/rt_test.h"

#include <cstdio>
#include <map>
#include <string>

namespace {

RT_TEST(the_cpp_twin_gives_the_digests_of_the_rust_crate) {
    const std::map<std::string, uint64_t> want = pmath_digests_file();
    const std::map<std::string, uint64_t> got = {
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

RT_TEST(special_values) {
    CHECK(rtpm_exp(0.0f) == 1.0f);
    CHECK(rtpm_log(1.0f) == 0.0f);
    CHECK(rtpm_recip(2.0f) == 0.5f);
    CHECK(rtpm_rsqrt(4.0f) == 0.5f);
    CHECK(rtpm_sigmoid(0.0f) == 0.5f);
    CHECK(rtpm_div(1.0f, 3.0f) == 1.0f / 3.0f);
    CHECK(std::isnan(rtpm_log(-1.0f)));
}

}  // namespace

int main() { return rt_test::run_all(); }

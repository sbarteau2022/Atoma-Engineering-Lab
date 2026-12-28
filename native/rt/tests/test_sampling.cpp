// Provenance: written in this repository, 2026-12-19, for the outside audit of the native runtime (ONE_MIND.md
// 8.4.21, finding H1). Portable: rt_sampling.h is a header and needs no MLX.
// What is tested: check_logits refuses an empty row and a row with a NaN or an infinity, naming the first such
// index; it passes every finite row; and on rows it passes, sample_token is what it was (greedy argmax with the
// lowest index on ties, seeded draws fixed by seed, sequence and position, and inside top_k).
// What the refusal is for is shown, not assumed: the last test runs the greedy rule on a NaN-first row and records
// that it answers index 0 whatever the other values are, which is the wrong token returned as a good one.
#include "../rt_sampling.h"
#include "../rt_tops.h"
#include "rt_test.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

namespace {

const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();

rt_sample_spec seeded(uint64_t seed, float temp, uint32_t top_k, float top_p) {
    rt_sample_spec s{};
    s.kind = RT_SAMPLE_SEEDED;
    s.seed = seed;
    s.temperature = temp;
    s.top_k = top_k;
    s.top_p = top_p;
    return s;
}

std::vector<float> ramp(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float((i * 37) % 11) - 4.5f + 0.01f * float(i);
    return v;
}

}  // namespace

RT_TEST(finite_rows_pass) {
    size_t at = 99;
    CHECK(rt::check_logits(ramp(1), &at) == RT_OK && at == 0);
    CHECK(rt::check_logits(ramp(64), &at) == RT_OK);
    std::vector<float> edge = {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(), 0.0f, -0.0f,
                               std::numeric_limits<float>::denorm_min()};
    CHECK(rt::check_logits(edge, &at) == RT_OK);
    CHECK(rt::check_logits(edge.data(), edge.size(), nullptr) == RT_OK);
}

RT_TEST(an_empty_row_is_refused) {
    size_t at = 99;
    CHECK(rt::check_logits(std::vector<float>{}, &at) == RT_INTERNAL && at == 0);
    CHECK(rt::check_logits(nullptr, 0, nullptr) == RT_INTERNAL);
}

RT_TEST(a_non_finite_value_is_refused_at_its_first_index) {
    for (float bad : {kNaN, kInf, -kInf}) {
        for (size_t where : {size_t(0), size_t(1), size_t(31), size_t(63)}) {
            std::vector<float> v = ramp(64);
            v[where] = bad;
            size_t at = 99;
            CHECK(rt::check_logits(v, &at) == RT_INTERNAL);
            CHECK(at == where);
        }
    }
    std::vector<float> two = ramp(64);
    two[40] = kInf;
    two[7] = kNaN;
    size_t at = 0;
    CHECK(rt::check_logits(two, &at) == RT_INTERNAL && at == 7);
}

RT_TEST(greedy_on_a_passed_row_is_the_lowest_index_of_the_maximum) {
    std::vector<float> v = ramp(64);
    v[20] = 100.0f;
    v[45] = 100.0f;
    CHECK(rt::check_logits(v, nullptr) == RT_OK);
    CHECK(rt::sample_token(v, rt_sample_spec{}, 3, 9) == 20);
}

RT_TEST(seeded_on_a_passed_row_is_fixed_by_its_inputs_and_stays_in_top_k) {
    const std::vector<float> v = ramp(64);
    CHECK(rt::check_logits(v, nullptr) == RT_OK);
    const rt_sample_spec sp = seeded(1234, 0.8f, 5, 0.95f);
    std::vector<uint32_t> idx(64);
    for (uint32_t i = 0; i < 64; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
    const std::set<uint32_t> top(idx.begin(), idx.begin() + 5);
    std::set<uint32_t> seen;
    for (uint32_t pos = 0; pos < 400; ++pos) {
        const uint32_t t = rt::sample_token(v, sp, 7, pos);
        CHECK(t == rt::sample_token(v, sp, 7, pos));
        CHECK(top.count(t) == 1);
        seen.insert(t);
    }
    CHECK(seen.size() > 1);  // it draws, it does not always return one token
}

// The fault the refusal closes, measured on the rule itself. A NaN in slot 0 makes every `logits[i] > logits[best]`
// false, so the greedy rule answers 0 for any row; check_logits is what stops the caller from taking that answer.
// rt_tops.h: the best of a row are what a stable sort puts first, on bfloat16 bits (whose ties are common) and
// on float32, at lengths around the block the scan reads at once.
RT_TEST(the_ranks_of_a_row_are_a_stable_sorts) {
    for (const size_t n : {size_t(64), size_t(65), size_t(255), size_t(256), size_t(257), size_t(1000), size_t(248320)})
        for (uint64_t seed = 1; seed <= 6; ++seed) {
            std::vector<uint16_t> bits(n);
            std::vector<float> wide(n);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t r = rt::sampling_splitmix64(seed * 1000003 + i);
                // Sign, an exponent near 1 and the seven bits after it: few values, many ties. Odd seeds: negatives only.
                bits[i] = uint16_t(((r & 1) | (seed & 1)) << 15 | (0x3f00 + ((r >> 8) & 0x3ff)));
                wide[i] = rt::top_value(bits[i]);
            }
            std::vector<uint32_t> order(n);
            std::iota(order.begin(), order.end(), 0u);
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return wide[a] > wide[b]; });
            const auto a = rt::top_ids<64>(bits.data(), n), b = rt::top_ids<64>(wide.data(), n);
            const auto c = rt::top_ids<8>(bits.data(), n);
            CHECK(std::equal(a.begin(), a.end(), order.begin()));
            CHECK(std::equal(b.begin(), b.end(), order.begin()));
            CHECK(std::equal(c.begin(), c.end(), order.begin()));
        }
}

RT_TEST(the_odds_of_a_rows_best_are_minus_their_log_probability) {
    // Four tokens at e^0, e^-1, e^-2, e^-3 and many far below.
    std::vector<float> row(100, -200.0f);
    row[7] = 0.0f;
    row[3] = -1.0f;
    row[90] = -2.0f;
    row[12] = -3.0f;
    const auto ids = rt::top_ids<8>(row.data(), row.size());
    const double lse = rt::log_sum_exp(row.data(), row.size());
    const double sum = std::log(1.0 + std::exp(-1.0) + std::exp(-2.0) + std::exp(-3.0));
    CHECK(std::fabs(lse - sum) < 1e-12);
    const auto odds = rt::top_odds(row.data(), ids, lse);
    for (size_t j = 0; j < 4; ++j) CHECK(odds[j] == uint32_t(std::lround((sum + double(j)) * 1000)));
    // What is out of the field's range is held at its end, on both sides.
    row.assign(8, -300.0f);
    row[0] = 300.0f;
    CHECK(rt::top_odds(row.data(), rt::top_ids<8>(row.data(), 8), 300.0)[1] == 65535u);
    CHECK(rt::top_odds(row.data(), rt::top_ids<8>(row.data(), 8), -301.0)[1] == 0u);
}

RT_TEST(the_greedy_rule_answers_zero_on_a_nan_first_row_and_the_check_refuses_that_row) {
    for (uint32_t winner : {5u, 33u, 63u}) {
        std::vector<float> v = ramp(64);
        v[winner] = 1000.0f;
        CHECK(rt::sample_token(v, rt_sample_spec{}, 1, 0) == winner);
        v[0] = kNaN;
        CHECK(rt::sample_token(v, rt_sample_spec{}, 1, 0) == 0);  // wrong, and it looks like a token
        size_t at = 99;
        CHECK(rt::check_logits(v, &at) == RT_INTERNAL && at == 0);
    }
}

int main() { return rt_test::run_all(); }

// Provenance: written in this repository for packet ROWS-CUDA (ONE_MIND.md 3.7.22), 2026-12-28. No source counterpart.
//
// The kernels of rt_cuda_rows.h on the card, as rt_cuda_rows_mlx.h launches them: a token has the bits it has alone,
// among 2 to 8 rows of a product, 2 to 17 tokens of a sequence and 2 to 8 sequences, and the numbers are those of MLX's
// own operation up to rounding. The values spread over 24 powers of two, so that another order of sums would show.
// For a CUDA build only (run_tests.sh names it there); scripts/fx/cuda_text_check.py compiles its texts without a card.
#include "../rt_mlx_device.h"

#include "../rt_cuda_rows_mlx.h"
#include "rt_test.h"

#include <cstring>

namespace mx = mlx::core;

namespace {

mx::Stream stream() { return mx::default_stream(mx::default_device()); }
mx::array spread(const mx::Shape& shape, mx::Dtype type, uint64_t key, float scale = 1.0f) {
    const mx::array size = mx::power(mx::array(2.0f), mx::random::uniform(mx::array(-20.0f), mx::array(4.0f), shape,
                                                                         mx::float32, mx::random::key(key + 1000)));
    return mx::astype(mx::multiply(mx::multiply(mx::random::normal(shape, mx::float32, mx::random::key(key)), size),
                                   mx::array(scale)),
                      type);
}
mx::array part(const mx::array& a, int from, int to) {
    mx::Shape lo(a.ndim(), 0), hi = a.shape();
    lo[0] = from;
    hi[0] = to;
    return mx::slice(a, lo, hi);
}
int differing(const mx::array& a, const mx::array& b) {
    const mx::Dtype as = a.dtype() == mx::bfloat16 ? mx::uint16 : mx::uint32;
    if (a.dtype() != b.dtype() || a.size() != b.size()) return -1;
    return mx::sum(mx::not_equal(mx::view(mx::flatten(a), as), mx::view(mx::flatten(b), as))).item<int>();
}
// The largest difference, in units of the largest value.
float apart(const mx::array& a, const mx::array& b) {
    const mx::array x = mx::astype(mx::flatten(a), mx::float32), y = mx::astype(mx::flatten(b), mx::float32);
    return mx::divide(mx::max(mx::abs(mx::subtract(x, y))), mx::max(mx::abs(y))).item<float>();
}

}  // namespace

RT_TEST(rows_of_a_product_have_the_bits_of_one) {
    const mx::Stream s = stream();
    uint64_t key = 1;
    for (int bits : {8, 4})
        for (auto [out, cols] : {std::pair{4096, 1024}, {3584, 1024}, {1024, 3584}, {16, 1024}, {24, 1024}, {2048, 4096}}) {
            const auto m = mx::quantize(mx::astype(mx::random::normal({out, cols}, mx::float32, mx::random::key(key++)),
                                                   mx::bfloat16), 64, bits);
            CHECK(rt::cuda_rows_takes(m[0], m[1], 64, bits));
            const mx::array x = spread({rt::kCudaRowsMost, cols}, mx::bfloat16, key++);
            std::vector<mx::array> alone;
            for (int r = 0; r < rt::kCudaRowsMost; ++r)
                alone.push_back(rt::cuda_qmv_rows(part(x, r, r + 1), m[0], m[1], m[2], bits, s));
            for (int rows = 2; rows <= rt::kCudaRowsMost; ++rows) {
                const mx::array y = rt::cuda_qmv_rows(part(x, 0, rows), m[0], m[1], m[2], bits, s);
                for (int r = 0; r < rows; ++r) CHECK(differing(part(y, r, r + 1), alone[size_t(r)]) == 0);
            }
            CHECK(apart(mx::concatenate(alone, 0), mx::quantized_matmul(x, m[0], m[1], m[2], true, 64, bits, "affine", s)) < 0.02f);
        }
}

RT_TEST(tokens_of_the_recurrence_have_the_bits_of_one) {
    const mx::Stream s = stream();
    constexpr int Hk = 8, Hv = 8, Dk = 128, Dv = 64, most = 17;
    static_assert(most == rt::kCudaTokensMost);
    const mx::array q = spread({1, most, Hk, Dk}, mx::bfloat16, 1, 0.01f), k = spread({1, most, Hk, Dk}, mx::bfloat16, 2, 0.01f),
                    v = spread({1, most, Hv, Dv}, mx::bfloat16, 3),
                    g = mx::random::uniform(mx::array(0.5f), mx::array(1.0f), {1, most, Hv}, mx::float32, mx::random::key(4)),
                    beta = mx::astype(mx::random::uniform(mx::array(0.0f), mx::array(1.0f), {1, most, Hv}, mx::float32,
                                                          mx::random::key(5)), mx::bfloat16);
    const mx::array states = spread({8, Hv, Dv, Dk}, mx::float32, 6);
    // Tokens [from, to) of one sequence.
    auto tokens = [&](const mx::array& a, int from, int to) {
        mx::Shape lo(a.ndim(), 0), hi = a.shape();
        lo[1] = from;
        hi[1] = to;
        return mx::slice(a, lo, hi);
    };
    auto run = [&](int from, int to, const mx::array& state) {
        return rt::cuda_gdn_rows(tokens(q, from, to), tokens(k, from, to), tokens(v, from, to), tokens(g, from, to),
                                 tokens(beta, from, to), state, s);
    };
    std::vector<mx::array> y, after;
    for (int t = 0; t < most; ++t) {
        const auto one = run(t, t + 1, t == 0 ? part(states, 0, 1) : after.back());
        y.push_back(one[0]);
        after.push_back(one[1]);
    }
    for (int n : {2, 3, 4, 5, 8, 9, 16, 17}) {
        const auto all = run(0, n, part(states, 0, 1));
        CHECK(int(all.size()) == n + 1);
        for (int t = 0; t < n; ++t) {
            CHECK(differing(tokens(all[0], t, t + 1), y[size_t(t)]) == 0);
            CHECK(differing(all[size_t(t) + 1], after[size_t(t)]) == 0);
        }
    }
    // MLX's kernel over the same tokens.
    const auto theirs = mx::fast::gated_delta_update(q, k, v, g, beta, part(states, 0, 1), std::nullopt, s);
    CHECK(apart(mx::concatenate(y, 1), theirs[0]) < 0.02f);
    CHECK(apart(after.back(), theirs[1]) < 1e-4f);
    // The first tokens as one of each of n sequences, a state each.
    auto as_rows = [](const mx::array& a, int n) {
        mx::Shape to = a.shape();
        to[0] = n;
        to[1] = 1;
        mx::Shape hi = a.shape();
        hi[1] = n;
        return mx::reshape(mx::slice(a, mx::Shape(a.ndim(), 0), hi), to);
    };
    for (int n = 2; n <= 8; ++n) {
        const auto all = rt::cuda_gdn_rows(as_rows(q, n), as_rows(k, n), as_rows(v, n), as_rows(g, n), as_rows(beta, n),
                                           part(states, 0, n), s);
        for (int r = 0; r < n; ++r) {
            const auto one = run(r, r + 1, part(states, r, r + 1));
            CHECK(differing(part(all[0], r, r + 1), one[0]) == 0);
            CHECK(differing(part(all[1], r, r + 1), one[1]) == 0);
        }
    }
}

RT_TEST(tokens_of_the_convolution_have_the_bits_of_one) {
    const mx::Stream s = stream();
    constexpr int C = 2560, K = 4, most = 17;
    const mx::array line = spread({1, most + K - 1, C}, mx::bfloat16, 1), taps = spread({C, K, 1}, mx::bfloat16, 2);
    auto window = [&](int t, int n) { return mx::slice(line, {0, t, 0}, {1, t + n + K - 1, C}); };
    std::vector<mx::array> alone, windows;
    for (int t = 0; t < most; ++t) {
        windows.push_back(window(t, 1));
        alone.push_back(rt::cuda_conv_rows(windows.back(), taps, 1, s));
    }
    for (int n = 2; n <= most; ++n) {
        const mx::array y = rt::cuda_conv_rows(window(0, n), taps, n, s),
                        z = rt::cuda_conv_rows(mx::concatenate({windows.begin(), windows.begin() + n}, 0), taps, n, s);
        for (int t = 0; t < n; ++t) {
            CHECK(differing(part(y, t, t + 1), alone[size_t(t)]) == 0);
            CHECK(differing(part(z, t, t + 1), alone[size_t(t)]) == 0);
        }
    }
    CHECK(apart(mx::concatenate(alone, 0), mx::conv1d(line, taps, 1, 0, 1, C, s)) < 0.02f);
}

RT_TEST_MAIN()

// Provenance: written in this repository, 2026-12-27, with native/rt/rt_gdn_token.h. Needs Metal.
// The one-token recurrence on the GPU: a row of a launch of 1 to 8, 16 and 32 rows has the bits it has alone, and both
// the output and the state have the bits of MLX's own one-token-at-a-time kernel (gated_delta_seq), which sums in the
// same order through simd_sum. Several tokens one after another, so that a state the kernel wrote is also one it reads.
#include "../rt_gdn_token.h"
#include "../rt_mlx_device.h"
#include "rt_test.h"

#include <cstdlib>
#include <functional>
#include <vector>

namespace mx = mlx::core;

namespace {

constexpr int kDk = 128, kDv = 128, kTokens = 4;
struct Token { mx::array q, k, v, g, beta; };

mx::Stream gpu() { return mx::default_stream(rt::mlx_device()); }

int differing(const mx::array& a, const mx::array& b) {
    const auto bits = [](const mx::array& x) { return mx::view(mx::contiguous(x), x.dtype() == mx::float32 ? mx::uint32 : mx::uint16); };
    return mx::sum(mx::not_equal(bits(a), bits(b))).item<int>();
}

// Values spread over 16 powers of two, so that a sum taken in another order shows.
mx::array wide(const mx::Shape& shape, mx::Dtype type, uint64_t seed) {
    const auto scale = mx::random::uniform(mx::array(-14.0f), mx::array(2.0f), shape, mx::float32, mx::random::key(seed + 1));
    return mx::astype(mx::multiply(mx::random::normal(shape, mx::float32, mx::random::key(seed)),
                                   mx::power(mx::array(2.0f), scale)), type);
}
mx::array unit(const mx::Shape& shape, mx::Dtype type, uint64_t seed) {
    return mx::astype(mx::random::uniform(mx::array(0.0f), mx::array(1.0f), shape, mx::float32, mx::random::key(seed)), type);
}
mx::array rows(const mx::array& a, int from, int to) {
    mx::Shape lo(a.ndim(), 0), hi = a.shape();
    lo[0] = from;
    hi[0] = to;
    return mx::slice(a, lo, hi);
}
std::vector<Token> tokens(int N, int Hk, int Hv, uint64_t seed) {
    std::vector<Token> out;
    for (int t = 0; t < kTokens; ++t, seed += 10)
        out.push_back({wide({N, 1, Hk, kDk}, mx::bfloat16, seed), wide({N, 1, Hk, kDk}, mx::bfloat16, seed + 2),
                       wide({N, 1, Hv, kDv}, mx::bfloat16, seed + 4), unit({N, 1, Hv}, mx::float32, seed + 6),
                       unit({N, 1, Hv}, mx::bfloat16, seed + 7)});
    return out;
}
// Rows [from, to) through every token: the outputs, then the last state.
std::vector<mx::array> run(const std::vector<Token>& ts, mx::array state, int from, int to, bool mlx) {
    std::vector<mx::array> out;
    state = rows(state, from, to);
    for (const Token& t : ts) {
        const auto at = [&](const mx::array& a) { return rows(a, from, to); };
        if (mlx) {
            auto r = mx::fast::gated_delta_update(at(t.q), at(t.k), at(t.v), at(t.g), at(t.beta), state, std::nullopt, gpu());
            out.push_back(r[0]);
            state = r[1];
        } else {
            auto [y, after] = rt::rt_gdn_token(at(t.q), at(t.k), at(t.v), at(t.g), at(t.beta), state, gpu());
            out.push_back(y);
            state = after;
        }
    }
    out.push_back(state);
    mx::eval(out);
    return out;
}
int differing(const std::vector<mx::array>& a, const std::vector<mx::array>& b, int from, int to) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += differing(rows(a[i], from, to), b[i]);
    return n;
}

void geometry(int Hk, int Hv) {
    int neighbours = 0, mlx = 0, order = 0;
    for (int N : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32}) {
        const auto ts = tokens(N, Hk, Hv, uint64_t(1000 * N + Hv));
        const auto state = wide({N, Hv, kDv, kDk}, mx::float32, uint64_t(1000 * N + Hv + 500));
        const auto together = run(ts, state, 0, N, false);
        mlx += differing(together, run(ts, state, 0, N, true), 0, N);
        for (int r = 0; r < N; ++r) neighbours += differing(together, run(ts, state, r, r + 1, false), r, r + 1);
        // The planted fault: the same sums with their terms in the other order must not give the same bits.
        const auto back = [](const mx::array& a) { return mx::take(a, mx::arange(kDk - 1, -1, -1), -1); };
        auto turned = ts;
        for (Token& t : turned) t.q = back(t.q), t.k = back(t.k);
        order += differing(together[0], run(turned, back(state), 0, N, false)[0]);
    }
    std::printf("heads %d/%d, 1 to 8, 16 and 32 rows, %d tokens: %d values differ from the row alone, %d from MLX's "
                "sequential kernel; the terms in the other order change %d\n", Hk, Hv, kTokens, neighbours, mlx, order);
    CHECK(order > 0);
    CHECK(neighbours == 0);
    CHECK(mlx == 0);
}

}  // namespace

RT_TEST(each_row_has_its_own_bits_and_mlxs_at_16_heads) { geometry(16, 16); }
RT_TEST(each_row_has_its_own_bits_and_mlxs_at_16_key_and_32_value_heads) { geometry(16, 32); }
RT_TEST(what_the_kernel_does_not_take_is_refused_before_launch) {
    const auto refused = [](int T, int Dk, mx::Dtype state) {
        const auto x = mx::zeros({1, T, 16, Dk}, mx::bfloat16), v = mx::zeros({1, T, 16, 128}, mx::bfloat16);
        const auto g = mx::zeros({1, T, 16}, mx::float32);
        try {
            (void)rt::rt_gdn_token(x, x, v, g, g, mx::zeros({1, 16, 128, Dk}, state), gpu());
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(refused(2, 128, mx::float32));
    CHECK(refused(1, 64, mx::float32));
    CHECK(refused(1, 128, mx::bfloat16));
    CHECK(!refused(1, 128, mx::float32));
}

int main() {
    // MLX 0.32.5 keeps the kernel of the first call; 1 is its sequential one, here the other side of the comparison.
    setenv("MLX_GATED_DELTA_CHUNK", "1", 1);
    return rt_test::run_all();
}

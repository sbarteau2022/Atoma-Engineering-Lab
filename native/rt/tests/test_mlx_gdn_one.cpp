// Provenance: written in this repository (2026-12-29, packet GDN-ONE).
// rt_gdn_one.h on Metal: a sequence's output and state have the same bits alone and as any row of a call of up to 16,
// they are near those of MLX's own update, and a call the kernel is not cut for is refused before anything is launched.
//
// The keys, values and states spread over many powers of two, so that adding them in another order gives other bits.
#include "../rt_gdn_one.h"
#include "../rt_mlx_device.h"
#include "rt_test.h"

#include <cstdio>
#include <stdexcept>

namespace mx = mlx::core;

namespace {

constexpr int kRows = 16, kHk = 8, kHv = 16, kDk = 128, kDv = 64;

struct Inputs {
    mx::array q, k, v, g, beta, state;
    Inputs row(int from, int to) const {
        const auto part = [&](const mx::array& x) {
            mx::Shape lo(x.ndim(), 0), hi = x.shape();
            lo[0] = from, hi[0] = to;
            return mx::slice(x, lo, hi);
        };
        return {part(q), part(k), part(v), part(g), part(beta), part(state)};
    }
    std::vector<mx::array> ours(const mx::Stream& s) const { return rt::gdn_one(q, k, v, g, beta, state, s); }
};

Inputs inputs() {
    uint64_t n = 0;
    const auto normal = [&](const mx::Shape& shape, float low, mx::Dtype type) {
        const auto size = mx::random::uniform(mx::array(low), mx::array(0.0f), shape, mx::float32, mx::random::key(n));
        const auto x = mx::multiply(mx::random::normal(shape, mx::float32, mx::random::key(100 + n)),
                                    mx::power(mx::array(2.0f), size));
        ++n;
        return mx::astype(x, type);
    };
    const auto unit = [&](mx::Dtype type) {
        return mx::astype(mx::random::uniform(mx::array(0.05f), mx::array(0.95f), {kRows, 1, kHv}, mx::float32,
                                              mx::random::key(200 + n++)), type);
    };
    // Keys of about unit length, as the model's, so that the update neither grows nor vanishes.
    const auto near = [](const mx::array& x) { return mx::multiply(x, mx::array(0.2f, x.dtype())); };
    return {near(normal({kRows, 1, kHk, kDk}, -8.0f, mx::bfloat16)), near(normal({kRows, 1, kHk, kDk}, -8.0f, mx::bfloat16)),
            normal({kRows, 1, kHv, kDv}, -8.0f, mx::bfloat16),       unit(mx::float32),
            unit(mx::bfloat16),                                      normal({kRows, kHv, kDv, kDk}, -16.0f, mx::float32)};
}

int differing(const mx::array& a, const mx::array& b) {
    const auto bits = [](const mx::array& x) { return mx::view(x, x.dtype() == mx::float32 ? mx::uint32 : mx::uint16); };
    return mx::sum(mx::not_equal(bits(a), bits(b))).item<int>();
}

bool refused(const Inputs& in) {
    try {
        (void)in.ours(mx::default_stream(rt::mlx_device()));
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

RT_TEST(each_row_of_1_to_16_has_the_bits_of_its_sequence_alone) {
    const mx::Stream s = mx::default_stream(rt::mlx_device());
    const Inputs all = inputs();
    std::vector<std::vector<mx::array>> alone;
    for (int r = 0; r < kRows; ++r) alone.push_back(all.row(r, r + 1).ours(s));
    CHECK(differing(alone[0][0], alone[1][0]) > 0);  // equal rows would show nothing
    int wrong = 0;
    for (int rows = 2; rows <= kRows; ++rows) {
        const auto together = all.row(0, rows).ours(s);
        for (int r = 0; r < rows; ++r) {
            wrong += differing(mx::slice(together[0], {r, 0, 0, 0}, {r + 1, 1, kHv, kDv}), alone[size_t(r)][0]);
            wrong += differing(mx::slice(together[1], {r, 0, 0, 0}, {r + 1, kHv, kDv, kDk}), alone[size_t(r)][1]);
        }
    }
    std::printf("rows 2 to %d: %d values differ from the sequence alone\n", kRows, wrong);
    CHECK(wrong == 0);
}

RT_TEST(the_output_and_the_state_are_near_those_of_mlx) {
    const mx::Stream s = mx::default_stream(rt::mlx_device());
    const Inputs in = inputs();
    const auto ours = in.ours(s);
    const auto theirs = mx::fast::gated_delta_update(in.q, in.k, in.v, in.g, in.beta, in.state, std::nullopt, s);
    for (size_t i : {0, 1}) {
        const auto a = mx::astype(ours[i], mx::float32), b = mx::astype(theirs[i], mx::float32);
        const float off = mx::max(mx::abs(mx::subtract(a, b))).item<float>(), size = mx::max(mx::abs(b)).item<float>();
        std::printf("%s: %g off, of %g at most\n", i ? "state" : "output", double(off), double(size));
        CHECK(size > 0);
        CHECK(off <= (i ? 1e-5f : 1e-2f) * size);  // the state is float32, the output bfloat16 (8 bits)
    }
}

RT_TEST(a_call_the_kernel_is_not_cut_for_is_refused) {
    const Inputs in = inputs().row(0, 1);
    Inputs two = in, narrow = in, half = in;
    two.q = mx::zeros({1, 2, kHk, kDk}, mx::bfloat16);
    narrow.q = mx::zeros({1, 1, kHk, 64}, mx::bfloat16);
    half.state = mx::astype(in.state, mx::float16);
    CHECK(refused(two));
    CHECK(refused(narrow));
    CHECK(refused(half));
    CHECK(!rt::gdn_one_takes(8, 12, 128, 128));
    CHECK(!rt::gdn_one_takes(8, 16, 128, 100));
    CHECK(rt::gdn_one_takes(kHk, kHv, kDk, kDv));
}

int main() { return rt_test::run_all(); }

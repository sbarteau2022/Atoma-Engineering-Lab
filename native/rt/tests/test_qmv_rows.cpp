// Provenance: written in this repository (2026-12-16, with packet S-7b) for finding F1 of
// evidence/review/s7c-R15.txt.
// rt_qmv_rows.h against MLX itself: each row of a pass has the bits MLX's own product gives that row alone.
//
// The inputs are chosen for the rounding. On the served model's activations eight neighbouring bfloat16 values
// nearly always add up exactly in float32, so a kernel that adds them in another order passes
// crates/om-server/tests/rows.rs. Here the values spread over 24 powers of two, and the order shows.
#include "../rt_qmv_rows.h"
#include "rt_test.h"

#include <cstring>

namespace mx = mlx::core;

namespace {

constexpr int kCols = 512, kOut = 4096, kBatches = 8;

int differing(const mx::array& a, const mx::array& b) {
    return mx::sum(mx::not_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16))).item<int>();
}

// How many runs of eight neighbours add up, in float32, to another value from the other end.
int order_dependent(const mx::array& x) {
    mx::array f = mx::contiguous(mx::astype(x, mx::float32));
    f.eval();
    const float* v = f.data<float>();
    int n = 0;
    for (size_t at = 0; at + 8 <= f.size(); at += 8) {
        volatile float up = 0, down = 0;
        for (int i = 0; i < 8; ++i) {
            up = up + v[at + i];
            down = down + v[at + 7 - i];
        }
        n += up != down;
    }
    return n;
}

void rows_equal_mlx_alone(int bits) {
    const mx::Device gpu(mx::Device::gpu);
    const mx::Stream s = mx::default_stream(gpu);
    auto key = [](uint64_t n) { return mx::random::key(n); };
    const auto q = mx::quantize(mx::astype(mx::random::normal({kOut, kCols}, mx::float32, key(1)), mx::bfloat16), 64, bits);
    CHECK(rt::rt_qmv_rows_takes(q[1], 64, bits));
    int dependent = 0, wrong = 0;
    for (int b = 0; b < kBatches; ++b) {
        const int rows = rt::kQmvRowsMax - b;  // 8 rows down to 1
        const mx::Shape shape{rows, kCols};
        const mx::array x = mx::astype(
            mx::multiply(mx::random::normal(shape, mx::float32, key(10 + b)),
                         mx::power(mx::array(2.0f), mx::random::uniform(mx::array(-20.0f), mx::array(4.0f), shape,
                                                                        mx::float32, key(30 + b)))),
            mx::bfloat16);
        const mx::array together = rt::rt_qmv_rows(x, q[0], q[1], q[2], bits, s);
        dependent += order_dependent(x);
        for (int r = 0; r < rows; ++r) {
            const mx::array alone =
                mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, kCols}), q[0], q[1], q[2], true, 64, bits, "affine", s);
            wrong += differing(mx::slice(together, {r, 0}, {r + 1, kOut}), alone);
        }
    }
    std::printf("%d-bit: %d outputs differ; %d sums of eight depend on the order\n", bits, wrong, dependent);
    CHECK(dependent > 0);
    CHECK(wrong == 0);
}

}  // namespace

RT_TEST(at_8bit_each_row_has_the_bits_mlx_gives_it_alone) { rows_equal_mlx_alone(8); }
RT_TEST(at_4bit_each_row_has_the_bits_mlx_gives_it_alone) { rows_equal_mlx_alone(4); }

int main() { return rt_test::run_all(); }

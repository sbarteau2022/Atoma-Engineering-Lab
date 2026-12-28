// Provenance: written in this repository (2026-12-16, with packet S-7b) for finding F1 of
// evidence/review/s7c-R15.txt; the RU cases (rt_qmv_rows_ru.h) added 2026-12-18 for the K-E4 rows sweep; the served
// kernel's cases widened to 1 to 16 and 32 rows on three blocks 2026-12-21 (rebuild for H-ROWS-SPILL).
// rt_qmv_rows.h and rt_qmv_rows_ru.h against MLX itself: each row of a pass has the bits MLX's own product gives that
// row alone.
//
// The inputs are chosen for the rounding. On the served model's activations eight neighbouring bfloat16 values
// nearly always add up exactly in float32, so a kernel that adds them in another order passes
// crates/om-server/tests/rows.rs. Here the values spread over 24 powers of two, and the order shows.
#include "../rt_mlx_device.h"
#include "../rt_qmv_rows.h"
#include "../rt_qmv_rows_few.h"
#include "../rt_qmv_rows_ru.h"
#include "rt_test.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace {

constexpr int kCols = 512, kOut = 4096;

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

// The served kernel, 1 to 16 rows and 32 (one launch each; past 16 rows a simdgroup pair takes a second row block),
// on a matrix of several blocks (cols 1,536: three blocks at 4 bits, six at 8). The gate of the rebuild for
// H-ROWS-SPILL (2026-12-21): a launch takes any number of rows, and every row keeps the bits MLX gives it alone.
void rows_equal_mlx_alone(int bits) {
    constexpr int cols = 1536;
    const mx::Device gpu = rt::mlx_device();
    const mx::Stream s = mx::default_stream(gpu);
    auto key = [](uint64_t n) { return mx::random::key(n); };
    const auto q = mx::quantize(mx::astype(mx::random::normal({kOut, cols}, mx::float32, key(1)), mx::bfloat16), 64, bits);
    CHECK(rt::rt_qmv_rows_takes(q[1], 64, bits));
    int dependent = 0, wrong = 0, b = 0;
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32}) {
        const mx::Shape shape{rows, cols};
        const mx::array x = mx::astype(
            mx::multiply(mx::random::normal(shape, mx::float32, key(10 + b)),
                         mx::power(mx::array(2.0f), mx::random::uniform(mx::array(-20.0f), mx::array(4.0f), shape,
                                                                        mx::float32, key(30 + b)))),
            mx::bfloat16);
        ++b;
        const mx::array together = rt::rt_qmv_rows(x, q[0], q[1], q[2], bits, s);
        dependent += order_dependent(x);
        int here = 0;
        for (int r = 0; r < rows; ++r) {
            const mx::array alone =
                mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, cols}), q[0], q[1], q[2], true, 64, bits, "affine", s);
            here += differing(mx::slice(together, {r, 0}, {r + 1, kOut}), alone);
        }
        if (here != 0) std::fprintf(stderr, "  %d-bit, %d rows: %d outputs differ\n", bits, rows, here);
        wrong += here;
    }
    std::printf("%d-bit: rows 1 to 16 and 32: %d outputs differ; %d sums of eight depend on the order\n", bits, wrong,
                dependent);
    CHECK(dependent > 0);
    CHECK(wrong == 0);
}

// The kernel of few rows (rt_qmv_rows_few.h) on the same matrix, at every count it takes. The last inputs are so small
// that x / 4096 is no normal float32 any more.
void few_rows_equal_mlx_alone(int bits) {
    constexpr int cols = 1536;
    const mx::Stream s = mx::default_stream(rt::mlx_device());
    auto key = [](uint64_t n) { return mx::random::key(n); };
    const auto q = mx::quantize(mx::astype(mx::random::normal({kOut, cols}, mx::float32, key(4)), mx::bfloat16), 64, bits);
    int dependent = 0, wrong = 0;
    for (const float least : {-20.0f, -122.0f}) {
        for (int rows = 1; rows <= rt::kQmvRowsFewMax; ++rows) {
            if (rt::qmv_rows_few_held(bits, rows) == 0) continue;
            const mx::Shape shape{rows, cols};
            const mx::array x = mx::astype(
                mx::multiply(mx::random::normal(shape, mx::float32, key(90 + rows)),
                             mx::power(mx::array(2.0f), mx::random::uniform(mx::array(least), mx::array(least + 24.0f), shape,
                                                                            mx::float32, key(110 + rows)))),
                mx::bfloat16);
            dependent += order_dependent(x);
            std::vector<mx::array> alone;
            for (int r = 0; r < rows; ++r)
                alone.push_back(mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, cols}), q[0], q[1], q[2], true, 64, bits,
                                                     "affine", s));
            const int d = differing(rt::rt_qmv_rows_few(x, q[0], q[1], q[2], bits, s), mx::concatenate(alone, 0, s));
            if (d != 0) std::fprintf(stderr, "  %d-bit, %d rows, from 2^%.0f: %d outputs differ\n", bits, rows, double(least), d);
            wrong += d;
        }
    }
    std::printf("few %d-bit: %d outputs differ; %d sums of eight depend on the order\n", bits, wrong, dependent);
    CHECK(dependent > 0);
    CHECK(wrong == 0);
}

// RU, 1 to 32 rows, on a matrix of several blocks (cols 1,024: two blocks at 4 bits, four at 8).
void ru_rows_equal_mlx_alone(int bits) {
    constexpr int cols = 1024;
    const mx::Device gpu = rt::mlx_device();
    const mx::Stream s = mx::default_stream(gpu);
    auto key = [](uint64_t n) { return mx::random::key(n); };
    const auto q = mx::quantize(mx::astype(mx::random::normal({kOut, cols}, mx::float32, key(2)), mx::bfloat16), 64, bits);
    int dependent = 0, wrong = 0, b = 0;
    for (int rows : {1, 2, 3, 5, 8, 9, 16, 17, 31, rt::kQmvRowsRuMax}) {
        const mx::Shape shape{rows, cols};
        const mx::array x = mx::astype(
            mx::multiply(mx::random::normal(shape, mx::float32, key(50 + b)),
                         mx::power(mx::array(2.0f), mx::random::uniform(mx::array(-20.0f), mx::array(4.0f), shape,
                                                                        mx::float32, key(70 + b)))),
            mx::bfloat16);
        ++b;
        const mx::array together = rt::rt_qmv_rows_ru(x, q[0], q[1], q[2], bits, s);
        dependent += order_dependent(x);
        for (int r = 0; r < rows; ++r) {
            const mx::array alone =
                mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, cols}), q[0], q[1], q[2], true, 64, bits, "affine", s);
            wrong += differing(mx::slice(together, {r, 0}, {r + 1, kOut}), alone);
        }
    }
    std::printf("RU %d-bit: %d outputs differ; %d sums of eight depend on the order\n", bits, wrong, dependent);
    CHECK(dependent > 0);
    CHECK(wrong == 0);
}

// The planted faults of the sweep, refused by the launcher before anything is launched.
void ru_refuses_before_launch(int bits) {
    const mx::Stream s = mx::default_stream(rt::mlx_device());
    const auto q = mx::quantize(mx::astype(mx::random::normal({kOut, kCols}, mx::float32, mx::random::key(3)), mx::bfloat16),
                                64, bits);
    auto refused = [&](const mx::array& x, const mx::array& w, const mx::array& sc, const mx::array& bi,
                       const std::string& name) {
        try {
            (void)rt::rt_qmv_rows_ru(x, w, sc, bi, bits, s);
        } catch (const std::invalid_argument& e) {
            if (std::string(e.what()).find(name) != std::string::npos) return true;
            std::fprintf(stderr, "  refused for another reason: %s\n", e.what());
            return false;
        }
        std::fprintf(stderr, "  not refused: %s\n", name.c_str());
        return false;
    };
    CHECK(refused(mx::zeros({0, kCols}, mx::bfloat16), q[0], q[1], q[2], "rows below 1"));
    CHECK(refused(mx::zeros({rt::kQmvRowsRuMax + 1, kCols}, mx::bfloat16), q[0], q[1], q[2], "rows above the cap"));
    const int half = kCols / 2;
    CHECK(refused(mx::zeros({4, half}, mx::bfloat16), mx::slice(q[0], {0, 0}, {kOut, half * bits / 32}),
                  mx::slice(q[1], {0, 0}, {kOut, half / 64}), mx::slice(q[2], {0, 0}, {kOut, half / 64}),
                  "cols not a multiple of 512"));
}

}  // namespace

RT_TEST(at_8bit_each_row_of_1_to_32_has_the_bits_mlx_gives_it_alone) { rows_equal_mlx_alone(8); }
RT_TEST(at_4bit_each_row_of_1_to_32_has_the_bits_mlx_gives_it_alone) { rows_equal_mlx_alone(4); }
RT_TEST(few_at_8bit_each_row_has_the_bits_mlx_gives_it_alone) { few_rows_equal_mlx_alone(8); }
RT_TEST(few_at_4bit_each_row_has_the_bits_mlx_gives_it_alone) { few_rows_equal_mlx_alone(4); }

// A count that rt_qmv_rows takes is refused by name before anything is launched.
RT_TEST(few_refuses_the_counts_it_does_not_take) {
    const mx::Stream s = mx::default_stream(rt::mlx_device());
    for (int bits : {4, 8}) {
        const auto q = mx::quantize(mx::zeros({8, kCols}, mx::bfloat16, s), 64, bits);
        for (int rows = 1; rows <= rt::kQmvRowsFewMax; ++rows) {
            if (rt::qmv_rows_few_held(bits, rows) != 0) continue;
            std::string why;
            try {
                (void)rt::rt_qmv_rows_few(mx::zeros({rows, kCols}, mx::bfloat16, s), q[0], q[1], q[2], bits, s);
            } catch (const std::invalid_argument& e) {
                why = e.what();
            }
            CHECK(why.rfind("rt_qmv_rows_few: rt_qmv_rows takes this count (rows=" + std::to_string(rows), 0) == 0);
        }
    }
}
RT_TEST(ru_at_8bit_each_row_of_32_has_the_bits_mlx_gives_it_alone) { ru_rows_equal_mlx_alone(8); }
RT_TEST(ru_at_4bit_each_row_of_32_has_the_bits_mlx_gives_it_alone) { ru_rows_equal_mlx_alone(4); }
RT_TEST(ru_refuses_the_planted_faults_before_launch) {
    ru_refuses_before_launch(8);
    ru_refuses_before_launch(4);
}

int main() { return rt_test::run_all(); }

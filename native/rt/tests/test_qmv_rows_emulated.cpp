// Provenance: written in this repository, 2026-12-21, with the rebuild of native/rt/rt_qmv_rows.h for H-ROWS-SPILL
// (ONE_MIND.md §6 under PR-SPEC-S1). Portable: no MLX, no Metal.
//
// The served row kernel's Metal body, compiled here as C++ and run on the CPU lane by lane, against a port of the
// kernel MLX gives one row (MLX 0.32.5 mlx/backend/metal/kernels/quantized.h: qmv_fast_impl, load_vector, qdot; group
// 64, 4 and 8 bits, partial_rows false). Each row of a launch of 1 to 16, 17, 31 and 32 rows must have the bits the
// port gives that row alone, at both widths, on a matrix of several blocks; the float32 each output holds before its
// last rounding to bfloat16 is compared, so a change of order shows (a planted fault, the sum of x taken in reverse,
// must change outputs, or the test fails). It checks the loop nest, the indexing, the
// row blocks and the threadgroup shape of the body, which is what the rebuild changed. It cannot check what the Metal
// compiler does with the same statements (contraction, flushing); the M1 gate (test_qmv_rows.cpp,
// crates/om-server/tests/rows.rs) does that.
//
// The body is not copied: run_tests.sh extracts the raw string of rt_qmv_rows_body() from rt_qmv_rows.h into
// rt_qmv_rows_body.inc before building this file, so a change to the header is what runs here.
//
// Emulation. A simdgroup is 32 std::threads; simd_sum adds the 32 lanes' values in lane order behind a barrier. The
// hardware's order is not known, but both sides use this one, so equal outputs mean equal lane values. Float
// arithmetic is IEEE single on x86-64 SSE (FLT_EVAL_METHOD 0, no FMA in the baseline ISA), so a product and a sum
// round as written.
#include "rt_test.h"

#include <barrier>
#include <functional>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace emu {

using uint = unsigned;
struct uint3 {
    uint x, y, z;
};

// bfloat16 with round-to-nearest-even from float, as a Metal bfloat conversion.
struct bf16 {
    uint16_t bits = 0;
    bf16() = default;
    bf16(float f) {  // NOLINT: implicit, as in Metal
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            bits = uint16_t((u >> 16) | 0x40);
            return;
        }
        u += 0x7fffu + ((u >> 16) & 1u);
        bits = uint16_t(u >> 16);
    }
    operator float() const {
        const uint32_t u = uint32_t(bits) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
};

// 32 lanes that live for the whole test: a launch of one simdgroup hands them a job and waits for it.
struct Simd {
    std::barrier<> sum_bar{32};
    float slot[32] = {};
    std::barrier<> start{33}, done{33};
    std::function<void(uint)> job;
    bool stop = false;
    std::vector<std::thread> lanes;
};
thread_local Simd* t_simd = nullptr;
thread_local uint t_lane = 0;

float simd_sum(float v) {
    t_simd->slot[t_lane] = v;
    t_simd->sum_bar.arrive_and_wait();
    float s = 0;
    for (int i = 0; i < 32; ++i) s += t_simd->slot[i];
    t_simd->sum_bar.arrive_and_wait();
    return s;
}

Simd& simd() {
    static Simd* one = [] {
        Simd* sd = new Simd;
        for (uint lane = 0; lane < 32; ++lane) {
            sd->lanes.emplace_back([sd, lane] {
                t_simd = sd;
                t_lane = lane;
                for (;;) {
                    sd->start.arrive_and_wait();
                    if (sd->stop) return;
                    sd->job(lane);
                    sd->done.arrive_and_wait();
                }
            });
        }
        return sd;
    }();
    return *one;
}

// Runs fn(lane) on the 32 lanes of the one simdgroup.
void simdgroup(std::function<void(uint)> fn) {
    Simd& sd = simd();
    sd.job = std::move(fn);
    sd.start.arrive_and_wait();
    sd.done.arrive_and_wait();
}

void stop_lanes() {
    Simd& sd = simd();
    sd.stop = true;
    sd.start.arrive_and_wait();
    for (auto& t : sd.lanes) t.join();
}

// T of the body for x and y: a float that holds a bfloat16 value on the way in (x is rounded to bfloat16 when made)
// and the whole float on the way out, so the outputs are compared before their last rounding, where a different
// order of the same additions shows, rather than after it, where it nearly always does not.
struct Exact {
    float v = 0;
    Exact() = default;
    Exact(float f) : v(f) {}  // NOLINT: implicit, as a Metal conversion
    operator float() const { return v; }
};

// A 16-bit float that a kernel text only stores whole numbers in: one it would have to round is a fault of the text.
struct half {
    float v = 0;
    half() = default;
    explicit half(int whole) : v(float(whole)) {
        int bits = 0;
        for (int rest = whole; rest != 0; rest /= 2) bits += (rest % 2 != 0 || bits != 0);
        if (whole < 0 || whole > 65504 || bits > 11) {
            std::fprintf(stderr, "  half cannot hold %d\n", whole);
            std::abort();
        }
    }
    explicit operator float() const { return v; }
};

#define device
#define thread

// The served body, as rt_qmv_rows.h states it.
// MLX types each input by its dtype: scales and biases are bfloat16 (S here), x and y are T.
template <typename T, int BITS, int COLS, int OUT, int ROWS, int RB, int GROUP_BLOCKS, typename S = bf16>
void served(const uint32_t* w, const S* scales, const S* biases, const T* x, T* y, uint3 threadgroup_position_in_grid,
            uint3 thread_position_in_threadgroup, uint thread_index_in_simdgroup) {
#include "rt_qmv_rows_body.inc"
}

// The body for 2 to 4 rows, as rt_qmv_rows_few.h states it.
template <typename T, typename X, int BITS, int COLS, int OUT, int ROWS, int RB, bool ONCE, typename S = bf16>
void few(const uint32_t* w, const S* scales, const S* biases, const T* x, T* y, uint3 threadgroup_position_in_grid,
         uint3 thread_position_in_threadgroup, uint thread_index_in_simdgroup) {
#include "rt_qmv_rows_few_body.inc"
}

// MLX 0.32.5 qmv_fast_impl for one row (tid.x), group 64, K a multiple of the block, out a multiple of 8. With
// reversed = true the sum of x is taken in the other order: the planted fault that shows the inputs see the order.
template <typename T, int BITS, int COLS, int OUT, typename S = bf16>
void qmv_fast(const uint32_t* w, const S* scales, const S* biases, const T* x, T* y, uint3 tid, uint simd_gid,
              uint simd_lid, bool reversed) {
    constexpr int packs_per_thread = 2;
    constexpr int results_per_simdgroup = 4;
    constexpr int pack_factor = 32 / BITS;
    constexpr int bytes_per_pack = 4;
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * 32;
    constexpr int scale_step_per_thread = 64 / values_per_thread;
    const uint8_t* ws = (const uint8_t*)w;
    float x_thread[values_per_thread];
    float result[results_per_simdgroup] = {0};
    const int in_vec_size_w = COLS * bytes_per_pack / pack_factor;
    const int in_vec_size_g = COLS / 64;
    const int out_row = tid.y * 8 + simd_gid * results_per_simdgroup;
    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * COLS + simd_lid * values_per_thread;
    y += tid.x * OUT + out_row;
    for (int k = 0; k < COLS; k += block_size) {
        // load_vector
        float sum = 0;
        if (BITS == 8) {
            for (int i = 0; i < values_per_thread; i++) {
                sum += x[reversed ? values_per_thread - 1 - i : i];
                x_thread[i] = x[i];
            }
        } else {
            for (int i = 0; i < values_per_thread; i += 4) {
                sum += reversed ? float(x[i + 3]) + float(x[i + 2]) + float(x[i + 1]) + float(x[i])
                                : float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                x_thread[i] = x[i];
                x_thread[i + 1] = x[i + 1] / 16.0f;
                x_thread[i + 2] = x[i + 2] / 256.0f;
                x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
        }
        for (int row = 0; row < results_per_simdgroup; row++) {
            const uint8_t* wl = ws + row * in_vec_size_w;
            const float s = scales[row * in_vec_size_g];
            const float b = biases[row * in_vec_size_g];
            // qdot
            float accum = 0;
            if (BITS == 8) {
                for (int i = 0; i < values_per_thread; i++) accum += x_thread[i] * wl[i];
            } else {
                const uint16_t* wh = (const uint16_t*)wl;
                for (int i = 0; i < values_per_thread / 4; i++) {
                    accum += (x_thread[4 * i] * (wh[i] & 0x000f) + x_thread[4 * i + 1] * (wh[i] & 0x00f0) +
                              x_thread[4 * i + 2] * (wh[i] & 0x0f00) + x_thread[4 * i + 3] * (wh[i] & 0xf000));
                }
            }
            result[row] += s * accum + sum * b;
        }
        ws += block_size * bytes_per_pack / pack_factor;
        scales += block_size / 64;
        biases += block_size / 64;
        x += block_size;
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
    }
}

#undef device
#undef thread

}  // namespace emu

namespace {

using emu::bf16;
using emu::Exact;
using emu::uint3;

// The same values the launcher passes (rt_qmv_rows.h). Read from the header's text, not restated.
int header_constant(const char* name) {
    FILE* f = std::fopen("native/rt/rt_qmv_rows.h", "r");
    if (!f) {
        std::fprintf(stderr, "  cannot open native/rt/rt_qmv_rows.h (run from the repository root)\n");
        std::abort();
    }
    const std::string key = std::string("constexpr int ") + name + " = ";
    char line[512];
    int value = -1, hits = 0;
    while (std::fgets(line, sizeof line, f)) {
        const std::string l(line);
        if (l.rfind(key, 0) == 0) {
            value = std::atoi(l.c_str() + key.size());
            ++hits;
        }
    }
    std::fclose(f);
    if (hits != 1 || value < 1) {
        std::fprintf(stderr, "  rt_qmv_rows.h states %s %d times (value %d), want once and >= 1\n", name, hits, value);
        std::abort();
    }
    return value;
}

constexpr int kCols = 1536;  // 3 blocks at 4 bits, 6 at 8 bits
constexpr int kOut = 16;     // 2 threadgroups of 8 output rows
constexpr int kRb = 4;       // checked against the header below
constexpr int kGroupBlocks = 4;

struct Matrix {
    std::vector<uint32_t> w;
    std::vector<bf16> scales, biases;
};

Matrix matrix(int bits, uint32_t seed) {
    std::mt19937 g(seed);
    Matrix m;
    m.w.resize(size_t(kOut) * kCols * bits / 32);
    for (auto& v : m.w) v = g();
    std::normal_distribution<float> n(0.0f, 0.02f);
    for (int i = 0; i < kOut * kCols / 64; ++i) {
        m.scales.emplace_back(n(g));
        m.biases.emplace_back(n(g) * 8.0f);
    }
    return m;
}

// Values spread over 24 powers of two, so a sum taken in another order shows (as test_qmv_rows.cpp).
std::vector<Exact> rows_of_x(int rows, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::uniform_real_distribution<float> e(-20.0f, 4.0f);
    std::vector<Exact> x;
    for (int i = 0; i < rows * kCols; ++i) x.emplace_back(float(bf16(n(g) * std::exp2(e(g)))));
    return x;
}

template <int BITS, int ROWS>
std::vector<Exact> run_served(const Matrix& m, const std::vector<Exact>& x) {
    constexpr int blocks = (ROWS + kRb - 1) / kRb < kGroupBlocks ? (ROWS + kRb - 1) / kRb : kGroupBlocks;
    std::vector<Exact> y(static_cast<size_t>(ROWS) * kOut, Exact(-12345.0f));
    for (uint tg = 0; tg < uint(kOut / 8); ++tg) {
        for (uint z = 0; z < uint(blocks); ++z) {
            for (uint half = 0; half < 2; ++half) {
                emu::simdgroup([&](uint lane) {
                    emu::served<Exact, BITS, kCols, kOut, ROWS, kRb, blocks>(m.w.data(), m.scales.data(),
                                                                             m.biases.data(), x.data(), y.data(),
                                                                             uint3{0, tg, 0}, uint3{lane, half, z}, lane);
                });
            }
        }
    }
    return y;
}

template <typename X, int BITS, int ROWS, int HELD, bool ONCE>
std::vector<Exact> run_few(const Matrix& m, const std::vector<Exact>& x) {
    constexpr int held = ROWS < HELD ? ROWS : HELD, pairs = (ROWS + held - 1) / held;
    std::vector<Exact> y(static_cast<size_t>(ROWS) * kOut, Exact(-12345.0f));
    for (uint tg = 0; tg < uint(kOut / 8); ++tg) {
        for (uint z = 0; z < uint(pairs); ++z) {
            for (uint half = 0; half < 2; ++half) {
                emu::simdgroup([&](uint lane) {
                    emu::few<Exact, X, BITS, kCols, kOut, ROWS, held, ONCE>(m.w.data(), m.scales.data(), m.biases.data(),
                                                                            x.data(), y.data(), uint3{0, tg, 0},
                                                                            uint3{lane, half, z}, lane);
                });
            }
        }
    }
    return y;
}

template <int BITS>
std::vector<Exact> run_alone(const Matrix& m, const std::vector<Exact>& x, int rows, bool reversed) {
    std::vector<Exact> y(static_cast<size_t>(rows) * kOut, Exact(-12345.0f));
    for (uint r = 0; r < uint(rows); ++r) {
        for (uint tg = 0; tg < uint(kOut / 8); ++tg) {
            for (uint sg = 0; sg < 2; ++sg) {
                emu::simdgroup([&](uint lane) {
                    emu::qmv_fast<Exact, BITS, kCols, kOut>(m.w.data(), m.scales.data(), m.biases.data(), x.data(),
                                                          y.data(), uint3{r, tg, 0}, sg, lane, reversed);
                });
            }
        }
    }
    return y;
}

// Outputs whose float32 bits differ; the bfloat16 the kernel stores is a function of them.
int differing(const std::vector<Exact>& a, const std::vector<Exact>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i].v, &b[i].v, 4) != 0;
    return n;
}

template <int BITS, int ROWS>
void one(const Matrix& m, int& wrong, int& order_seen) {
    const std::vector<Exact> x = rows_of_x(ROWS, 100 + ROWS * 3 + BITS);
    const std::vector<Exact> together = run_served<BITS, ROWS>(m, x);
    const std::vector<Exact> alone = run_alone<BITS>(m, x, ROWS, false);
    const int d = differing(together, alone);
    if (d != 0) std::fprintf(stderr, "  %d-bit, %d rows: %d of %d outputs differ from qmv_fast alone\n", BITS, ROWS, d,
                             ROWS * kOut);
    wrong += d;
    order_seen += differing(alone, run_alone<BITS>(m, x, ROWS, true));
}

template <int BITS, int... R>
void rows_equal_qmv_fast_alone(std::integer_sequence<int, R...>) {
    const Matrix m = matrix(BITS, 7 + BITS);
    int wrong = 0, order_seen = 0;
    (one<BITS, R>(m, wrong, order_seen), ...);
    std::printf("%d-bit: rows {1..16, 17, 31, 32}: %d float outputs differ from qmv_fast alone; the reversed sum "
                "changes %d\n",
                BITS, wrong, order_seen);
    CHECK(order_seen > 0);  // the inputs see the order, so the comparison can fail
    CHECK(wrong == 0);
}

template <int BITS, int ROWS>
int few_differ(const Matrix& m) {
    const std::vector<Exact> x = rows_of_x(ROWS, 500 + ROWS * 3 + BITS), alone = run_alone<BITS>(m, x, ROWS, false);
    int wrong = 0;
    auto form = [&](const char* name, const std::vector<Exact>& got) {
        const int d = differing(got, alone);
        if (d != 0) std::fprintf(stderr, "  %d-bit, %d rows, %s: %d outputs differ from qmv_fast alone\n", BITS, ROWS, name, d);
        wrong += d;
    };
    form("4 held", run_few<float, BITS, ROWS, 4, false>(m, x));
    form("4 held as bfloat", run_few<bf16, BITS, ROWS, 4, false>(m, x));
    form("4 held, once", run_few<float, BITS, ROWS, 4, true>(m, x));
    form("4 held as bfloat, once", run_few<bf16, BITS, ROWS, 4, true>(m, x));
    form("2 held", run_few<float, BITS, ROWS, 2, false>(m, x));
    form("2 held, once", run_few<float, BITS, ROWS, 2, true>(m, x));
    return wrong;
}

template <int BITS>
void few_rows_equal_qmv_fast_alone() {
    const Matrix m = matrix(BITS, 7 + BITS);
    CHECK((few_differ<BITS, 1>(m) + few_differ<BITS, 2>(m) + few_differ<BITS, 3>(m) + few_differ<BITS, 4>(m)) == 0);
}

using Rows = std::integer_sequence<int, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32>;

}  // namespace

RT_TEST(the_emulation_uses_the_headers_row_block_and_group_blocks) {
    CHECK(header_constant("kQmvRowsBlock") == kRb);
    CHECK(header_constant("kQmvRowsGroupBlocks") == kGroupBlocks);
}

RT_TEST(at_4bit_each_row_of_the_served_body_has_qmv_fast_bits_alone) { rows_equal_qmv_fast_alone<4>(Rows{}); }
RT_TEST(at_8bit_each_row_of_the_served_body_has_qmv_fast_bits_alone) { rows_equal_qmv_fast_alone<8>(Rows{}); }
RT_TEST(at_4bit_each_form_of_the_few_row_body_has_qmv_fast_bits_alone) { few_rows_equal_qmv_fast_alone<4>(); }
RT_TEST(at_8bit_each_form_of_the_few_row_body_has_qmv_fast_bits_alone) { few_rows_equal_qmv_fast_alone<8>(); }

int main() {
    const int rc = rt_test::run_all();
    emu::stop_lanes();
    return rc;
}

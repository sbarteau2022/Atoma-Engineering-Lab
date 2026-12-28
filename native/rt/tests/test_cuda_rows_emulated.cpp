// Provenance: written in this repository, 2026-12-28, with native/rt/rt_cuda_rows.h (packet ROWS-CUDA, ONE_MIND.md
// 3.7.22). Portable: no MLX, no CUDA.
//
// The NVIDIA kernels of a several-token pass, compiled here as C++ and run thread by thread: a block is that many
// std::threads, __syncthreads a barrier, a warp shuffle an exchange behind one. What it holds: a row's bits are the
// same alone and among 2 to 8 rows, at both widths of the weights and every split of a matrix into blocks; tokens of
// the recurrence and their states have the bits they have one launch at a time, and so has each of several sequences;
// and all three give the numbers of the plain formulas. What it cannot hold: what NVIDIA's compiler makes of the text. That is
// scripts/kaggle/rows_t4.py, on a card.
//
// The texts are not copied: run_tests.sh takes the raw strings out of rt_cuda_rows.h before building this file.
#include "rt_test.h"

#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace {

struct int3 {
    int x = 0, y = 0, z = 0;
};
struct uint2 {
    uint32_t x, y;
};
struct uint4 {
    uint32_t x, y, z, w;
};
thread_local int3 threadIdx, blockIdx, blockDim;

struct Block {
    explicit Block(int threads) : all(threads), slots(size_t(threads)) {}
    std::barrier<> all;
    std::vector<float> slots;
};
thread_local Block* t_block = nullptr;

void __syncthreads() { t_block->all.arrive_and_wait(); }
float __uint_as_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Every thread of a block shuffles at the same statement here, so the block's barrier serves for the warp's.
float __shfl_xor_sync(uint32_t, float a, int far) {
    t_block->slots[size_t(threadIdx.x)] = a;
    __syncthreads();
    const float b = t_block->slots[size_t(threadIdx.x ^ far)];
    __syncthreads();
    return b;
}

// Outputs keep their whole float, so a change of order shows that rounding to bfloat16 would hide.
struct Whole {
    float v = 0;
    Whole() = default;
    explicit Whole(float f) : v(f) {}
};
using bf16 = uint16_t;

#define __device__
#define __forceinline__ inline
#define __shared__ static
#include "cuda_rows_header.inc"

template <typename T, int BITS, int COLS, int ROWS, int V, int B>
void qmv_text(const uint32_t* w, const bf16* scales, const bf16* biases, const bf16* x, T* y, const int* scales_shape) {
#include "cuda_qmv_rows_body.inc"
}
// The T states lie one behind the other here; on a card each is an array.
#define RT_AFTER \
    float* after[T]; \
    for (int i = 0; i < T; ++i) after[i] = afters + size_t(i) * S * Hv * Dv * Dk;
template <typename OutT, int S, int T, int Hk, int Hv, int Dk, int Dv>
void gdn_text(const bf16* q, const bf16* k, const bf16* v, const float* g, const bf16* beta, const float* state,
              OutT* y, float* afters) {
#include "cuda_gdn_rows_body.inc"
}
template <typename OutT, int T, int C, int K, int STEP>
void conv_text(const bf16* line, const bf16* taps, OutT* y) {
#include "cuda_conv_rows_body.inc"
}

void launch(int3 blocks, int threads, const std::function<void()>& text) {
    for (int at = 0; at < blocks.z * blocks.y; ++at)
        for (int bx = 0; bx < blocks.x; ++bx) {
            Block block(threads);
            std::vector<std::thread> all;
            for (int t = 0; t < threads; ++t)
                all.emplace_back([&, t] {
                    threadIdx = {t, 0, 0};
                    blockIdx = {bx, at % blocks.y, at / blocks.y};
                    blockDim = {threads, 1, 1};
                    t_block = &block;
                    text();
                });
            for (std::thread& one : all) one.join();
        }
}

bf16 to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return bf16(u >> 16);
}
float of_bf(bf16 b) { return __uint_as_float(uint32_t(b) << 16); }

std::vector<bf16> some(std::mt19937& gen, size_t n, float spread) {
    std::normal_distribution<float> d(0.0f, spread);
    std::vector<bf16> v(n);
    for (bf16& b : v) b = to_bf(d(gen));
    return v;
}
bool same(const std::vector<Whole>& a, size_t at, const std::vector<Whole>& b, size_t from, size_t n) {
    return std::memcmp(a.data() + at, b.data() + from, n * sizeof(Whole)) == 0;
}

template <int BITS, int COLS, int OUT>
struct Matrix {
    std::vector<uint32_t> w = std::vector<uint32_t>(size_t(OUT) * COLS * BITS / 32 + 4);
    std::vector<bf16> scales, biases, x;
    int shape[2] = {OUT, COLS / 64};
    const uint32_t* words = nullptr;
    explicit Matrix(uint32_t seed) {
        std::mt19937 gen(seed);
        for (uint32_t& u : w) u = uint32_t(gen());
        scales = some(gen, size_t(OUT) * COLS / 64, 0.01f);
        biases = some(gen, size_t(OUT) * COLS / 64, 0.5f);
        x = some(gen, size_t(8) * COLS, 1.0f);
        words = reinterpret_cast<const uint32_t*>((reinterpret_cast<uintptr_t>(w.data()) + 15) & ~uintptr_t(15));
    }
    template <int ROWS, int V, int B>
    std::vector<Whole> run(int row) const {
        std::vector<Whole> y(size_t{ROWS} * OUT);
        launch({OUT / B, 1, 1}, COLS / V, [&] {
            qmv_text<Whole, BITS, COLS, ROWS, V, B>(words, scales.data(), biases.data(), x.data() + row * COLS, y.data(),
                                                    shape);
        });
        return y;
    }
    double plain(int m, int r) const {
        double sum = 0;
        for (int i = 0; i < COLS; ++i) {
            const size_t g = size_t(r) * (COLS / 64) + size_t(i / 64);
            const uint32_t u = words[(size_t(r) * COLS + size_t(i)) * BITS / 32];
            const double q = double((u >> (i * BITS % 32)) & ((1u << BITS) - 1u));
            sum += double(of_bf(x[size_t(m) * COLS + size_t(i)])) * (double(of_bf(scales[g])) * q + double(of_bf(biases[g])));
        }
        return sum;
    }
    template <int V>
    void check() const {
        std::vector<std::vector<Whole>> alone;
        for (int m = 0; m < 8; ++m) alone.push_back(run<1, V, 16>(m));
        auto rows = [&](const std::vector<Whole>& y, int n, int from) {
            for (int m = 0; m < n; ++m) CHECK(same(y, size_t(m) * OUT, alone[size_t(from + m)], 0, OUT));
        };
        rows(run<2, V, 16>(0), 2, 0);
        rows(run<3, V, 16>(5), 3, 5);
        rows(run<4, V, 16>(2), 4, 2);
        rows(run<4, V, 32>(2), 4, 2);
        rows(run<8, V, 16>(0), 8, 0);
        rows(run<8, V, 4>(0), 8, 0);
        rows(run<5, V, 8>(3), 5, 3);
        rows(run<1, V, 32>(7), 1, 7);
        double worst = 0;
        for (int m = 0; m < 8; ++m)
            for (int r = 0; r < OUT; ++r)
                worst = std::max(worst, std::fabs(double(alone[size_t(m)][size_t(r)].v) - plain(m, r)));
        CHECK(worst < 1e-3);  // of sums whose terms spread over about COLS^0.5
    }
};

RT_TEST(quantized_rows_keep_their_bits) {
    Matrix<8, 256, 32>(1).check<16>();
    Matrix<8, 256, 32>(1).check<32>();
    Matrix<4, 256, 32>(2).check<16>();
    Matrix<4, 256, 32>(2).check<32>();
    Matrix<8, 448, 32>(3).check<16>();  // not a power of two of threads, as the 3584 of Qwen3.5-0.8B
}

RT_TEST(recurrence_of_several_tokens_is_the_single_ones) {
    constexpr int T = 5, Hk = 2, Hv = 4, Dk = 128, Dv = 8;
    std::mt19937 gen(4);
    const auto q = some(gen, T * Hk * Dk, 0.01f), k = some(gen, T * Hk * Dk, 0.09f), v = some(gen, T * Hv * Dv, 1.0f);
    std::vector<bf16> beta(size_t{T} * Hv);
    constexpr size_t one = size_t{Hv} * Dv * Dk;
    std::vector<float> g(size_t{T} * Hv), state(one * T);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (bf16& b : beta) b = to_bf(u(gen));
    for (float& f : g) f = 0.5f + 0.5f * u(gen);
    for (float& f : state) f = u(gen) - 0.5f;
    std::vector<Whole> y(size_t{T} * Hv * Dv), singles = y;
    std::vector<float> after(one * T), steps(one * T);
    // Token t of the inputs, from the state at `from`, its state to `to`.
    auto single = [&](int t, const float* from, Whole* out, float* to) {
        launch({Dv / 4, Hv, 1}, 128, [&] {
            gdn_text<Whole, 1, 1, Hk, Hv, Dk, Dv>(q.data() + t * Hk * Dk, k.data() + t * Hk * Dk, v.data() + t * Hv * Dv,
                                                  g.data() + t * Hv, beta.data() + t * Hv, from, out, to);
        });
    };
    launch({Dv / 4, Hv, 1}, 128, [&] {
        gdn_text<Whole, 1, T, Hk, Hv, Dk, Dv>(q.data(), k.data(), v.data(), g.data(), beta.data(), state.data(), y.data(),
                                              after.data());
    });
    for (int t = 0; t < T; ++t)
        single(t, t ? steps.data() + size_t(t - 1) * one : state.data(), singles.data() + t * Hv * Dv,
               steps.data() + size_t(t) * one);
    CHECK(same(y, 0, singles, 0, y.size()));
    CHECK(std::memcmp(after.data(), steps.data(), after.size() * 4) == 0);
    // The same inputs as one token of each of T sequences, a state each; and as two sequences of two tokens.
    std::vector<Whole> many(y.size()), alone(y.size());
    launch({Dv / 4, Hv, T}, 128, [&] {
        gdn_text<Whole, T, 1, Hk, Hv, Dk, Dv>(q.data(), k.data(), v.data(), g.data(), beta.data(), state.data(),
                                              many.data(), after.data());
    });
    for (int t = 0; t < T; ++t)
        single(t, state.data() + size_t(t) * one, alone.data() + t * Hv * Dv, steps.data() + size_t(t) * one);
    CHECK(same(many, 0, alone, 0, many.size()));
    CHECK(std::memcmp(after.data(), steps.data(), after.size() * 4) == 0);
    std::vector<Whole> pairs(size_t{4} * Hv * Dv);
    std::vector<float> both(one * 4), step(one);
    launch({Dv / 4, Hv, 2}, 128, [&] {
        gdn_text<Whole, 2, 2, Hk, Hv, Dk, Dv>(q.data(), k.data(), v.data(), g.data(), beta.data(), state.data(),
                                              pairs.data(), both.data());
    });
    for (int s = 0; s < 2; ++s) {
        step.assign(state.begin() + s * long(one), state.begin() + (s + 1) * long(one));
        for (int t = 0; t < 2; ++t) {
            const std::vector<float> before = step;
            single(2 * s + t, before.data(), alone.data(), step.data());
            CHECK(same(pairs, size_t(2 * s + t) * Hv * Dv, alone, 0, size_t{Hv} * Dv));
            CHECK(std::memcmp(both.data() + size_t(2 * t + s) * one, step.data(), one * 4) == 0);
        }
    }
    // The formula: S <- g S, S <- S + (v - S k) beta k^T, y = S q.
    double worst = 0;
    for (int hv = 0; hv < Hv; ++hv)
        for (int dv = 0; dv < Dv; ++dv) {
            std::vector<double> s(Dk);
            for (int i = 0; i < Dk; ++i) s[size_t(i)] = state[size_t((hv * Dv + dv) * Dk + i)];
            for (int t = 0; t < T; ++t) {
                const size_t at = size_t(t * Hk + hv / (Hv / Hk)) * Dk;
                double mem = 0, out = 0;
                for (int i = 0; i < Dk; ++i) mem += (s[size_t(i)] *= double(g[size_t(t * Hv + hv)])) * of_bf(k[at + size_t(i)]);
                const double move = (of_bf(v[size_t((t * Hv + hv) * Dv + dv)]) - mem) * of_bf(beta[size_t(t * Hv + hv)]);
                for (int i = 0; i < Dk; ++i) out += (s[size_t(i)] += move * of_bf(k[at + size_t(i)])) * of_bf(q[at + size_t(i)]);
                worst = std::max(worst, std::fabs(out - double(y[size_t((t * Hv + hv) * Dv + dv)].v)));
            }
        }
    CHECK(worst < 1e-5);
}

RT_TEST(convolution_of_several_tokens_is_the_formula) {
    constexpr int T = 3, C = 96, K = 4;
    std::mt19937 gen(5);
    const auto line = some(gen, (K - 1 + T) * C, 1.0f), taps = some(gen, C * K, 0.5f);
    std::vector<Whole> y(size_t{T} * C), one(C);
    launch({2, 1, 1}, 64, [&] { conv_text<Whole, T, C, K, 1>(line.data(), taps.data(), y.data()); });
    for (int t = 0; t < T; ++t) {
        launch({2, 1, 1}, 64, [&] { conv_text<Whole, 1, C, K, 1>(line.data() + t * C, taps.data(), one.data()); });
        CHECK(same(y, size_t(t) * C, one, 0, C));
        for (int c = 0; c < C; ++c) {
            double sum = 0;
            for (int j = 0; j < K; ++j) sum += double(of_bf(line[size_t((t + j) * C + c)])) * of_bf(taps[size_t(c * K + j)]);
            CHECK(std::fabs(sum - double(y[size_t(t * C + c)].v)) < 1e-6);
        }
    }
    // A window for each token.
    std::vector<bf16> windows;
    for (int t = 0; t < T; ++t) windows.insert(windows.end(), line.begin() + t * C, line.begin() + (t + K) * C);
    std::vector<Whole> of(y.size());
    launch({2, 1, 1}, 64, [&] { conv_text<Whole, T, C, K, K>(windows.data(), taps.data(), of.data()); });
    CHECK(same(of, 0, y, 0, y.size()));
}

}  // namespace

RT_TEST_MAIN()

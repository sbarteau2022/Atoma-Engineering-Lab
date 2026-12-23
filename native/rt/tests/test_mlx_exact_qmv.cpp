// Provenance: written in Atoma-Engineering-Lab for packet T-S1d (ONE_MIND.md 3.4.5.4). No source counterpart.
// PROPOSED.
//
// The exact quantized matrix-vector product as an MLX op (rt_exact_qmv_mlx.h) on MLX's default device against the
// C++ twin, bit for bit, on matrices mx::quantize packed (so MLX's own packing is what the twin reads); a vector's
// bits the same alone, among others and inside mx::compile; and the error of the op and of MLX's library
// quantized_matmul against a double product of the dequantized matrix (H-EX-4, reported). On the Linux CPU library
// the device is the CPU (ExactQmvCpu); on the M1 it is the GPU (the Metal kernels): there the first test is H-EX-1.
#include "rt_exact_qmv_mlx.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

namespace mx = mlx::core;

mx::Stream stream() { return mx::default_stream(mx::default_device()); }

template <class T>
std::vector<T> host(const mx::array& a) {
    mx::array c = mx::contiguous(a);
    mx::eval(c);
    const T* p = c.data<T>();
    return std::vector<T>(p, p + c.size());
}
std::vector<uint16_t> bits_of(const mx::array& a) { return host<uint16_t>(mx::view(a, mx::uint16)); }

struct Mat {
    mx::array w, scales, biases;
    int bits;
};

Mat quantized(int out, int k, int bits, uint64_t seed) {
    auto key = mx::random::key(seed);
    auto wf = mx::astype(mx::multiply(mx::random::normal({out, k}, mx::float32, 0.0f, 1.0f, key), mx::array(0.05f)),
                         mx::bfloat16);
    auto q = mx::quantize(wf, 64, bits, "affine");
    mx::eval(q);
    return {q[0], q[1], q[2], bits};
}

mx::array activations(int m, int k, uint64_t seed) {
    auto key = mx::random::key(seed);
    auto x = mx::random::normal({m, k}, mx::float32, 0.0f, 1.0f, key);
    // A few large values, as a hidden state has.
    auto big = mx::less(mx::random::uniform({m, k}, mx::random::key(seed + 1)), mx::array(0.01f));
    x = mx::where(big, mx::multiply(x, mx::array(48.0f)), x);
    auto xb = mx::astype(x, mx::bfloat16);
    mx::eval(xb);
    return xb;
}

std::vector<uint16_t> twin(const mx::array& x, const Mat& a) {
    const int m = x.shape(0), k = x.shape(1), out = a.w.shape(0);
    auto xb = bits_of(x);
    auto w = host<uint32_t>(a.w);
    auto sc = bits_of(a.scales);
    auto bi = bits_of(a.biases);
    std::vector<uint16_t> y(size_t(m) * size_t(out));
    rt::exact_qmv_cpu(xb.data(), w.data(), sc.data(), bi.data(), y.data(), m, k, out, a.bits);
    return y;
}

// The executor's matrix shapes of the baseline checkpoint (hidden 1024, FFN 3584) and a wider input.
struct Shape {
    int out, k;
};
const Shape kShapes[] = {{1024, 1024}, {3584, 1024}, {1024, 3584}, {2048, 1024}, {1024, 2048}, {4096, 1024}};

RT_TEST(device_equals_the_twin_bit_for_bit) {
    std::printf("  device: %s\n", mx::default_device() == mx::Device::gpu ? "gpu (Metal or CUDA kernels)" : "cpu (twin node)");
    uint64_t seed = 100;
    for (int bits : {8, 4})
        for (const Shape& sh : kShapes)
            for (int m : {1, 3, 17}) {
                const Mat a = quantized(sh.out, sh.k, bits, ++seed);
                const mx::array x = activations(m, sh.k, ++seed);
                const auto got = bits_of(rt::exact_qmv(x, a.w, a.scales, a.biases, 64, bits, stream()));
                const auto want = twin(x, a);
                size_t diff = 0;
                for (size_t i = 0; i < got.size(); ++i) diff += got[i] != want[i];
                if (diff)
                    std::printf("  bits=%d out=%d k=%d m=%d: %zu of %zu differ\n", bits, sh.out, sh.k, m, diff,
                                got.size());
                CHECK(diff == 0);
            }
}

RT_TEST(a_vector_has_one_set_of_bits_alone_batched_and_compiled) {
    const Mat a = quantized(1024, 3584, 4, 7);
    const mx::array x = activations(9, 3584, 8);
    const auto all = bits_of(rt::exact_qmv(x, a.w, a.scales, a.biases, 64, 4, stream()));
    for (int v : {0, 4, 8}) {
        auto one = mx::slice(x, {v, 0}, {v + 1, 3584});
        const auto y = bits_of(rt::exact_qmv(one, a.w, a.scales, a.biases, 64, 4, stream()));
        CHECK(std::equal(y.begin(), y.end(), all.begin() + v * 1024));
    }
    auto f = mx::compile([&a](const std::vector<mx::array>& in) {
        return std::vector<mx::array>{rt::exact_qmv(in[0], a.w, a.scales, a.biases, 64, 4, stream())};
    });
    const auto c = bits_of(f({x})[0]);
    CHECK(c == all);
    // A three-dimensional x [1, L, k], as the executor's prompt pass gives it.
    const auto y3 = bits_of(rt::exact_qmv(mx::reshape(x, {1, 9, 3584}), a.w, a.scales, a.biases, 64, 4, stream()));
    CHECK(y3 == all);
}

// H-EX-4 (reported): each op's error against a double product of the dequantized matrix and x.
RT_TEST(error_against_double_with_the_library_beside_it) {
    for (int bits : {8, 4}) {
        const Mat a = quantized(2048, 3584, bits, 31 + bits);
        const mx::array x = activations(4, 3584, 41 + bits);
        // The matrix's exact values, from the packed words on the host (MLX's dequantize rounds through bfloat16).
        std::vector<double> wd(size_t(2048) * 3584);
        {
            const auto w = host<uint32_t>(a.w);
            const auto sc = bits_of(a.scales), bi = bits_of(a.biases);
            const int per = 32 / bits, wpr = 3584 / per;
            for (int r = 0; r < 2048; ++r)
                for (int i = 0; i < 3584; ++i) {
                    const uint32_t q = (w[size_t(r) * wpr + i / per] >> (bits * (i % per))) & ((1u << bits) - 1);
                    const size_t g = size_t(r) * 56 + i / 64;
                    wd[size_t(r) * 3584 + i] = double(rtpm_bf16_f(sc[g])) * q + double(rtpm_bf16_f(bi[g]));
                }
        }
        auto xf = host<float>(mx::astype(x, mx::float32));
        auto ex = host<float>(mx::astype(rt::exact_qmv(x, a.w, a.scales, a.biases, 64, bits, stream()), mx::float32));
        auto lib = host<float>(mx::astype(
            mx::quantized_matmul(x, a.w, a.scales, a.biases, true, 64, bits, "affine", stream()), mx::float32));
        double e_ex = 0, e_lib = 0, e_ex_max = 0, e_lib_max = 0;
        int rounded = 0;
        const int out = 2048, k = 3584, m = 4;
        for (int v = 0; v < m; ++v)
            for (int r = 0; r < out; ++r) {
                double ref = 0, mag = 0;
                for (int i = 0; i < k; ++i) {
                    const double t = double(wd[size_t(r) * k + i]) * double(xf[size_t(v) * k + i]);
                    ref += t;
                    mag += std::fabs(t);
                }
                const size_t at = size_t(v) * out + r;
                const double de = std::fabs(ex[at] - ref) / (mag + 1e-30), dl = std::fabs(lib[at] - ref) / (mag + 1e-30);
                e_ex += de;
                e_lib += dl;
                e_ex_max = std::max(e_ex_max, de);
                e_lib_max = std::max(e_lib_max, dl);
                rounded += rtpm_bf16_f(rtpm_bf16(float(ref))) == ex[at];
            }
        std::printf("  bits=%d: error/|terms| exact mean %.3g max %.3g; library mean %.3g max %.3g; exact correctly "
                    "rounded %d of %d\n",
                    bits, e_ex / (m * out), e_ex_max, e_lib / (m * out), e_lib_max, rounded, m * out);
        CHECK(e_ex_max <= e_lib_max * 1.5 + 1e-6);
    }
}

RT_TEST(refuses_what_it_cannot_take) {
    const Mat a = quantized(64, 1024, 8, 3);
    bool threw = false;
    try {
        rt::exact_qmv(mx::astype(activations(1, 1024, 4), mx::float32), a.w, a.scales, a.biases, 64, 8, stream());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        rt::exact_qmv(activations(1, 512, 4), a.w, a.scales, a.biases, 64, 8, stream());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

RT_TEST_MAIN()

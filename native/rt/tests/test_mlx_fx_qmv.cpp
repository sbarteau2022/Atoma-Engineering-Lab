// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The fixed-point step's first MLX nodes (rt_fx_qmv_mlx.h) on MLX's default device against the C++ twin
// (rt_fx.h, rt_fx_qmv.h), bit for bit, on matrices mx::quantize packed: the boundary conversion, the exact rows, the
// requantization and the argmax. Then: a vector has one set of bits alone, among others, as [1, L, k] and inside
// mx::compile; the exact rows are the product of the dequantized matrix and the fixed-point vector (checked against
// a long double sum, which is far tighter than any rounding the old path does); a vector with an infinite input
// gives RTFX_NO_TOKEN; and the ops refuse by name what they cannot take. On the Linux CPU library the device is the
// CPU (FxCpu); on the M1 it is the GPU (the Metal kernels), where the first test is the FX-1 gate.
#include "rt_fx_qmv_mlx.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <string>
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

// The whole chain on the device.
struct Dev {
    std::vector<int32_t> xm, xe, ym, ye;
    std::vector<uint64_t> rows;
    std::vector<uint32_t> idx;
};

Dev device(const mx::array& x, const Mat& a, const mx::array& emin) {
    const rt::FxArr fx = rt::fx_from_bf16(x, stream());
    const mx::array R = rt::fx_qmv_rows(fx, a.w, a.scales, a.biases, emin, 64, a.bits, stream());
    const rt::FxArr y = rt::fx_requant(R, emin, fx.e, stream());
    const mx::array t = rt::fx_argmax(R, emin, fx.e, stream());
    mx::eval({fx.m, fx.e, R, y.m, y.e, t});
    return {host<int32_t>(fx.m), host<int32_t>(fx.e), host<int32_t>(y.m),
            host<int32_t>(y.e),  host<uint64_t>(R),   host<uint32_t>(t)};
}

// The same chain in the C++ twin, from the host bits.
Dev twin(const mx::array& x, const Mat& a) {
    const int m = x.shape(0), k = x.shape(1), out = a.w.shape(0), groups = k / 64;
    const auto xb = bits_of(x);
    const auto w = host<uint32_t>(a.w);
    const auto sc = bits_of(a.scales), bi = bits_of(a.biases);
    std::vector<int32_t> emin;
    CHECK(rt::fx_row_exponents(sc.data(), bi.data(), out, groups, emin).empty());
    Dev d;
    d.xm.resize(size_t(m) * k);
    d.xe.resize(size_t(m));
    rt::FxVec v;
    for (int i = 0; i < m; ++i) {
        CHECK(rt::fx_from_bf16(xb.data() + size_t(i) * k, size_t(k), v));
        std::copy(v.m.begin(), v.m.end(), d.xm.begin() + size_t(i) * k);
        d.xe[size_t(i)] = v.e;
    }
    d.rows.resize(size_t(m) * out * 2);
    rt::fx_qmv_rows_cpu(d.xm.data(), w.data(), sc.data(), bi.data(), emin.data(), d.rows.data(), m, k, out, a.bits);
    d.ym.resize(size_t(m) * out);
    d.ye.resize(size_t(m));
    rt::fx_requant_rows_cpu(d.rows.data(), emin.data(), d.xe.data(), d.ym.data(), d.ye.data(), m, out);
    d.idx.resize(size_t(m));
    rt::fx_argmax_rows_cpu(d.rows.data(), emin.data(), d.idx.data(), m, out);
    return d;
}

template <class T>
size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return size_t(-1);
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

// The executor's matrix shapes of the baseline checkpoint (hidden 1024, FFN 3584) and a wider input.
struct Shape {
    int out, k;
};
const Shape kShapes[] = {{1024, 1024}, {3584, 1024}, {1024, 3584}, {2048, 1024}, {1024, 2048}, {4096, 1024}};

RT_TEST(device_equals_the_twin_bit_for_bit) {
    std::printf("  device: %s\n", mx::default_device() == mx::Device::gpu ? "gpu (Metal kernels)" : "cpu (twin node)");
    uint64_t seed = 500;
    for (int bits : {8, 4})
        for (const Shape& sh : kShapes)
            for (int m : {1, 3, 17}) {
                const Mat a = quantized(sh.out, sh.k, bits, ++seed);
                const mx::array x = activations(m, sh.k, ++seed);
                const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
                const Dev got = device(x, a, emin);
                const Dev want = twin(x, a);
                const size_t dx = differ(got.xm, want.xm) + differ(got.xe, want.xe);
                const size_t dr = differ(got.rows, want.rows);
                const size_t dy = differ(got.ym, want.ym) + differ(got.ye, want.ye);
                const size_t dt = differ(got.idx, want.idx);
                if (dx || dr || dy || dt)
                    std::printf("  bits=%d out=%d k=%d m=%d: differ x %zu rows %zu requant %zu argmax %zu\n", bits,
                                sh.out, sh.k, m, dx, dr, dy, dt);
                CHECK(dx == 0 && dr == 0 && dy == 0 && dt == 0);
            }
}

RT_TEST(a_vector_has_one_set_of_bits_alone_batched_and_compiled) {
    const Mat a = quantized(1024, 3584, 4, 7);
    const mx::array x = activations(9, 3584, 8);
    const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
    const Dev all = device(x, a, emin);
    for (int v : {0, 4, 8}) {
        const Dev one = device(mx::slice(x, {v, 0}, {v + 1, 3584}), a, emin);
        CHECK(std::equal(one.rows.begin(), one.rows.end(), all.rows.begin() + size_t(v) * 1024 * 2));
        CHECK(std::equal(one.ym.begin(), one.ym.end(), all.ym.begin() + size_t(v) * 1024));
        CHECK(one.ye[0] == all.ye[size_t(v)] && one.idx[0] == all.idx[size_t(v)]);
    }
    auto f = mx::compile([&a, &emin](const std::vector<mx::array>& in) {
        const rt::FxArr fx = rt::fx_from_bf16(in[0], stream());
        const mx::array R = rt::fx_qmv_rows(fx, a.w, a.scales, a.biases, emin, 64, 4, stream());
        const rt::FxArr y = rt::fx_requant(R, emin, fx.e, stream());
        return std::vector<mx::array>{R, y.m, y.e, rt::fx_argmax(R, emin, fx.e, stream())};
    });
    const auto c = f({x});
    CHECK(host<uint64_t>(c[0]) == all.rows);
    CHECK(host<int32_t>(c[1]) == all.ym);
    CHECK(host<int32_t>(c[2]) == all.ye);
    CHECK(host<uint32_t>(c[3]) == all.idx);
    // A three-dimensional x [1, L, k], as the executor's prompt pass gives it.
    const rt::FxArr f3 = rt::fx_from_bf16(mx::reshape(x, {1, 9, 3584}), stream());
    CHECK(f3.m.ndim() == 3 && f3.e.ndim() == 2);
    const mx::array R3 = rt::fx_qmv_rows(f3, a.w, a.scales, a.biases, emin, 64, 4, stream());
    CHECK(host<uint64_t>(R3) == all.rows);
    CHECK(host<uint32_t>(rt::fx_argmax(R3, emin, f3.e, stream())) == all.idx);
}

// Any M in one call, any RB: the rows of each vector are its rows alone, at the baseline widths and both bit widths,
// for M = 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32 and 33 (no constant caps the rows of a call), and the same bits at RB
// 1, 2, 4 and 8, batched as [1, M, k] and inside mx::compile. On the Linux CPU library this is the twin node (RB is a
// GPU launch parameter, so its invariance is only exercised on the M1, where this test is the weight-stationary
// kernel's gate); on the M1 it is the Metal kernel.
RT_TEST(any_m_any_rb_one_call_equals_each_vector_alone) {
    const int ms[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33};
    uint64_t seed = 900;
    for (int bits : {8, 4})
        for (const Shape& sh : {Shape{1024, 1024}, Shape{1024, 3584}, Shape{3584, 1024}}) {
            const Mat a = quantized(sh.out, sh.k, bits, ++seed);
            const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
            const mx::array x = activations(33, sh.k, ++seed);
            const rt::FxArr fx = rt::fx_from_bf16(x, stream());
            auto rows_of = [&](const rt::FxArr& v, int rb) {
                return host<uint64_t>(rt::fx_qmv_rows(v, a.w, a.scales, a.biases, emin, 64, bits, stream(), rb));
            };
            std::vector<std::vector<uint64_t>> alone;
            for (int v = 0; v < 33; ++v)
                alone.push_back(rows_of({mx::slice(fx.m, {v, 0}, {v + 1, sh.k}), mx::slice(fx.e, {v}, {v + 1})}, 1));
            size_t bad = 0, calls = 0;
            for (int m : ms)
                for (int rb : {1, 2, 4, 8}) {
                    const auto got = rows_of({mx::slice(fx.m, {0, 0}, {m, sh.k}), mx::slice(fx.e, {0}, {m})}, rb);
                    ++calls;
                    bad += got.size() != size_t(m) * sh.out * 2;
                    for (int v = 0; v < m && got.size() == size_t(m) * sh.out * 2; ++v)
                        bad += !std::equal(alone[size_t(v)].begin(), alone[size_t(v)].end(),
                                           got.begin() + size_t(v) * sh.out * 2);
                }
            const auto want = twin(x, a);
            bad += rows_of(fx, RTFXK_ROWS_RB_DEFAULT) != want.rows;
            bad += rows_of({mx::reshape(fx.m, {1, 33, sh.k}), mx::reshape(fx.e, {1, 33})}, 8) != want.rows;
            auto f = mx::compile([&a, &emin, bits](const std::vector<mx::array>& in) {
                return std::vector<mx::array>{
                    rt::fx_qmv_rows(rt::FxArr{in[0], in[1]}, a.w, a.scales, a.biases, emin, 64, bits, stream(), 2)};
            });
            bad += host<uint64_t>(f({fx.m, fx.e})[0]) != want.rows;
            std::printf("  bits=%d out=%d k=%d: %zu calls (13 M x 4 RB) + batched + compiled, %zu differ\n", bits,
                        sh.out, sh.k, calls, bad);
            CHECK(bad == 0);
        }
}

RT_TEST(the_row_kernel_refuses_only_what_it_cannot_represent) {
    const Mat a = quantized(64, 1024, 8, 31);
    const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
    const rt::FxArr fx = rt::fx_from_bf16(activations(40, 1024, 32), stream());
    for (int rb : {0, RTFXK_ROWS_RB_MAX + 1}) {
        bool refused = false;
        try {
            rt::fx_qmv_rows(fx, a.w, a.scales, a.biases, emin, 64, 8, stream(), rb);
        } catch (const std::invalid_argument& e) {
            std::printf("  refused: %s\n", e.what());
            refused = std::string(e.what()).find("rows a block") != std::string::npos;
        }
        CHECK(refused);
    }
    // 40 vectors (over every old cap) in one call, and an empty batch.
    CHECK(host<uint64_t>(rt::fx_qmv_rows(fx, a.w, a.scales, a.biases, emin, 64, 8, stream())).size() == 40u * 64 * 2);
    const rt::FxArr none{mx::zeros({0, 1024}, mx::int32), mx::zeros({0}, mx::int32)};
    const mx::array r0 = rt::fx_qmv_rows(none, a.w, a.scales, a.biases, emin, 64, 8, stream());
    CHECK(r0.shape(0) == 0 && r0.shape(1) == 64 && r0.shape(2) == 2);
}

// The rows are the exact product: the dequantized matrix (from the packed words on the host) times the fixed-point
// vector, summed in long double, agrees with the 128-bit row to long double's precision; and each requantized output
// is within half its grid step of the row.
RT_TEST(the_rows_are_the_product_and_requant_rounds_once) {
    for (int bits : {8, 4}) {
        const int out = 512, k = 3584, m = 2, groups = k / 64;
        const Mat a = quantized(out, k, bits, 61 + bits);
        const mx::array x = activations(m, k, 71 + bits);
        const mx::array emin_a = rt::fx_row_exponents(a.scales, a.biases);
        const Dev d = device(x, a, emin_a);
        const auto emin = host<int32_t>(emin_a);
        const auto w = host<uint32_t>(a.w);
        const auto sc = bits_of(a.scales), bi = bits_of(a.biases);
        const int per = 32 / bits, wpr = k / per;
        double worst = 0, worst_q = 0;
        for (int v = 0; v < m; ++v)
            for (int r = 0; r < out; ++r) {
                long double ref = 0, mag = 0;
                for (int i = 0; i < k; ++i) {
                    const uint32_t q = (w[size_t(r) * wpr + i / per] >> (bits * (i % per))) & ((1u << bits) - 1);
                    const size_t g = size_t(r) * groups + i / 64;
                    const long double wv = (long double)rtpm_bf16_f(sc[g]) * q + (long double)rtpm_bf16_f(bi[g]);
                    const long double t = wv * std::ldexp((long double)d.xm[size_t(v) * k + i], d.xe[size_t(v)]);
                    ref += t;
                    mag += std::fabs(t);
                }
                const size_t at = (size_t(v) * out + r) * 2;
                const __int128 R = (__int128)(((unsigned __int128)d.rows[at + 1] << 64) | d.rows[at]);
                const long double got = std::ldexp((long double)R, emin[size_t(r)] - 134 + d.xe[size_t(v)]);
                worst = std::max(worst, double(std::fabs(got - ref) / (mag + 1e-300L)));
                const long double yq = std::ldexp((long double)d.ym[size_t(v) * out + r], d.ye[size_t(v)]);
                const long double step = std::ldexp(1.0L, d.ye[size_t(v)]);
                worst_q = std::max(worst_q, double(std::fabs(yq - got) / step));
            }
        std::printf("  bits=%d: rows vs long double %.3g of |terms|; requant worst %.3f of a grid step\n", bits, worst,
                    worst_q);
        CHECK(worst < 1e-15);
        CHECK(worst_q <= 0.5);
    }
}

RT_TEST(a_vector_with_an_infinite_input_gives_no_token) {
    const Mat a = quantized(256, 1024, 8, 13);
    const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
    std::vector<uint16_t> xb = bits_of(activations(3, 1024, 14));
    xb[1024 + 17] = 0x7f80;  // +inf in vector 1
    const mx::array x = mx::view(mx::array(xb.begin(), {3, 1024}, mx::uint16), mx::bfloat16);
    const Dev d = device(x, a, emin);
    CHECK(d.xe[1] == RTFX_BAD && d.ye[1] == RTFX_BAD && d.idx[1] == RTFX_NO_TOKEN);
    CHECK(d.idx[0] != RTFX_NO_TOKEN && d.idx[2] != RTFX_NO_TOKEN);
    // The other vectors are what they are alone.
    const Dev one = device(mx::slice(x, {2, 0}, {3, 1024}), a, emin);
    CHECK(one.idx[0] == d.idx[2] && one.ye[0] == d.ye[2]);
}

RT_TEST(refuses_what_it_cannot_take) {
    const Mat a = quantized(64, 1024, 8, 3);
    const mx::array emin = rt::fx_row_exponents(a.scales, a.biases);
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            std::printf("  refused: %s\n", e.what());
            return true;
        }
        return false;
    };
    CHECK(throws([&] { rt::fx_from_bf16(mx::astype(activations(1, 1024, 4), mx::float32), stream()); }));
    CHECK(throws([&] {
        rt::fx_qmv_rows(rt::fx_from_bf16(activations(1, 512, 4), stream()), a.w, a.scales, a.biases, emin, 64, 8,
                        stream());
    }));
    CHECK(throws([&] {
        rt::fx_qmv_rows(rt::fx_from_bf16(activations(1, 1024, 4), stream()), a.w, a.scales, a.biases, emin, 32, 8,
                        stream());
    }));
    CHECK(throws([&] {
        rt::fx_qmv_rows(rt::fx_from_bf16(activations(1, 1024, 4), stream()), a.w, a.scales, a.biases,
                        mx::zeros({32}, mx::int32), 64, 8, stream());
    }));
    // A scale that is not finite.
    std::vector<uint16_t> sb = bits_of(a.scales);
    sb[5] = 0x7fc0;
    const mx::array bad = mx::view(mx::array(sb.begin(), a.scales.shape(), mx::uint16), mx::bfloat16);
    CHECK(throws([&] { rt::fx_row_exponents(bad, a.biases); }));
}

}  // namespace

RT_TEST_MAIN()

// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-2 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The FX-2 MLX nodes (rt_fx_ops_mlx.h) on MLX's default device against the C++ twin (rt_fx_ops.h), bit for bit:
// the norm (RMS and L2, with and without a weight), SwiGLU and the residual add, over the baseline widths and widths
// that are not a multiple of the threadgroup, with RTFX_BAD vectors among good ones. Then: a vector has one set of
// bits alone, among others, as [1, L, n] and inside mx::compile; the chain norm -> SwiGLU -> residual composes as
// the twin's does; and the ops refuse by name what they cannot take. On the Linux CPU library the device is the CPU
// (FxOpsCpu); on the M1 it is the GPU (the Metal kernels), where the first test is the FX-2 gate.
#include "rt_fx_ops_mlx.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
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

template <class T>
size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return size_t(-1);
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

constexpr rtfx_u32 kEps = 0x358637bdu;  // the bits of 1e-6f

// One draw a statement: the order of an expression's draws is unspecified.
int64_t draw_mag(std::mt19937_64& rng, int bits) {
    const uint64_t raw = rng();
    const int drop = int(rng() % 12);
    const uint64_t mag = raw & ((uint64_t(1) << (bits - drop)) - 1);
    const bool neg = (rng() & 1) != 0;
    return neg ? -int64_t(mag) : int64_t(mag);
}

struct Batch64 {
    std::vector<int64_t> m;
    std::vector<int32_t> e;
};
struct Batch32 {
    std::vector<int32_t> m;
    std::vector<int32_t> e;
};

Batch64 residual(std::mt19937_64& rng, int nv, int n, int bits) {
    Batch64 b;
    b.m.resize(static_cast<size_t>(nv) * static_cast<size_t>(n));
    b.e.resize(static_cast<size_t>(nv));
    for (auto& v : b.m) v = draw_mag(rng, bits);
    for (auto& e : b.e) {
        const int off = int(rng() % 9);
        e = -bits + off - 4;
    }
    return b;
}
Batch32 activation(std::mt19937_64& rng, int nv, int n) {
    Batch32 b;
    b.m.resize(static_cast<size_t>(nv) * static_cast<size_t>(n));
    b.e.resize(static_cast<size_t>(nv));
    for (auto& v : b.m) v = int32_t(draw_mag(rng, 30));
    for (auto& e : b.e) {
        const int off = int(rng() % 12);
        e = -29 + off - 6;
    }
    return b;
}
std::vector<uint16_t> weight(std::mt19937_64& rng, int n) {
    std::vector<uint16_t> w(static_cast<size_t>(n));
    for (auto& b : w) {
        const uint16_t mag = uint16_t(0x3f00u + (rng() % 0x100u));
        const bool neg = rng() % 16 == 0;
        b = uint16_t(mag | (neg ? 0x8000u : 0u));
    }
    return w;
}

mx::array arr64(const std::vector<int64_t>& v, mx::Shape sh) { return mx::array(v.begin(), sh, mx::int64); }
mx::array arr32(const std::vector<int32_t>& v, mx::Shape sh) { return mx::array(v.begin(), sh, mx::int32); }
mx::array bf16(const std::vector<uint16_t>& w) {
    return mx::view(mx::array(w.begin(), {int(w.size())}, mx::uint16), mx::bfloat16);
}

struct Out32 {
    std::vector<int32_t> m, e;
};
struct Out64 {
    std::vector<int64_t> m;
    std::vector<int32_t> e;
};

Out32 dev_norm(const Batch64& x, int nv, int n, const std::vector<uint16_t>* w, bool mean) {
    const rt::FxArr y = rt::fx_norm(arr64(x.m, {nv, n}), arr32(x.e, {nv}),
                                    w ? std::optional<mx::array>(bf16(*w)) : std::nullopt, kEps, mean, stream());
    mx::eval({y.m, y.e});
    return {host<int32_t>(y.m), host<int32_t>(y.e)};
}
Out32 twin_norm(const Batch64& x, int nv, int n, const std::vector<uint16_t>* w, bool mean) {
    Out32 o{std::vector<int32_t>(static_cast<size_t>(nv) * static_cast<size_t>(n)),
            std::vector<int32_t>(static_cast<size_t>(nv))};
    rt::fx_ops_detail::norm_batch(x.m.data(), x.e.data(), w ? w->data() : nullptr, kEps, mean, nv, n, o.m.data(),
                                  o.e.data());
    return o;
}
Out32 dev_swiglu(const Batch32& g, const Batch32& u, int nv, int n) {
    const rt::FxArr y = rt::fx_swiglu({arr32(g.m, {nv, n}), arr32(g.e, {nv})}, {arr32(u.m, {nv, n}), arr32(u.e, {nv})},
                                      stream());
    mx::eval({y.m, y.e});
    return {host<int32_t>(y.m), host<int32_t>(y.e)};
}
Out32 twin_swiglu(const Batch32& g, const Batch32& u, int nv, int n) {
    Out32 o{std::vector<int32_t>(static_cast<size_t>(nv) * static_cast<size_t>(n)),
            std::vector<int32_t>(static_cast<size_t>(nv))};
    rt::fx_ops_detail::swiglu_batch(g.m.data(), g.e.data(), u.m.data(), u.e.data(), nv, n, o.m.data(), o.e.data());
    return o;
}
Out64 dev_resid(const Batch64& r, const Batch32& d, int nv, int n) {
    const rt::FxArr y = rt::fx_residual_add({arr64(r.m, {nv, n}), arr32(r.e, {nv})},
                                            {arr32(d.m, {nv, n}), arr32(d.e, {nv})}, stream());
    mx::eval({y.m, y.e});
    return {host<int64_t>(y.m), host<int32_t>(y.e)};
}
Out64 twin_resid(const Batch64& r, const Batch32& d, int nv, int n) {
    Out64 o{std::vector<int64_t>(static_cast<size_t>(nv) * static_cast<size_t>(n)),
            std::vector<int32_t>(static_cast<size_t>(nv))};
    rt::fx_ops_detail::resid_batch(r.m.data(), r.e.data(), d.m.data(), d.e.data(), nv, n, o.m.data(), o.e.data());
    return o;
}

// An independent statement of the RTFX_BAD rule and the twin, element by element, for one vector of the norm: the
// batch helper must agree with the twin called directly.
bool norm_vector_is_the_twin(const Batch64& x, int v, int n, const std::vector<uint16_t>* w, bool mean,
                             const Out32& got) {
    std::vector<int32_t> ym(static_cast<size_t>(n));
    int32_t ye = 0;
    const bool ok = x.e[static_cast<size_t>(v)] != RTFX_BAD &&
                    rt::fx_norm(x.m.data() + static_cast<size_t>(v) * n, x.e[static_cast<size_t>(v)], n,
                                w ? w->data() : nullptr, kEps, mean, ym.data(), &ye);
    if (!ok) {
        std::fill(ym.begin(), ym.end(), 0);
        ye = RTFX_BAD;
    }
    return ye == got.e[static_cast<size_t>(v)] &&
           std::equal(ym.begin(), ym.end(), got.m.begin() + static_cast<ptrdiff_t>(v) * n);
}

const int kWidths[] = {1024, 3584, 128, 1000, 100};

RT_TEST(device_equals_the_twin_bit_for_bit) {
    std::printf("  device: %s\n", mx::default_device() == mx::Device::gpu ? "gpu (Metal kernels)" : "cpu (twin node)");
    std::mt19937_64 rng(900);
    size_t cases = 0, elems = 0;
    for (int n : kWidths)
        for (int nv : {1, 3, 17}) {
            Batch64 x = residual(rng, nv, n, 59);
            Batch64 x29 = residual(rng, nv, n, 29);
            if (nv > 2) {
                x.e[1] = RTFX_BAD;
                std::fill(x.m.begin() + 2 * n, x.m.begin() + 3 * n, 0);  // vector 2 all zero
                x29.e[2] -= 70;                                          // eps dominates
            }
            const std::vector<uint16_t> w = weight(rng, n);
            for (const Batch64* in : {&x, &x29})
                for (bool mean : {true, false})
                    for (bool has_w : {true, false}) {
                        const std::vector<uint16_t>* wp = has_w ? &w : nullptr;
                        const Out32 got = dev_norm(*in, nv, n, wp, mean);
                        const Out32 want = twin_norm(*in, nv, n, wp, mean);
                        const size_t d = differ(got.m, want.m) + differ(got.e, want.e);
                        if (d) std::printf("  norm n=%d nv=%d mean=%d w=%d: %zu differ\n", n, nv, mean, has_w, d);
                        CHECK(d == 0);
                        CHECK(norm_vector_is_the_twin(*in, nv - 1, n, wp, mean, got));
                        ++cases;
                        elems += got.m.size();
                    }
            Batch32 g = activation(rng, nv, n), u = activation(rng, nv, n);
            if (nv > 2) {
                g.e[1] = RTFX_BAD;
                std::fill(g.m.begin() + 2 * n, g.m.begin() + 3 * n, 0);
            }
            const Out32 sg = dev_swiglu(g, u, nv, n), sw = twin_swiglu(g, u, nv, n);
            const size_t ds = differ(sg.m, sw.m) + differ(sg.e, sw.e);
            if (ds) std::printf("  swiglu n=%d nv=%d: %zu differ\n", n, nv, ds);
            CHECK(ds == 0);
            Batch64 r = residual(rng, nv, n, 60);
            Batch32 d = activation(rng, nv, n);
            for (int v = 0; v < nv; ++v) {
                const int spread = int(rng() % 160);
                d.e[static_cast<size_t>(v)] = r.e[static_cast<size_t>(v)] + spread - 80;
            }
            if (nv > 2) {
                d.e[1] = RTFX_BAD;
                std::fill(r.m.begin() + 2 * n, r.m.begin() + 3 * n, 0);
                std::fill(d.m.begin() + 2 * n, d.m.begin() + 3 * n, 0);
            }
            const Out64 rg = dev_resid(r, d, nv, n), rw = twin_resid(r, d, nv, n);
            const size_t dr = differ(rg.m, rw.m) + differ(rg.e, rw.e);
            if (dr) std::printf("  resid n=%d nv=%d: %zu differ\n", n, nv, dr);
            CHECK(dr == 0);
            if (nv > 2) CHECK(sg.e[1] == RTFX_BAD && rg.e[1] == RTFX_BAD && rg.e[2] == std::min(r.e[2], d.e[2]));
            cases += 2;
            elems += sg.m.size() + rg.m.size();
        }
    std::printf("  %zu cases, %zu output elements, all equal\n", cases, elems);
}

RT_TEST(an_infinite_weight_makes_every_vector_bad) {
    std::mt19937_64 rng(77);
    const int n = 1024, nv = 3;
    const Batch64 x = residual(rng, nv, n, 59);
    std::vector<uint16_t> w = weight(rng, n);
    w[500] = 0x7fc0;  // NaN
    const Out32 got = dev_norm(x, nv, n, &w, true);
    for (int v = 0; v < nv; ++v) CHECK(got.e[static_cast<size_t>(v)] == RTFX_BAD);
    CHECK(std::all_of(got.m.begin(), got.m.end(), [](int32_t m) { return m == 0; }));
}

RT_TEST(a_vector_has_one_set_of_bits_alone_batched_and_compiled) {
    std::mt19937_64 rng(5);
    const int n = 3584, nv = 9;
    const Batch64 x = residual(rng, nv, n, 59);
    const std::vector<uint16_t> w = weight(rng, n);
    const Batch32 u = activation(rng, nv, n);
    const Batch32 d = activation(rng, nv, n);
    const mx::array xm = arr64(x.m, {nv, n}), xe = arr32(x.e, {nv}), wa = bf16(w);
    const mx::array um = arr32(u.m, {nv, n}), ue = arr32(u.e, {nv}), dm = arr32(d.m, {nv, n}), de = arr32(d.e, {nv});
    // The chain: h = norm(x) w; a = swiglu(h, u); x' = x + a; and x' + d.
    auto chain = [&](const mx::array& cxm, const mx::array& cxe, const mx::array& cum, const mx::array& cue,
                     const mx::array& cdm, const mx::array& cde) {
        const rt::FxArr h = rt::fx_norm(cxm, cxe, wa, kEps, true, stream());
        const rt::FxArr a = rt::fx_swiglu(h, {cum, cue}, stream());
        const rt::FxArr r1 = rt::fx_residual_add({cxm, cxe}, a, stream());
        const rt::FxArr r2 = rt::fx_residual_add(r1, {cdm, cde}, stream());
        return std::vector<mx::array>{h.m, h.e, a.m, a.e, r2.m, r2.e};
    };
    const auto all = chain(xm, xe, um, ue, dm, de);
    mx::eval(all);
    // The twin's chain.
    std::vector<int32_t> hm(static_cast<size_t>(nv) * n), he(nv), am(static_cast<size_t>(nv) * n), ae(nv), r1e(nv),
        r2e(nv);
    std::vector<int64_t> r1m(static_cast<size_t>(nv) * n), r2m(static_cast<size_t>(nv) * n);
    rt::fx_ops_detail::norm_batch(x.m.data(), x.e.data(), w.data(), kEps, true, nv, n, hm.data(), he.data());
    rt::fx_ops_detail::swiglu_batch(hm.data(), he.data(), u.m.data(), u.e.data(), nv, n, am.data(), ae.data());
    rt::fx_ops_detail::resid_batch(x.m.data(), x.e.data(), am.data(), ae.data(), nv, n, r1m.data(), r1e.data());
    rt::fx_ops_detail::resid_batch(r1m.data(), r1e.data(), d.m.data(), d.e.data(), nv, n, r2m.data(), r2e.data());
    CHECK(host<int32_t>(all[0]) == hm && host<int32_t>(all[1]) == he);
    CHECK(host<int32_t>(all[2]) == am && host<int32_t>(all[3]) == ae);
    CHECK(host<int64_t>(all[4]) == r2m && host<int32_t>(all[5]) == r2e);
    // Alone.
    for (int v : {0, 4, 8}) {
        const auto one = chain(mx::slice(xm, {v, 0}, {v + 1, n}), mx::slice(xe, {v}, {v + 1}),
                               mx::slice(um, {v, 0}, {v + 1, n}), mx::slice(ue, {v}, {v + 1}),
                               mx::slice(dm, {v, 0}, {v + 1, n}), mx::slice(de, {v}, {v + 1}));
        mx::eval(one);
        const auto o4 = host<int64_t>(one[4]);
        CHECK(std::equal(o4.begin(), o4.end(), r2m.begin() + static_cast<ptrdiff_t>(v) * n));
        CHECK(host<int32_t>(one[5])[0] == r2e[static_cast<size_t>(v)]);
        const auto o0 = host<int32_t>(one[0]);
        CHECK(std::equal(o0.begin(), o0.end(), hm.begin() + static_cast<ptrdiff_t>(v) * n));
    }
    // Compiled.
    auto f = mx::compile([&chain](const std::vector<mx::array>& in) {
        return chain(in[0], in[1], in[2], in[3], in[4], in[5]);
    });
    const auto c = f({xm, xe, um, ue, dm, de});
    for (size_t i = 0; i < all.size(); ++i) CHECK(mx::array_equal(c[i], all[i]).item<bool>());
    // Three-dimensional [1, L, n], as the executor's prompt pass gives it, with e [1, L].
    const auto c3 = chain(mx::reshape(xm, {1, nv, n}), mx::reshape(xe, {1, nv}), mx::reshape(um, {1, nv, n}),
                          mx::reshape(ue, {1, nv}), mx::reshape(dm, {1, nv, n}), mx::reshape(de, {1, nv}));
    CHECK(c3[0].ndim() == 3 && c3[1].ndim() == 2 && c3[4].ndim() == 3 && c3[5].ndim() == 2);
    CHECK(host<int64_t>(c3[4]) == r2m && host<int32_t>(c3[5]) == r2e);
    CHECK(host<int32_t>(c3[2]) == am);
}

RT_TEST(refuses_what_it_cannot_take) {
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            std::printf("  refused: %s\n", e.what());
            return true;
        }
        return false;
    };
    const mx::array x64 = mx::zeros({2, 64}, mx::int64), x32 = mx::zeros({2, 64}, mx::int32);
    const mx::array e2 = mx::zeros({2}, mx::int32);
    float neg = -1e-6f;
    rtfx_u32 neg_bits = 0;
    std::memcpy(&neg_bits, &neg, 4);
    // The norm: eps, dtype, n, the exponents, the weight.
    CHECK(throws([&] { rt::fx_norm(x64, e2, std::nullopt, neg_bits, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, e2, std::nullopt, 0u, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, e2, std::nullopt, 0x7f800000u, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x32, e2, std::nullopt, kEps, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(mx::zeros({1, 65536}, mx::int64), mx::zeros({1}, mx::int32), std::nullopt, kEps,
                                   true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, mx::zeros({3}, mx::int32), std::nullopt, kEps, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, mx::zeros({2}, mx::int64), std::nullopt, kEps, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, e2, mx::zeros({63}, mx::bfloat16), kEps, true, stream()); }));
    CHECK(throws([&] { rt::fx_norm(x64, e2, mx::zeros({64}, mx::float32), kEps, true, stream()); }));
    // SwiGLU: shapes, dtypes, exponents.
    CHECK(throws([&] { rt::fx_swiglu({x32, e2}, {mx::zeros({2, 32}, mx::int32), e2}, stream()); }));
    CHECK(throws([&] { rt::fx_swiglu({x64, e2}, {x64, e2}, stream()); }));
    CHECK(throws([&] { rt::fx_swiglu({x32, e2}, {x32, mx::zeros({1}, mx::int32)}, stream()); }));
    // The residual: shapes, dtypes (an int32 residual, an int64 delta).
    CHECK(throws([&] { rt::fx_residual_add({x64, e2}, {mx::zeros({2, 32}, mx::int32), e2}, stream()); }));
    CHECK(throws([&] { rt::fx_residual_add({x32, e2}, {x32, e2}, stream()); }));
    CHECK(throws([&] { rt::fx_residual_add({x64, e2}, {x64, e2}, stream()); }));
    CHECK(throws([&] { rt::fx_residual_add({x64, mx::zeros({2}, mx::uint32)}, {x32, e2}, stream()); }));
    // What it takes, it takes: a sanity call of each with no refusal.
    CHECK(!throws([&] { mx::eval(rt::fx_norm(x64, e2, std::nullopt, kEps, true, stream()).m); }));
    CHECK(!throws([&] { mx::eval(rt::fx_swiglu({x32, e2}, {x32, e2}, stream()).m); }));
    CHECK(!throws([&] { mx::eval(rt::fx_residual_add({x64, e2}, {x32, e2}, stream()).m); }));
}

}  // namespace

RT_TEST_MAIN()

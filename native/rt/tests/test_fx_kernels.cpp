// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stages FX-1 and FX-2 (ONE_MIND.md 3.4.5.5). No
// source counterpart. PROPOSED.
//
// The FX-1 and FX-2 Metal kernel bodies (rt_fx_kernels.h) run as C++ against the twin, with one host thread per Metal thread,
// threadgroup memory shared by the group's threads and real barriers (std::barrier), one threadgroup at a time, in
// the launch shapes rt_fx_qmv_mlx.h and rt_fx_ops_mlx.h use. It checks what the CPU node cannot: the kernels' indexing, their
// threadgroup reductions, the partial last threadgroup, the RTFX_BAD rules and the text joining (the Metal header
// is checked for a preprocessor line that does not start a line). It does not check the Metal compiler: the M1 does.
#include "rt_fx_kernels.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define RTFX_BAD (-2147483647 - 1)

namespace sim {

typedef unsigned int uint;
struct uint3 {
    uint x, y, z;
};
enum class mem_flags { mem_threadgroup };
inline std::barrier<>* g_bar = nullptr;
inline void threadgroup_barrier(mem_flags) { g_bar->arrive_and_wait(); }
using std::max;

// Metal's address-space words mean nothing on the host; threadgroup memory is a static array, shared by the
// threads of the one threadgroup that runs at a time.
#define device
#define threadgroup static
#define TG_ARGS [[maybe_unused]] uint3 thread_position_in_threadgroup, [[maybe_unused]] uint3 threadgroup_position_in_grid

template <int K>
void k_from_bf16(const uint16_t* x, int* m, int* e, TG_ARGS) {
    RTFXK_FROM_BF16(RTFX_EMIT_CODE)
}
template <int K, int BITS, int G, int R, int VB, int OUT>
void k_rows(const int* x, const uint32_t* w, const uint16_t* scales, const uint16_t* biases, const int* emin,
            uint64_t* rows, const int* x_shape, TG_ARGS) {
    RTFXK_ROWS(RTFX_EMIT_CODE)
}
template <int OUT>
void k_requant(const uint64_t* rows, const int* emin, const int* e_x, int* ym, int* ye, TG_ARGS) {
    RTFXK_REQUANT(RTFX_EMIT_CODE)
}
template <int OUT>
void k_argmax(const uint64_t* rows, const int* emin, const int* e_x, uint32_t* idx, TG_ARGS) {
    RTFXK_ARGMAX(RTFX_EMIT_CODE)
}
template <int N, bool HAS_W, bool MEAN, int EPS>
void k_norm(const int64_t* xm, const int* xe, const uint16_t* w, int* ym, int* ye, TG_ARGS) {
    RTFXK_NORM(RTFX_EMIT_CODE)
}
template <int N>
void k_swiglu(const int* gm, const int* ge, const int* um, const int* ue, int* ym, int* ye, uint64_t* scr, TG_ARGS) {
    RTFXK_SWIGLU(RTFX_EMIT_CODE)
}
template <int N>
void k_resid(const int64_t* rm, const int* re, const int* dm, const int* de, int64_t* om, int* oe, TG_ARGS) {
    RTFXK_RESID(RTFX_EMIT_CODE)
}

#undef device
#undef threadgroup
#undef TG_ARGS

// Runs gx * gy threadgroups of tg threads, one threadgroup at a time.
template <class F>
void launch(int tg, int gx, int gy, F f) {
    for (int y = 0; y < gy; ++y)
        for (int xg = 0; xg < gx; ++xg) {
            std::barrier<> bar(tg);
            g_bar = &bar;
            std::vector<std::thread> th;
            th.reserve(static_cast<size_t>(tg));
            for (int t = 0; t < tg; ++t)
                th.emplace_back([&, t] { f(uint3{uint(t), 0, 0}, uint3{uint(xg), uint(y), 0}); });
            for (auto& h : th) h.join();
        }
}

uint16_t bf(double v) {
    const float f = float(v);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int K, int OUT, int M, int BITS>
bool case_equal(uint64_t seed) {
    constexpr int G = K / 64, R = (256 / G) > 1 ? 256 / G : 1, VB = M < 4 ? M : 4;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0, 1);
    std::vector<uint16_t> xb(static_cast<size_t>(M) * K);
    for (auto& v : xb) {
        double a = nd(rng);
        if (rng() % 100 == 0) a *= 48;
        v = bf(a);
    }
    if (M > 2) xb[static_cast<size_t>(K) + 3] = 0x7f80;  // vector 1 holds +inf
    std::vector<uint32_t> w(static_cast<size_t>(OUT) * K * BITS / 32);
    for (auto& v : w) v = uint32_t(rng());
    std::vector<uint16_t> sc(static_cast<size_t>(OUT) * G), bi(static_cast<size_t>(OUT) * G);
    for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = bf(std::fabs(nd(rng)) * 0.003 + 1e-5);
        bi[i] = bf(nd(rng) * 0.05);
    }
    if (OUT > 7)
        for (int g = 0; g < G; ++g) sc[static_cast<size_t>(7) * G + g] = bi[static_cast<size_t>(7) * G + g] = 0;  // an all-zero row
    std::vector<int> emin;
    CHECK(rt::fx_row_exponents(sc.data(), bi.data(), OUT, G, emin).empty());

    std::vector<int> dm(static_cast<size_t>(M) * K), de(M), dym(static_cast<size_t>(M) * OUT), dye(M);
    std::vector<uint64_t> dR(static_cast<size_t>(M) * OUT * 2);
    std::vector<uint32_t> didx(M);
    const int xs[1] = {M};
    launch(256, 1, M, [&](uint3 a, uint3 b) { k_from_bf16<K>(xb.data(), dm.data(), de.data(), a, b); });
    launch(R * G, (OUT + R - 1) / R, (M + VB - 1) / VB, [&](uint3 a, uint3 b) {
        k_rows<K, BITS, G, R, VB, OUT>(dm.data(), w.data(), sc.data(), bi.data(), emin.data(), dR.data(), xs, a, b);
    });
    launch(256, 1, M,
           [&](uint3 a, uint3 b) { k_requant<OUT>(dR.data(), emin.data(), de.data(), dym.data(), dye.data(), a, b); });
    launch(256, 1, M, [&](uint3 a, uint3 b) { k_argmax<OUT>(dR.data(), emin.data(), de.data(), didx.data(), a, b); });

    std::vector<int> tm(static_cast<size_t>(M) * K, 0), te(M), tym(static_cast<size_t>(M) * OUT), tye(M);
    std::vector<uint64_t> tR(static_cast<size_t>(M) * OUT * 2);
    std::vector<uint32_t> tidx(M);
    rt::FxVec v;
    for (int i = 0; i < M; ++i) {
        if (rt::fx_from_bf16(xb.data() + static_cast<size_t>(i) * K, K, v)) {
            std::copy(v.m.begin(), v.m.end(), tm.begin() + static_cast<size_t>(i) * K);
            te[static_cast<size_t>(i)] = v.e;
        } else {
            te[static_cast<size_t>(i)] = RTFX_BAD;
        }
    }
    rt::fx_qmv_rows_cpu(tm.data(), w.data(), sc.data(), bi.data(), emin.data(), tR.data(), M, K, OUT, BITS);
    std::vector<int> te_ok(te);
    for (int& e : te_ok)
        if (e == RTFX_BAD) e = 0;
    rt::fx_requant_rows_cpu(tR.data(), emin.data(), te_ok.data(), tym.data(), tye.data(), M, OUT);
    rt::fx_argmax_rows_cpu(tR.data(), emin.data(), tidx.data(), M, OUT);
    for (int i = 0; i < M; ++i)
        if (te[static_cast<size_t>(i)] == RTFX_BAD) {
            std::fill(tym.begin() + static_cast<size_t>(i) * OUT, tym.begin() + size_t(i + 1) * OUT, 0);
            tye[static_cast<size_t>(i)] = RTFX_BAD;
            tidx[static_cast<size_t>(i)] = 0xffffffffu;
        }
    const int bad = (dm != tm) + 2 * (de != te) + 4 * (dR != tR) + 8 * (dym != tym) + 16 * (dye != tye) +
                    32 * (didx != tidx);
    std::printf("  K=%d OUT=%d M=%d BITS=%d (R=%d G=%d VB=%d): %s\n", K, OUT, M, BITS, R, G, VB,
                bad ? "DIFFER" : "equal");
    if (bad) std::printf("    mask %d (1 m, 2 e, 4 rows, 8 ym, 16 ye, 32 idx)\n", bad);
    return bad == 0;
}

// FX-2. Each case draws one draw a statement (the order of an expression's draws is unspecified).
constexpr int kEps = 0x358637bd;  // the bits of 1e-6f

int64_t draw_mag(std::mt19937_64& rng, int bits) {
    const uint64_t raw = rng();
    const int drop = int(rng() % 12);
    const uint64_t mag = raw & ((uint64_t(1) << (bits - (drop < bits ? drop : 0))) - 1);
    const bool neg = (rng() & 1) != 0;
    return neg ? -int64_t(mag) : int64_t(mag);
}

// The norm on M vectors of N: vector 0 an int64 residual (59 bits), vector 1 an int32 activation (29 bits),
// vector 2 tiny (eps dominates), vector 3 all zero, vector 4 RTFX_BAD; bad_w puts +inf in the weight.
template <int N, bool HAS_W, bool MEAN, int M>
bool norm_equal(uint64_t seed, bool bad_w) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> xm(static_cast<size_t>(M) * N);
    std::vector<int> xe(M);
    for (int v = 0; v < M; ++v) {
        const int bits = v % 2 == 0 ? 59 : 29;
        for (int i = 0; i < N; ++i) xm[static_cast<size_t>(v) * N + static_cast<size_t>(i)] = draw_mag(rng, bits);
        const int off = int(rng() % 9);
        xe[static_cast<size_t>(v)] = -bits + off - 4 - (v == 2 ? 70 : 0);
        if (v == 3) std::fill(xm.begin() + static_cast<size_t>(v) * N, xm.begin() + static_cast<size_t>(v + 1) * N, 0);
        if (v == 4) xe[static_cast<size_t>(v)] = RTFX_BAD;
    }
    std::vector<uint16_t> w(HAS_W ? N : 1, 0);
    if (HAS_W)
        for (auto& b : w) {
            const uint16_t mag = uint16_t(0x3f00u + (rng() % 0x100u));
            const bool neg = rng() % 16 == 0;
            b = uint16_t(mag | (neg ? 0x8000u : 0u));
        }
    if (HAS_W && N > 7) w[3] = 0;  // a zero weight
    if (HAS_W && bad_w) w[N - 1] = 0x7f80;
    std::vector<int> dym(static_cast<size_t>(M) * N, 7), dye(M, 7);
    launch(256, 1, M, [&](uint3 a, uint3 b) {
        k_norm<N, HAS_W, MEAN, kEps>(xm.data(), xe.data(), w.data(), dym.data(), dye.data(), a, b);
    });
    std::vector<int> tym(static_cast<size_t>(M) * N), tye(M);
    for (int v = 0; v < M; ++v) {
        int* yv = tym.data() + static_cast<size_t>(v) * N;
        const bool ok = xe[static_cast<size_t>(v)] != RTFX_BAD &&
                        rt::fx_norm(xm.data() + static_cast<size_t>(v) * N, xe[static_cast<size_t>(v)], N,
                                    HAS_W ? w.data() : nullptr, uint32_t(kEps), MEAN, yv, &tye[static_cast<size_t>(v)]);
        if (!ok) {
            std::fill(yv, yv + N, 0);
            tye[static_cast<size_t>(v)] = RTFX_BAD;
        }
    }
    const int bad = (dym != tym) + 2 * (dye != tye);
    std::printf("  norm N=%d M=%d %s %s%s: %s\n", N, M, MEAN ? "rms" : "l2", HAS_W ? "weight" : "no weight",
                bad_w ? " (inf weight)" : "", bad ? "DIFFER" : "equal");
    if (bad) std::printf("    mask %d (1 ym, 2 ye)\n", bad);
    if (bad_w) CHECK(std::all_of(tye.begin(), tye.end(), [](int e) { return e == RTFX_BAD; }));
    return bad == 0;
}

// SwiGLU on M vectors of N: vector 1 has a zero gate, vector 2 RTFX_BAD in the gate, vector 3 RTFX_BAD in up.
template <int N, int M>
bool swiglu_equal(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> gm(static_cast<size_t>(M) * N), um(static_cast<size_t>(M) * N), ge(M), ue(M);
    for (auto& x : gm) x = int(draw_mag(rng, 30));
    for (auto& x : um) x = int(draw_mag(rng, 30));
    for (int v = 0; v < M; ++v) {
        const int a = int(rng() % 12);
        ge[static_cast<size_t>(v)] = -29 + a - 6;
        const int b = int(rng() % 12);
        ue[static_cast<size_t>(v)] = -29 + b - 6;
    }
    if (M > 1) std::fill(gm.begin() + N, gm.begin() + 2 * N, 0);
    if (M > 2) ge[2] = RTFX_BAD;
    if (M > 3) ue[3] = RTFX_BAD;
    std::vector<int> dym(static_cast<size_t>(M) * N, 7), dye(M, 7);
    std::vector<uint64_t> scr(static_cast<size_t>(M) * N * 2);
    launch(256, 1, M, [&](uint3 a, uint3 b) {
        k_swiglu<N>(gm.data(), ge.data(), um.data(), ue.data(), dym.data(), dye.data(), scr.data(), a, b);
    });
    std::vector<int> tym(static_cast<size_t>(M) * N), tye(M);
    for (int v = 0; v < M; ++v) {
        int* yv = tym.data() + static_cast<size_t>(v) * N;
        if (ge[static_cast<size_t>(v)] == RTFX_BAD || ue[static_cast<size_t>(v)] == RTFX_BAD) {
            std::fill(yv, yv + N, 0);
            tye[static_cast<size_t>(v)] = RTFX_BAD;
        } else {
            rt::fx_swiglu(gm.data() + static_cast<size_t>(v) * N, ge[static_cast<size_t>(v)],
                          um.data() + static_cast<size_t>(v) * N, ue[static_cast<size_t>(v)], N, yv,
                          &tye[static_cast<size_t>(v)]);
        }
    }
    const int bad = (dym != tym) + 2 * (dye != tye);
    std::printf("  swiglu N=%d M=%d: %s\n", N, M, bad ? "DIFFER" : "equal");
    if (bad) std::printf("    mask %d (1 ym, 2 ye)\n", bad);
    return bad == 0;
}

// The residual add on M vectors of N: vector 1 all zero (the empty-top rule), vector 2 RTFX_BAD in the residual,
// vector 3 RTFX_BAD in the delta; the exponent spread between residual and delta varies across vectors.
template <int N, int M>
bool resid_equal(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> rm(static_cast<size_t>(M) * N);
    std::vector<int> dm(static_cast<size_t>(M) * N), re(M), de(M);
    for (auto& x : rm) x = draw_mag(rng, 60);
    for (auto& x : dm) x = int(draw_mag(rng, 30));
    for (int v = 0; v < M; ++v) {
        const int a = int(rng() % 120);
        re[static_cast<size_t>(v)] = a - 60;
        const int b = int(rng() % 160);
        de[static_cast<size_t>(v)] = re[static_cast<size_t>(v)] + b - 80;
    }
    if (M > 1) {
        std::fill(rm.begin() + N, rm.begin() + 2 * N, 0);
        std::fill(dm.begin() + N, dm.begin() + 2 * N, 0);
    }
    if (M > 2) re[2] = RTFX_BAD;
    if (M > 3) de[3] = RTFX_BAD;
    std::vector<int64_t> dom(static_cast<size_t>(M) * N, 7);
    std::vector<int> doe(M, 7);
    launch(256, 1, M, [&](uint3 a, uint3 b) {
        k_resid<N>(rm.data(), re.data(), dm.data(), de.data(), dom.data(), doe.data(), a, b);
    });
    std::vector<int64_t> tom(static_cast<size_t>(M) * N);
    std::vector<int> toe(M);
    for (int v = 0; v < M; ++v) {
        int64_t* ov = tom.data() + static_cast<size_t>(v) * N;
        if (re[static_cast<size_t>(v)] == RTFX_BAD || de[static_cast<size_t>(v)] == RTFX_BAD) {
            std::fill(ov, ov + N, 0);
            toe[static_cast<size_t>(v)] = RTFX_BAD;
        } else {
            rt::fx_residual_add(rm.data() + static_cast<size_t>(v) * N, re[static_cast<size_t>(v)],
                                dm.data() + static_cast<size_t>(v) * N, de[static_cast<size_t>(v)], N, ov,
                                &toe[static_cast<size_t>(v)]);
        }
    }
    const int bad = (dom != tom) + 2 * (doe != toe);
    std::printf("  resid N=%d M=%d: %s\n", N, M, bad ? "DIFFER" : "equal");
    if (bad) std::printf("    mask %d (1 om, 2 oe)\n", bad);
    return bad == 0;
}

}  // namespace sim

namespace {

RT_TEST(kernel_bodies_equal_the_twin_in_their_launch_shapes) {
    // Every launch shape class: R > 1 and R = 1 (256 groups), VB 1..4 with a partial last vector block, a partial
    // last row block, a non-finite vector, an all-zero row, both bit widths.
    CHECK((sim::case_equal<1024, 96, 5, 8>(1)));
    CHECK((sim::case_equal<1024, 96, 5, 4>(2)));
    CHECK((sim::case_equal<3584, 90, 3, 4>(3)));
    CHECK((sim::case_equal<3584, 90, 1, 8>(4)));
    CHECK((sim::case_equal<2048, 33, 6, 8>(5)));
    CHECK((sim::case_equal<64, 17, 2, 4>(6)));
    CHECK((sim::case_equal<16384, 9, 2, 8>(7)));
}

RT_TEST(fx2_kernel_bodies_equal_the_twin_in_their_launch_shapes) {
    // N a multiple of 256, not one, below 256 and the FFN width; with and without a weight; RMS and L2; a non-finite
    // weight; zero vectors; RTFX_BAD inputs.
    CHECK((sim::norm_equal<1024, true, true, 5>(21, false)));
    CHECK((sim::norm_equal<1000, false, true, 5>(22, false)));
    CHECK((sim::norm_equal<100, true, false, 5>(23, false)));
    CHECK((sim::norm_equal<128, false, false, 3>(24, false)));
    CHECK((sim::norm_equal<3584, true, true, 2>(25, false)));
    CHECK((sim::norm_equal<777, true, true, 3>(26, true)));
    CHECK((sim::swiglu_equal<1024, 4>(31)));
    CHECK((sim::swiglu_equal<1000, 5>(32)));
    CHECK((sim::swiglu_equal<100, 1>(33)));
    CHECK((sim::swiglu_equal<3584, 2>(34)));
    CHECK((sim::resid_equal<1024, 4>(41)));
    CHECK((sim::resid_equal<1000, 5>(42)));
    CHECK((sim::resid_equal<100, 1>(43)));
    CHECK((sim::resid_equal<3584, 2>(44)));
}

RT_TEST(the_metal_header_puts_every_preprocessor_line_at_a_line_start) {
    // The two kernel headers as rt_fx_qmv_mlx.h and rt_fx_ops_mlx.h join them.
    const std::string bad_def = "#define RTFX_BAD (-2147483647 - 1)\n";
    for (const std::string& h : {std::string(rtfx_metal_header()) + rtfxq_metal_header() + bad_def,
                                 std::string(rtfx_metal_header()) + rtfxo_metal_header() + bad_def}) {
        size_t bad = 0;
        for (size_t at = h.find("#define"); at != std::string::npos; at = h.find("#define", at + 1))
            bad += at != 0 && h[at - 1] != '\n';
        CHECK(bad == 0);
        CHECK(h.back() == '\n');
    }
}

RT_TEST(the_kernel_text_holds_no_float_type) {
    for (const char* t : {RTFXK_FROM_BF16(RTFX_EMIT_TEXT), RTFXK_ROWS(RTFX_EMIT_TEXT), RTFXK_REQUANT(RTFX_EMIT_TEXT),
                          RTFXK_ARGMAX(RTFX_EMIT_TEXT), RTFXK_NORM(RTFX_EMIT_TEXT), RTFXK_SWIGLU(RTFX_EMIT_TEXT),
                          RTFXK_RESID(RTFX_EMIT_TEXT)}) {
        const std::string s(t);
        for (const char* word : {"float", "half", "bfloat", "double"}) CHECK(s.find(word) == std::string::npos);
    }
}

}  // namespace

RT_TEST_MAIN()

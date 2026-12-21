// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stages FX-1 and FX-2 (ONE_MIND.md 3.4.5.5). No
// source counterpart. PROPOSED.
//
// The FX-1 and FX-2 Metal kernel bodies (rt_fx_kernels.h) run as C++ against the twin, with one host thread per Metal thread,
// threadgroup memory shared by the group's threads and real barriers (std::barrier), one threadgroup at a time, in
// the launch shapes rt_fx_qmv_mlx.h, rt_fx_ops_mlx.h and rt_fx_gdn_mlx.h use. It checks what the CPU node cannot: the kernels' indexing, their
// threadgroup reductions, the partial last threadgroup, the RTFX_BAD rules and the text joining (the Metal header
// is checked for a preprocessor line that does not start a line). It does not check the Metal compiler: the M1 does.
#include "rt_fx_gdn_kernels.h"
#include "rt_fx_kernels.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <atomic>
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
enum class mem_flags { mem_threadgroup, mem_device };
// A sense-reversing barrier that yields while it waits: launch_pool's, for the FX-4 chains, whose many short
// threadgroups would spend most of their time in std::barrier's sleeps and wakes with 256 threads on a few cores.
struct SpinBarrier {
    explicit SpinBarrier(int n) : n_(n) {}
    void arrive_and_wait() {
        const unsigned gen = gen_.load(std::memory_order_acquire);
        if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
            count_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (gen_.load(std::memory_order_acquire) == gen) std::this_thread::yield();
        }
    }
    std::atomic<int> count_{0};
    std::atomic<unsigned> gen_{0};
    int n_;
};
inline std::barrier<>* g_bar = nullptr;
inline SpinBarrier* g_spin = nullptr;
inline void threadgroup_barrier(mem_flags) {
    if (g_spin != nullptr)
        g_spin->arrive_and_wait();
    else
        g_bar->arrive_and_wait();
}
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

// FX-4 (rt_fx_gdn_kernels.h), in rt_fx_gdn_mlx.h's launch shapes.
template <int HK, int DK, int DV, int KC, int NS, int CD, int SEG>
void k_gdn_conv(const int* qkv, const int* qkv_e, const int* conv_m, const int* conv_e, const uint16_t* conv_w,
                int64_t* c64, int* ce, const int* qkv_e_shape, TG_ARGS) {
    RTFXK_GDN_CONV(RTFX_EMIT_CODE)
}
template <int HK, int HV, int DK, int DV, int KC, int NS, int CD>
void k_gdn_head(const int* nqk, const int* nqke, const int64_t* c64, const int* ce, const int* am, const int* ae,
                const int* bm, const int* be, const int* qkv_e, const int* conv_e, const uint64_t* A_m, const int* A_e,
                const int64_t* dt_sig, const int* dt_e, const int64_t* S_in, const int* Se_in, int64_t* S_out,
                int* Se_out, int64_t* o, int* oe, const int* qkv_e_shape, TG_ARGS) {
    RTFXK_GDN_HEAD(RTFX_EMIT_CODE)
}
template <int HV, int DV>
void k_gdn_out(const int* z, const int* ze, const int* nm, const int* ne, int* y, int* ye, uint64_t* scr, TG_ARGS) {
    RTFXK_GDN_OUT(RTFX_EMIT_CODE)
}
template <int KC, int CD>
void k_gdn_hist(const int* qkv, const int* qkv_e, const int* conv_m, const int* conv_e, int* hm, int* he,
                const int* qkv_e_shape, TG_ARGS) {
    RTFXK_GDN_HIST(RTFX_EMIT_CODE)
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

// The same, with one pool of tg host threads for the whole launch (each runs its thread of every threadgroup in
// turn, with a barrier between threadgroups) and SpinBarrier: one threadgroup at a time, as above.
template <class F>
void launch_pool(int tg, int gx, int gy, F f) {
    SpinBarrier bar(tg);
    g_spin = &bar;
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(tg));
    for (int t = 0; t < tg; ++t)
        th.emplace_back([&, t] {
            for (int y = 0; y < gy; ++y)
                for (int xg = 0; xg < gx; ++xg) {
                    f(uint3{uint(t), 0, 0}, uint3{uint(xg), uint(y), 0});
                    bar.arrive_and_wait();
                }
        });
    for (auto& h : th) h.join();
    g_spin = nullptr;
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


// FX-4: the whole GPU chain of rt_fx_gdn_mlx.h's fx_gdn (conv kernel, the FX-2 norm kernel as the q/k L2 norm, head
// kernel, the norm kernel as the gated RMSNorm, out kernel, hist kernel), with the slices the node takes between
// them, against the twin stepping the same tokens one at a time. Weights and tokens at test_fx_gdn's realistic
// scale; one draw a statement.
struct GdnDraw {
    std::mt19937_64 g;
    std::normal_distribution<double> nd{0.0, 1.0};
    double normal() { return nd(g); }
    double uniform() { return double(g() >> 11) / 9007199254740992.0; }
};

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// An int32 block vector (top bit 29) of the given values.
void to_block(const std::vector<double>& x, int* m, int& e) {
    double mx = 0;
    for (double v : x) mx = std::max(mx, std::fabs(v));
    if (mx == 0) {
        std::fill(m, m + x.size(), 0);
        e = 0;
        return;
    }
    int e2 = 0;
    std::frexp(mx, &e2);
    e = e2 - 30;
    for (size_t i = 0; i < x.size(); ++i) m[i] = int(std::llround(std::ldexp(x[i], -e)));
}

// One call's inputs for n sequences of lt tokens, row-major [n][lt][...] as rt_fx_gdn_mlx.h takes them.
struct GdnIn {
    std::vector<int> qkv, qkv_e, z, ze, am, ae, bm, be;
};
struct GdnSt {
    std::vector<int> conv_m, conv_e, Se;
    std::vector<int64_t> S;
};

template <int HK, int HV, int DK, int DV, int KC>
void gdn_chain(const rt::FxGdnLayer& L, int n, int lt, const GdnIn& in, const GdnSt& st, GdnSt& out,
               std::vector<int>& y, std::vector<int>& ye, std::vector<int64_t>& c64, std::vector<int>& ce,
               std::vector<int64_t>& o, std::vector<int>& oe) {
    constexpr int CD = 2 * HK * DK + HV * DV, NS = 2 * HK + HV, SEG = DK > DV ? DK : DV;
    const int shp[2] = {n, lt};
    const size_t rows = size_t(n) * size_t(lt);
    c64.assign(rows * CD, 7);
    ce.assign(rows * NS, 7);
    launch_pool(256, NS, int(rows), [&](uint3 a, uint3 b) {
        k_gdn_conv<HK, DK, DV, KC, NS, CD, SEG>(in.qkv.data(), in.qkv_e.data(), st.conv_m.data(), st.conv_e.data(),
                                                L.conv_w.data(), c64.data(), ce.data(), shp, a, b);
    });
    // The q and k blocks as the node slices them: c64[..., :2 HK DK] as [rows 2 HK, DK], ce[..., :2 HK].
    const size_t nqv = rows * 2 * HK;
    std::vector<int64_t> qk(nqv * DK);
    std::vector<int> qke(nqv);
    for (size_t r = 0; r < rows; ++r) {
        std::copy(c64.begin() + std::ptrdiff_t(r * CD), c64.begin() + std::ptrdiff_t(r * CD + 2 * HK * DK),
                  qk.begin() + std::ptrdiff_t(r * 2 * HK * DK));
        std::copy(ce.begin() + std::ptrdiff_t(r * NS), ce.begin() + std::ptrdiff_t(r * NS + 2 * HK),
                  qke.begin() + std::ptrdiff_t(r * 2 * HK));
    }
    std::vector<int> nqk(nqv * DK, 7), nqke(nqv, 7);
    const std::vector<uint16_t> no_w(1, 0);
    launch_pool(256, 1, int(nqv), [&](uint3 a, uint3 b) {
        k_norm<DK, false, false, kEps>(qk.data(), qke.data(), no_w.data(), nqk.data(), nqke.data(), a, b);
    });
    std::vector<uint64_t> A_m(L.A_m.begin(), L.A_m.end());
    out.S.assign(st.S.size(), 7);
    out.Se.assign(st.Se.size(), 7);
    o.assign(rows * HV * DV, 7);
    oe.assign(rows * HV, 7);
    launch_pool(256, HV, n, [&](uint3 a, uint3 b) {
        k_gdn_head<HK, HV, DK, DV, KC, NS, CD>(nqk.data(), nqke.data(), c64.data(), ce.data(), in.am.data(),
                                               in.ae.data(), in.bm.data(), in.be.data(), in.qkv_e.data(),
                                               st.conv_e.data(), A_m.data(), L.A_e.data(), L.dt_sig.data(),
                                               L.dt_e.data(), st.S.data(), st.Se.data(), out.S.data(), out.Se.data(),
                                               o.data(), oe.data(), shp, a, b);
    });
    std::vector<int> nm(rows * HV * DV, 7), ne(rows * HV, 7);
    launch_pool(256, 1, int(rows * HV), [&](uint3 a, uint3 b) {
        k_norm<DV, true, true, kEps>(o.data(), oe.data(), L.norm_w.data(), nm.data(), ne.data(), a, b);
    });
    y.assign(rows * HV * DV, 7);
    ye.assign(rows, 7);
    std::vector<uint64_t> scr(rows * HV * DV * 2);
    launch_pool(256, 1, int(rows), [&](uint3 a, uint3 b) {
        k_gdn_out<HV, DV>(in.z.data(), in.ze.data(), nm.data(), ne.data(), y.data(), ye.data(), scr.data(), a, b);
    });
    out.conv_m.assign(st.conv_m.size(), 7);
    out.conv_e.assign(st.conv_e.size(), 7);
    launch_pool(256, KC - 1, n, [&](uint3 a, uint3 b) {
        k_gdn_hist<KC, CD>(in.qkv.data(), in.qkv_e.data(), st.conv_m.data(), st.conv_e.data(), out.conv_m.data(),
                           out.conv_e.data(), shp, a, b);
    });
}

// n sequences warmed by `warm` twin steps, then the next tokens fed to the chain in the given chunks (each chunk
// one call: 1 is a decode step, more is a prefill), and to the twin one token at a time. bad: 0 none; 1 RTFX_BAD
// inputs (sequence 0: z at token 1; 1: qkv at 2; 2: a at 1; 3: b at 0); 2 a BAD state (sequence 0: one head's
// exponent; sequence 1: one history row); 3 a conv sum whose rounding is a tie broken by the sticky bit (K = 4).
// Every output and the final state must have the twin's bits.
template <int HK, int HV, int DK, int DV, int KC>
bool gdn_equal(uint64_t seed, int n, int warm, const std::vector<int>& chunks, int bad) {
    constexpr int CD = 2 * HK * DK + HV * DV;
    constexpr int VD = HV * DV;
    GdnDraw r{std::mt19937_64(seed)};
    std::vector<uint16_t> conv_w, norm_w;
    std::vector<uint32_t> A_log, dt_bias;
    for (int i = 0; i < CD * KC; ++i) {
        const double v = 0.4 * r.normal();
        conv_w.push_back(bad == 3 ? bf(1.0) : bf(v));
    }
    for (int i = 0; i < DV; ++i) {
        const double v = 1.0 + 0.2 * r.normal();
        norm_w.push_back(bf(v));
    }
    for (int h = 0; h < HV; ++h) {
        const double A = 1.0 + 15.0 * r.uniform();
        A_log.push_back(f32_bits(float(std::log(A))));
        const double u = r.uniform();
        const double dt = std::exp(std::log(1e-3) + (std::log(1e-1) - std::log(1e-3)) * u);
        dt_bias.push_back(f32_bits(float(std::log(std::expm1(dt)))));
    }
    rt::FxGdnSpec spec;
    spec.key_heads = HK;
    spec.value_heads = HV;
    spec.key_dim = DK;
    spec.value_dim = DV;
    spec.conv_kernel = KC;
    spec.conv_w = conv_w.data();
    spec.norm_w = norm_w.data();
    spec.A_log = A_log.data();
    spec.dt_bias = dt_bias.data();
    spec.l2_eps = uint32_t(kEps);
    spec.rms_eps = uint32_t(kEps);
    rt::FxGdnLayer L;
    CHECK(rt::fx_gdn_load(spec, L) == nullptr);
    int total = 0;
    for (int c : chunks) total += c;
    const int steps = warm + total;
    // Tokens [n][steps].
    GdnIn all;
    all.qkv.resize(size_t(n) * steps * CD);
    all.z.resize(size_t(n) * steps * VD);
    all.am.resize(size_t(n) * steps * HV);
    all.bm.resize(size_t(n) * steps * HV);
    all.qkv_e.resize(size_t(n) * steps);
    all.ze.resize(size_t(n) * steps);
    all.ae.resize(size_t(n) * steps);
    all.be.resize(size_t(n) * steps);
    for (size_t row = 0; row < size_t(n) * steps; ++row) {
        std::vector<double> x(CD), zz(VD), a(HV), b(HV);
        for (auto& v : x) {
            const double g = r.normal();
            const bool outlier = r.g() % 100 == 0;
            v = outlier ? 8.0 * g : g;
        }
        for (auto& v : zz) v = r.normal();
        for (auto& v : a) v = r.normal();
        for (auto& v : b) v = 1.5 * r.normal();
        to_block(x, &all.qkv[row * CD], all.qkv_e[row]);
        to_block(zz, &all.z[row * VD], all.ze[row]);
        to_block(a, &all.am[row * HV], all.ae[row]);
        to_block(b, &all.bm[row * HV], all.be[row]);
    }
    auto at = [&](int q, int u) { return size_t(q) * steps + size_t(warm + u); };
    if (bad == 1) {
        if (n > 0 && total > 1) all.ze[at(0, 1)] = RTFX_BAD;
        if (n > 1 && total > 2) all.qkv_e[at(1, 2)] = RTFX_BAD;
        if (n > 2 && total > 1) all.ae[at(2, 1)] = RTFX_BAD;
        if (n > 3) all.be[at(3, 0)] = RTFX_BAD;
    }
    // The twin: warm, then the state the chain starts from, then the rest token by token.
    std::vector<rt::FxGdnState> tw(static_cast<size_t>(n));
    std::vector<int> ty(size_t(n) * total * VD), tye(size_t(n) * total);
    // The twin's conv blocks (fx_gdn_conv: q, k, v int64 with one exponent a head) of every token whose window holds
    // no BAD row, laid out as the conv kernel's c64 and ce rows; tc_ok marks them.
    constexpr int NS = 2 * HK + HV;
    std::vector<int64_t> tc(size_t(n) * total * CD);
    std::vector<int> tce(size_t(n) * total * NS);
    std::vector<char> tc_ok(size_t(n) * total, 0);
    // The twin's readout o (int64, one exponent a head) of every token that does not start from or bring a BAD,
    // from fx_gdn_conv, fx_gdn_qk and fx_gdn_head on a copy of the state, as fx_gdn_step composes them; to_ok marks
    // them.
    std::vector<int64_t> to(size_t(n) * total * VD);
    std::vector<int> toe(size_t(n) * total * HV);
    std::vector<char> to_ok(size_t(n) * total, 0);
    GdnSt st0;
    for (int q = 0; q < n; ++q) {
        rt::fx_gdn_state_init(L, tw[size_t(q)]);
        for (int u = -warm; u < total; ++u) {
            if (u == 0) {
                if (bad == 2 && q == 0) tw[0].S_e[HV - 1] = RTFX_BAD;
                if (bad == 2 && q == 1) tw[1].conv_e[0] = RTFX_BAD;
                if (bad == 3) {
                    // Every tap 1.0; the first window is 2^29, then 2^-33, then 2^-200 (below the conv sum's grid
                    // 2^(T - 118)): the 62-bit rounding of 2^29 + 2^-33 is a tie that only the sticky bit breaks.
                    std::fill(tw[size_t(q)].conv_m.begin(), tw[size_t(q)].conv_m.end(), 0);
                    std::fill(tw[size_t(q)].conv_m.begin() + CD, tw[size_t(q)].conv_m.begin() + 2 * CD, 1 << 29);
                    std::fill(tw[size_t(q)].conv_m.begin() + 2 * CD, tw[size_t(q)].conv_m.begin() + 3 * CD, 1);
                    tw[size_t(q)].conv_e = {0, 0, -33};
                    const size_t row0 = at(q, 0);
                    std::fill(all.qkv.begin() + std::ptrdiff_t(row0 * CD), all.qkv.begin() + std::ptrdiff_t(row0 * CD + CD), 1);
                    all.qkv_e[row0] = -200;
                }
                st0.conv_m.insert(st0.conv_m.end(), tw[size_t(q)].conv_m.begin(), tw[size_t(q)].conv_m.end());
                st0.conv_e.insert(st0.conv_e.end(), tw[size_t(q)].conv_e.begin(), tw[size_t(q)].conv_e.end());
                st0.S.insert(st0.S.end(), tw[size_t(q)].S.begin(), tw[size_t(q)].S.end());
                st0.Se.insert(st0.Se.end(), tw[size_t(q)].S_e.begin(), tw[size_t(q)].S_e.end());
            }
            const size_t row = at(q, u);
            bool clean = all.qkv_e[row] != RTFX_BAD;
            for (int e : tw[size_t(q)].conv_e) clean = clean && e != RTFX_BAD;
            if (u >= 0 && clean) {
                const size_t o = size_t(q) * total + size_t(u);
                int64_t* c = &tc[o * CD];
                int* e = &tce[o * NS];
                rt::fx_gdn_conv(L, tw[size_t(q)], &all.qkv[row * CD], all.qkv_e[row], c, e, c + HK * DK, e + HK,
                                c + 2 * HK * DK, e + 2 * HK);
                tc_ok[o] = 1;
            }
            bool fine = clean && all.ae[row] != RTFX_BAD && all.be[row] != RTFX_BAD;
            for (int e : tw[size_t(q)].S_e) fine = fine && e != RTFX_BAD;
            if (u >= 0 && fine) {
                const size_t o = size_t(q) * total + size_t(u);
                rt::FxGdnState cp = tw[size_t(q)];
                std::vector<int64_t> c(CD);
                std::vector<int> e(NS), qn(2 * HK * DK), qne(2 * HK);
                rt::fx_gdn_conv(L, cp, &all.qkv[row * CD], all.qkv_e[row], c.data(), e.data(), c.data() + HK * DK,
                                e.data() + HK, c.data() + 2 * HK * DK, e.data() + 2 * HK);
                for (int h = 0; h < HK; ++h)
                    CHECK(rt::fx_gdn_qk(L, &c[size_t(h) * DK], e[size_t(h)], &c[size_t(HK + h) * DK], e[size_t(HK + h)],
                                        &qn[size_t(h) * DK], &qne[size_t(h)], &qn[size_t(HK + h) * DK],
                                        &qne[size_t(HK + h)]));
                for (int h = 0; h < HV; ++h) {
                    const int kh = h / (HV / HK);
                    int ge = 0;
                    const uint64_t G = rtfx_gdn_decay(all.am[row * HV + size_t(h)], all.ae[row], L.dt_sig[size_t(h)],
                                                      L.dt_e[size_t(h)], L.A_m[size_t(h)], L.A_e[size_t(h)], &ge);
                    const uint64_t beta = rtfx_sigmoid62(all.bm[row * HV + size_t(h)], all.be[row]);
                    rt::fx_gdn_head(DK, DV, &cp.S[size_t(h) * DV * DK], &cp.S_e[size_t(h)], &qn[size_t(kh) * DK],
                                    qne[size_t(kh)], &qn[size_t(HK + kh) * DK], qne[size_t(HK + kh)],
                                    &c[size_t(2 * HK * DK + h * DV)], e[size_t(2 * HK + h)], G, ge, beta,
                                    &to[o * VD + size_t(h) * DV], &toe[o * HV + size_t(h)]);
                }
                to_ok[o] = 1;
            }
            int dy[VD];
            int dye = 0;
            int* yp = u >= 0 ? &ty[(size_t(q) * total + size_t(u)) * VD] : dy;
            int* yep = u >= 0 ? &tye[size_t(q) * total + size_t(u)] : &dye;
            CHECK(rt::fx_gdn_step(L, tw[size_t(q)], &all.qkv[row * CD], all.qkv_e[row], &all.z[row * VD],
                                  all.ze[row], &all.am[row * HV], all.ae[row], &all.bm[row * HV], all.be[row], yp,
                                  yep) == nullptr);
        }
    }
    // The chain, chunk by chunk.
    std::vector<int> dy(size_t(n) * total * VD, 7), dye(size_t(n) * total, 7);
    size_t conv_diff = 0, conv_rows = 0, o_diff = 0, o_rows = 0;
    GdnSt st = st0;
    int u0 = 0;
    for (int lt : chunks) {
        GdnIn in;
        for (int q = 0; q < n; ++q)
            for (int u = u0; u < u0 + lt; ++u) {
                const size_t row = at(q, u);
                in.qkv.insert(in.qkv.end(), &all.qkv[row * CD], &all.qkv[row * CD] + CD);
                in.z.insert(in.z.end(), &all.z[row * VD], &all.z[row * VD] + VD);
                in.am.insert(in.am.end(), &all.am[row * HV], &all.am[row * HV] + HV);
                in.bm.insert(in.bm.end(), &all.bm[row * HV], &all.bm[row * HV] + HV);
                in.qkv_e.push_back(all.qkv_e[row]);
                in.ze.push_back(all.ze[row]);
                in.ae.push_back(all.ae[row]);
                in.be.push_back(all.be[row]);
            }
        GdnSt next;
        std::vector<int> cy, cye, cce;
        std::vector<int64_t> cc, co;
        std::vector<int> coe;
        gdn_chain<HK, HV, DK, DV, KC>(L, n, lt, in, st, next, cy, cye, cc, cce, co, coe);
        for (int q = 0; q < n; ++q)
            for (int u = 0; u < lt; ++u) {
                const size_t src = size_t(q) * lt + size_t(u), dst = size_t(q) * total + size_t(u0 + u);
                if (tc_ok[dst]) {
                    ++conv_rows;
                    conv_diff += !std::equal(cc.begin() + std::ptrdiff_t(src * CD), cc.begin() + std::ptrdiff_t((src + 1) * CD),
                                             tc.begin() + std::ptrdiff_t(dst * CD)) ||
                                 !std::equal(cce.begin() + std::ptrdiff_t(src * NS), cce.begin() + std::ptrdiff_t((src + 1) * NS),
                                             tce.begin() + std::ptrdiff_t(dst * NS));
                }
                if (to_ok[dst]) {
                    ++o_rows;
                    o_diff += !std::equal(co.begin() + std::ptrdiff_t(src * VD), co.begin() + std::ptrdiff_t((src + 1) * VD),
                                          to.begin() + std::ptrdiff_t(dst * VD)) ||
                              !std::equal(coe.begin() + std::ptrdiff_t(src * HV), coe.begin() + std::ptrdiff_t((src + 1) * HV),
                                          toe.begin() + std::ptrdiff_t(dst * HV));
                }
                std::copy(cy.begin() + std::ptrdiff_t(src * VD), cy.begin() + std::ptrdiff_t((src + 1) * VD),
                          dy.begin() + std::ptrdiff_t(dst * VD));
                dye[dst] = cye[src];
            }
        st = next;
        u0 += lt;
    }
    GdnSt want;
    for (int q = 0; q < n; ++q) {
        want.conv_m.insert(want.conv_m.end(), tw[size_t(q)].conv_m.begin(), tw[size_t(q)].conv_m.end());
        want.conv_e.insert(want.conv_e.end(), tw[size_t(q)].conv_e.begin(), tw[size_t(q)].conv_e.end());
        want.S.insert(want.S.end(), tw[size_t(q)].S.begin(), tw[size_t(q)].S.end());
        want.Se.insert(want.Se.end(), tw[size_t(q)].S_e.begin(), tw[size_t(q)].S_e.end());
    }
    const int mask = (dy != ty) + 2 * (dye != tye) + 4 * (st.S != want.S) + 8 * (st.Se != want.Se) +
                     16 * (st.conv_m != want.conv_m) + 32 * (st.conv_e != want.conv_e) + 64 * (conv_diff != 0) +
                     128 * (o_diff != 0);
    size_t nbad = 0;
    for (int e : tye) nbad += e == RTFX_BAD;
    std::string ch;
    for (int c : chunks) ch += (ch.empty() ? "" : "+") + std::to_string(c);
    std::printf("  gdn Hk=%d Hv=%d Dk=%d Dv=%d K=%d n=%d warm=%d chunks %s bad=%d (%zu BAD outputs, %zu conv rows, %zu o rows): %s\n",
                HK, HV, DK, DV, KC, n, warm, ch.c_str(), bad, nbad, conv_rows, o_rows, mask ? "DIFFER" : "equal");
    if (mask) std::printf("    mask %d (1 y, 2 ye, 4 S, 8 Se, 16 conv_m, 32 conv_e, 64 conv blocks, 128 o)\n", mask);
    CHECK(conv_rows > 0);
    CHECK(o_rows > 0 || bad == 2);
    if (bad == 1 || bad == 2) CHECK(nbad > 0);
    return mask == 0;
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

RT_TEST(fx4_kernel_bodies_equal_the_twin_over_decode_and_prefill) {
    // Hk:Hv 1:1, 1:2, 2:4, 1:4; Dk and Dv 64 and 128 in every pairing, and Dv 256 (every reduction level live);
    // K 4 (and 3 once); decode steps, prefill chunks and both mixed, from a warmed state; RTFX_BAD inputs and BAD
    // states; one long sequence; a conv sum whose tie only the sticky bit breaks. The conv kernel's blocks are also
    // checked against fx_gdn_conv (later roundings would absorb some of their bits).
    CHECK((sim::gdn_equal<1, 1, 64, 64, 4>(51, 2, 3, {4, 1, 1}, 0)));
    CHECK((sim::gdn_equal<1, 2, 64, 128, 4>(52, 2, 2, {1, 3}, 0)));
    CHECK((sim::gdn_equal<2, 4, 128, 64, 4>(53, 1, 2, {2, 1}, 0)));
    CHECK((sim::gdn_equal<1, 4, 128, 128, 4>(54, 1, 1, {2}, 0)));
    CHECK((sim::gdn_equal<1, 1, 128, 256, 4>(60, 1, 1, {1, 1}, 0)));
    CHECK((sim::gdn_equal<2, 2, 64, 64, 4>(55, 4, 2, {3, 1, 2}, 1)));
    CHECK((sim::gdn_equal<1, 2, 64, 64, 4>(56, 2, 3, {2, 1}, 2)));
    CHECK((sim::gdn_equal<1, 2, 16, 24, 3>(57, 3, 0, {1, 1, 5}, 1)));
    CHECK((sim::gdn_equal<1, 1, 64, 64, 4>(58, 1, 0, {96}, 0)));
    CHECK((sim::gdn_equal<1, 1, 64, 64, 4>(59, 1, 0, {2}, 3)));
    // A BAD qkv row that is still in the history the call hands back (its mantissas must come back zero).
    CHECK((sim::gdn_equal<1, 2, 64, 64, 4>(61, 2, 1, {3}, 1)));
}

RT_TEST(the_metal_header_puts_every_preprocessor_line_at_a_line_start) {
    // The two kernel headers as rt_fx_qmv_mlx.h and rt_fx_ops_mlx.h join them.
    const std::string bad_def = "#define RTFX_BAD (-2147483647 - 1)\n";
    for (const std::string& h : {std::string(rtfx_metal_header()) + rtfxq_metal_header() + bad_def,
                                 std::string(rtfx_metal_header()) + rtfxo_metal_header() + bad_def,
                                 std::string(rtfx_metal_header()) + rtfxo_metal_header() + rtfxg_metal_header() +
                                     bad_def}) {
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
                          RTFXK_RESID(RTFX_EMIT_TEXT), RTFXK_GDN_CONV(RTFX_EMIT_TEXT), RTFXK_GDN_HEAD(RTFX_EMIT_TEXT),
                          RTFXK_GDN_OUT(RTFX_EMIT_TEXT), RTFXK_GDN_HIST(RTFX_EMIT_TEXT)}) {
        const std::string s(t);
        for (const char* word : {"float", "half", "bfloat", "double"}) CHECK(s.find(word) == std::string::npos);
    }
}

}  // namespace

RT_TEST_MAIN()

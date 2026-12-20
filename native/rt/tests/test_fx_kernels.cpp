// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The FX-1 Metal kernel bodies (rt_fx_kernels.h) run as C++ against the twin, with one host thread per Metal thread,
// threadgroup memory shared by the group's threads and real barriers (std::barrier), one threadgroup at a time, in
// the launch shapes rt_fx_qmv_mlx.h uses. It checks what the CPU node cannot: the kernels' indexing, their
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

RT_TEST(the_metal_header_puts_every_preprocessor_line_at_a_line_start) {
    const std::string h = std::string(rtfx_metal_header()) + rtfxq_metal_header();
    size_t bad = 0;
    for (size_t at = h.find("#define"); at != std::string::npos; at = h.find("#define", at + 1))
        bad += at != 0 && h[at - 1] != '\n';
    CHECK(bad == 0);
    CHECK(h.back() == '\n');
}

RT_TEST(the_kernel_text_holds_no_float_type) {
    for (const char* t : {RTFXK_FROM_BF16(RTFX_EMIT_TEXT), RTFXK_ROWS(RTFX_EMIT_TEXT), RTFXK_REQUANT(RTFX_EMIT_TEXT),
                          RTFXK_ARGMAX(RTFX_EMIT_TEXT)}) {
        const std::string s(t);
        for (const char* word : {"float", "half", "bfloat", "double"}) CHECK(s.find(word) == std::string::npos);
    }
}

}  // namespace

RT_TEST_MAIN()

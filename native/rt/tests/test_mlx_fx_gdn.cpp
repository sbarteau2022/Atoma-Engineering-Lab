// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-4 (ONE_MIND.md 3.4.5.5, FX-G and the FX
// state). No source counterpart. PROPOSED.
//
// The FX-4 MLX node (rt_fx_gdn_mlx.h) on MLX's default device against the twin (rt_fx_gdn.h's fx_gdn_step, one
// token at a time), bit for bit, over Hk:Hv ratios, Dk and Dv 64 and 128, K 4 and 3: every token's y and the state
// after decode steps (LT = 1), one prefill call and mixed chunks, from a warmed state, with RTFX_BAD inputs and BAD
// states. Then: a sequence has one set of bits alone, in a batch, in any row order and inside mx::compile; a state
// read back to the host and passed in again resumes with the same bits; and the node refuses by name what it cannot
// take. On the Linux CPU library the device is the CPU (FxGdnCpu, the twin); on the M1 it is the GPU (the Metal
// chain of rt_fx_gdn_kernels.h), where the first test is the FX-4 gate.
#include "rt_fx_gdn_mlx.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

constexpr rtfx_u32 kEps = 0x358637bdu;  // the bits of 1e-6f

uint16_t bf(double v) {
    const float f = float(v);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// One draw a statement: the order of an expression's draws is unspecified.
struct Draw {
    std::mt19937_64 g;
    std::normal_distribution<double> nd{0.0, 1.0};
    double normal() { return nd(g); }
    double uniform() { return double(g() >> 11) / 9007199254740992.0; }
};

void to_block(const std::vector<double>& x, int32_t* m, int32_t& e) {
    double mxv = 0;
    for (double v : x) mxv = std::max(mxv, std::fabs(v));
    if (mxv == 0) {
        std::fill(m, m + x.size(), 0);
        e = 0;
        return;
    }
    int e2 = 0;
    std::frexp(mxv, &e2);
    e = e2 - 30;
    for (size_t i = 0; i < x.size(); ++i) m[i] = int32_t(std::llround(std::ldexp(x[i], -e)));
}

struct Dims {
    int Hk, Hv, Dk, Dv, K;
};

// A layer at test_fx_gdn's realistic scale.
rt::FxGdnLayer make_layer(Draw& r, const Dims& d) {
    const int cd = 2 * d.Hk * d.Dk + d.Hv * d.Dv;
    std::vector<uint16_t> conv_w, norm_w;
    std::vector<uint32_t> A_log, dt_bias;
    for (int i = 0; i < cd * d.K; ++i) {
        const double v = 0.4 * r.normal();
        conv_w.push_back(bf(v));
    }
    for (int i = 0; i < d.Dv; ++i) {
        const double v = 1.0 + 0.2 * r.normal();
        norm_w.push_back(bf(v));
    }
    for (int h = 0; h < d.Hv; ++h) {
        const double A = 1.0 + 15.0 * r.uniform();
        A_log.push_back(f32_bits(float(std::log(A))));
        const double u = r.uniform();
        const double dt = std::exp(std::log(1e-3) + (std::log(1e-1) - std::log(1e-3)) * u);
        dt_bias.push_back(f32_bits(float(std::log(std::expm1(dt)))));
    }
    rt::FxGdnSpec s;
    s.key_heads = d.Hk;
    s.value_heads = d.Hv;
    s.key_dim = d.Dk;
    s.value_dim = d.Dv;
    s.conv_kernel = d.K;
    s.conv_w = conv_w.data();
    s.norm_w = norm_w.data();
    s.A_log = A_log.data();
    s.dt_bias = dt_bias.data();
    s.l2_eps = kEps;
    s.rms_eps = kEps;
    rt::FxGdnLayer L;
    const char* why = rt::fx_gdn_load(s, L);
    CHECK(why == nullptr);
    return L;
}

// Tokens of n sequences, [n][steps][...] row-major.
struct Toks {
    int n = 0, steps = 0;
    std::vector<int32_t> qkv, qkv_e, z, ze, am, ae, bm, be;
};
Toks make_toks(Draw& r, const rt::FxGdnLayer& L, int n, int steps) {
    Toks t;
    t.n = n;
    t.steps = steps;
    const size_t rows = size_t(n) * size_t(steps), cd = size_t(L.cd), vd = size_t(L.Hv) * size_t(L.Dv),
                 hv = size_t(L.Hv);
    t.qkv.resize(rows * cd);
    t.z.resize(rows * vd);
    t.am.resize(rows * hv);
    t.bm.resize(rows * hv);
    t.qkv_e.resize(rows);
    t.ze.resize(rows);
    t.ae.resize(rows);
    t.be.resize(rows);
    for (size_t row = 0; row < rows; ++row) {
        std::vector<double> x(cd), zz(vd), a(hv), b(hv);
        for (auto& v : x) {
            const double g = r.normal();
            const bool outlier = r.g() % 100 == 0;
            v = outlier ? 8.0 * g : g;
        }
        for (auto& v : zz) v = r.normal();
        for (auto& v : a) v = r.normal();
        for (auto& v : b) v = 1.5 * r.normal();
        to_block(x, &t.qkv[row * cd], t.qkv_e[row]);
        to_block(zz, &t.z[row * vd], t.ze[row]);
        to_block(a, &t.am[row * hv], t.ae[row]);
        to_block(b, &t.bm[row * hv], t.be[row]);
    }
    return t;
}

// The inputs of one call: sequences seqs (in that order), tokens [u0, u0 + lt) of each.
struct Call {
    rt::FxArr qkv, z, a, b;
};
Call call_of(const Toks& t, const rt::FxGdnLayer& L, const std::vector<int>& seqs, int u0, int lt) {
    const size_t cd = size_t(L.cd), vd = size_t(L.Hv) * size_t(L.Dv), hv = size_t(L.Hv);
    std::vector<int32_t> qkv, z, a, b, qe, zle, ae, be;
    for (int q : seqs)
        for (int u = u0; u < u0 + lt; ++u) {
            const size_t row = size_t(q) * size_t(t.steps) + size_t(u);
            qkv.insert(qkv.end(), t.qkv.begin() + std::ptrdiff_t(row * cd), t.qkv.begin() + std::ptrdiff_t((row + 1) * cd));
            z.insert(z.end(), t.z.begin() + std::ptrdiff_t(row * vd), t.z.begin() + std::ptrdiff_t((row + 1) * vd));
            a.insert(a.end(), t.am.begin() + std::ptrdiff_t(row * hv), t.am.begin() + std::ptrdiff_t((row + 1) * hv));
            b.insert(b.end(), t.bm.begin() + std::ptrdiff_t(row * hv), t.bm.begin() + std::ptrdiff_t((row + 1) * hv));
            qe.push_back(t.qkv_e[row]);
            zle.push_back(t.ze[row]);
            ae.push_back(t.ae[row]);
            be.push_back(t.be[row]);
        }
    const int n = int(seqs.size());
    auto A = [](const std::vector<int32_t>& v, mx::Shape sh) { return mx::array(v.begin(), sh, mx::int32); };
    return {{A(qkv, {n, lt, L.cd}), A(qe, {n, lt})},
            {A(z, {n, lt, L.Hv * L.Dv}), A(zle, {n, lt})},
            {A(a, {n, lt, L.Hv}), A(ae, {n, lt})},
            {A(b, {n, lt, L.Hv}), A(be, {n, lt})}};
}

// The twin's run: every sequence from its state, tokens [u0, u0 + count) one at a time. y [n][count][vd], ye.
struct TwinRun {
    std::vector<int32_t> y, ye;
};
TwinRun twin_run(const rt::FxGdnLayer& L, const Toks& t, std::vector<rt::FxGdnState>& st, int u0, int count) {
    const size_t cd = size_t(L.cd), vd = size_t(L.Hv) * size_t(L.Dv), hv = size_t(L.Hv);
    TwinRun out;
    out.y.resize(size_t(t.n) * size_t(count) * vd);
    out.ye.resize(size_t(t.n) * size_t(count));
    for (int q = 0; q < t.n; ++q)
        for (int u = 0; u < count; ++u) {
            const size_t row = size_t(q) * size_t(t.steps) + size_t(u0 + u), o = size_t(q) * size_t(count) + size_t(u);
            const char* why = rt::fx_gdn_step(L, st[size_t(q)], &t.qkv[row * cd], t.qkv_e[row], &t.z[row * vd],
                                              t.ze[row], &t.am[row * hv], t.ae[row], &t.bm[row * hv], t.be[row],
                                              &out.y[o * vd], &out.ye[o]);
            CHECK(why == nullptr);
        }
    return out;
}

bool state_equal(const rt::FxGdnLayer& L, const rt::FxGdnMlxState& st, const std::vector<rt::FxGdnState>& want) {
    bool ok = true;
    for (size_t q = 0; q < want.size(); ++q) {
        const rt::FxGdnState got = rt::fx_gdn_state_host(L, st, int(q));
        ok = ok && got.conv_m == want[q].conv_m && got.conv_e == want[q].conv_e && got.S == want[q].S &&
             got.S_e == want[q].S_e;
    }
    return ok;
}

// The node over the given chunks of the tokens after `warm`, all sequences in order; y [n][total][vd], ye.
struct NodeRun {
    std::vector<int32_t> y, ye;
    rt::FxGdnMlxState st;
};
NodeRun node_run(const rt::FxGdnMlxLayer& g, const Toks& t, rt::FxGdnMlxState st, int warm,
                 const std::vector<int>& chunks) {
    const rt::FxGdnLayer& L = *g.L;
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    int total = 0;
    for (int c : chunks) total += c;
    std::vector<int32_t> oy(size_t(t.n) * size_t(total) * vd), oye(size_t(t.n) * size_t(total));
    std::vector<int> seqs;
    for (int q = 0; q < t.n; ++q) seqs.push_back(q);
    int u0 = 0;
    for (int lt : chunks) {
        const Call c = call_of(t, L, seqs, warm + u0, lt);
        const rt::FxGdnMlxOut r = rt::fx_gdn(g, c.qkv, c.z, c.a, c.b, st, stream());
        mx::eval({r.y.m, r.y.e, r.state.conv_m, r.state.conv_e, r.state.S, r.state.S_e});
        const std::vector<int32_t> ym = host<int32_t>(r.y.m), ye = host<int32_t>(r.y.e);
        for (int q = 0; q < t.n; ++q)
            for (int u = 0; u < lt; ++u) {
                const size_t src = size_t(q) * size_t(lt) + size_t(u), dst = size_t(q) * size_t(total) + size_t(u0 + u);
                std::copy(ym.begin() + std::ptrdiff_t(src * vd), ym.begin() + std::ptrdiff_t((src + 1) * vd),
                          oy.begin() + std::ptrdiff_t(dst * vd));
                oye[dst] = ye[src];
            }
        st = r.state;
        u0 += lt;
    }
    return {oy, oye, st};
}

std::vector<const rt::FxGdnState*> ptrs(const std::vector<rt::FxGdnState>& v) {
    std::vector<const rt::FxGdnState*> p;
    for (const auto& s : v) p.push_back(&s);
    return p;
}

const Dims kDims[] = {{1, 1, 64, 64, 4}, {1, 2, 64, 128, 4}, {2, 4, 128, 64, 4},
                      {1, 4, 128, 128, 4}, {2, 2, 64, 64, 4}, {1, 2, 16, 24, 3}};

RT_TEST(device_equals_the_twin_over_decode_prefill_and_chunks) {
    std::printf("  device: %s\n", mx::default_device() == mx::Device::gpu ? "gpu (GPU kernel chain)" : "cpu (twin node)");
    size_t cases = 0, outs = 0, bads = 0;
    uint64_t seed = 700;
    for (const Dims& d : kDims)
        for (int bad = 0; bad < 3; ++bad) {
            if (bad != 0 && d.Dk > 64) continue;  // the BAD rules on the small shapes; every shape clean
            Draw r{std::mt19937_64(seed++)};
            const rt::FxGdnLayer L = make_layer(r, d);
            const rt::FxGdnMlxLayer g = rt::fx_gdn_mlx_layer(L);
            const int n = 4, warm = 2, total = 6;
            Toks t = make_toks(r, L, n, warm + total);
            if (bad == 1) {  // RTFX_BAD inputs: z (that token only), qkv, a and b (the state, for good)
                t.ze[size_t(0) * t.steps + warm + 1] = RTFX_BAD;
                t.qkv_e[size_t(1) * t.steps + warm + 2] = RTFX_BAD;
                t.ae[size_t(2) * t.steps + warm + 4] = RTFX_BAD;
                t.be[size_t(3) * t.steps + warm + 0] = RTFX_BAD;
            }
            std::vector<rt::FxGdnState> tw(static_cast<size_t>(n));
            for (auto& s : tw) rt::fx_gdn_state_init(L, s);
            twin_run(L, t, tw, 0, warm);
            if (bad == 2) {  // BAD states: one head's exponent, one history row
                tw[0].S_e[size_t(L.Hv - 1)] = RTFX_BAD;
                tw[2].conv_e[0] = RTFX_BAD;
            }
            const rt::FxGdnMlxState st0 = rt::fx_gdn_mlx_state(L, ptrs(tw));
            const TwinRun want = twin_run(L, t, tw, warm, total);
            for (const std::vector<int>& chunks :
                 {std::vector<int>{1, 1, 1, 1, 1, 1}, std::vector<int>{6}, std::vector<int>{2, 3, 1}}) {
                const NodeRun got = node_run(g, t, st0, warm, chunks);
                const bool same = got.y == want.y && got.ye == want.ye && state_equal(L, got.st, tw);
                if (!same) {
                    std::string ch;
                    for (int c : chunks) ch += (ch.empty() ? "" : "+") + std::to_string(c);
                    std::printf("  Hk %d Hv %d Dk %d Dv %d K %d bad %d chunks %s: DIFFER (y %d, ye %d)\n", d.Hk, d.Hv,
                                d.Dk, d.Dv, d.K, bad, ch.c_str(), int(got.y != want.y), int(got.ye != want.ye));
                }
                CHECK(same);
                ++cases;
                outs += got.y.size();
            }
            size_t nb = 0;
            for (int32_t e : want.ye) nb += e == RTFX_BAD;
            if (bad != 0) CHECK(nb > 0);
            if (bad == 0) CHECK(nb == 0);
            bads += nb;
        }
    std::printf("  %zu runs (a layer case under one chunking), %zu output elements (%zu BAD token outputs), all equal\n",
                cases, outs, bads);
}

// Packet GDN-REPLAY (ONE_MIND 3.4.5.6): a verify pass of M tokens in one call keeps no state but the last; the
// accepted rows' state is a second call over tokens 0..a from the state before the pass. For every a, that replay's
// state equals the state the one-token chain has after token a, and the pass's y equal the chain's: the call steps
// its tokens in order, so a prefix of a pass is the pass of that prefix.
RT_TEST(a_replay_of_the_accepted_rows_gives_the_state_the_chain_had_there) {
    size_t replays = 0;
    uint64_t seed = 900;
    for (const Dims& d : kDims) {
        Draw r{std::mt19937_64(seed++)};
        const rt::FxGdnLayer L = make_layer(r, d);
        const rt::FxGdnMlxLayer g = rt::fx_gdn_mlx_layer(L);
        const int n = 2, warm = 2;
        for (int M : {2, 4, 8, 16}) {
            Toks t = make_toks(r, L, n, warm + M);
            std::vector<rt::FxGdnState> tw(static_cast<size_t>(n));
            for (auto& s : tw) rt::fx_gdn_state_init(L, s);
            twin_run(L, t, tw, 0, warm);
            const rt::FxGdnMlxState st0 = rt::fx_gdn_mlx_state(L, ptrs(tw));
            const std::vector<rt::FxGdnState> before = tw;
            std::vector<std::vector<rt::FxGdnState>> chain;  // chain[a]: the twin's states after token a
            TwinRun want;
            for (int a = 0; a < M; ++a) {
                const TwinRun one = twin_run(L, t, tw, warm + a, 1);
                want.y.insert(want.y.end(), one.y.begin(), one.y.end());
                want.ye.insert(want.ye.end(), one.ye.begin(), one.ye.end());
                chain.push_back(tw);
            }
            const NodeRun pass = node_run(g, t, st0, warm, {M});
            // want is token-major over sequences; the node run is sequence-major. Compare per sequence and token.
            const size_t vd = size_t(L.Hv) * size_t(L.Dv);
            bool y_same = true;
            for (int q = 0; q < n; ++q)
                for (int a = 0; a < M; ++a) {
                    const size_t w = (size_t(a) * size_t(n) + size_t(q)), gpos = size_t(q) * size_t(M) + size_t(a);
                    y_same = y_same && want.ye[w] == pass.ye[gpos] &&
                             std::equal(want.y.begin() + std::ptrdiff_t(w * vd), want.y.begin() + std::ptrdiff_t((w + 1) * vd),
                                        pass.y.begin() + std::ptrdiff_t(gpos * vd));
                }
            CHECK(y_same);
            for (int a = 0; a < M; ++a) {
                const NodeRun rep = node_run(g, t, st0, warm, {a + 1});
                const bool same = state_equal(L, rep.st, chain[size_t(a)]);
                if (!same)
                    std::printf("  Hk %d Hv %d Dk %d Dv %d K %d M %d accepted %d: replay state DIFFERS\n", d.Hk, d.Hv,
                                d.Dk, d.Dv, d.K, M, a);
                CHECK(same);
                ++replays;
            }
            CHECK(state_equal(L, st0, before));  // the pass and the replays left the state before the pass alone
        }
    }
    std::printf("  %zu replays (layer case, width, accepted row), every state equal to the chain's\n", replays);
}

RT_TEST(a_sequence_has_one_set_of_bits_alone_batched_reordered_and_compiled) {
    Draw r{std::mt19937_64(801)};
    const Dims d{2, 4, 64, 64, 4};
    const rt::FxGdnLayer L = make_layer(r, d);
    const rt::FxGdnMlxLayer g = rt::fx_gdn_mlx_layer(L);
    const int n = 5, warm = 3, lt = 3;
    const Toks t = make_toks(r, L, n, warm + lt);
    std::vector<rt::FxGdnState> tw(static_cast<size_t>(n));
    for (auto& s : tw) rt::fx_gdn_state_init(L, s);
    twin_run(L, t, tw, 0, warm);
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    std::vector<int> all = {0, 1, 2, 3, 4};
    const rt::FxGdnMlxState st_all = rt::fx_gdn_mlx_state(L, ptrs(tw));
    const Call c_all = call_of(t, L, all, warm, lt);
    const rt::FxGdnMlxOut base = rt::fx_gdn(g, c_all.qkv, c_all.z, c_all.a, c_all.b, st_all, stream());
    const std::vector<int32_t> by = host<int32_t>(base.y.m), bye = host<int32_t>(base.y.e);
    // Alone and in a reversed, rotated order.
    for (const std::vector<int>& order : {std::vector<int>{3}, std::vector<int>{4, 3, 2, 1, 0}, std::vector<int>{2, 0, 4, 1}}) {
        std::vector<const rt::FxGdnState*> sp;
        for (int q : order) sp.push_back(&tw[size_t(q)]);
        const Call c = call_of(t, L, order, warm, lt);
        const rt::FxGdnMlxOut o = rt::fx_gdn(g, c.qkv, c.z, c.a, c.b, rt::fx_gdn_mlx_state(L, sp), stream());
        const std::vector<int32_t> oy = host<int32_t>(o.y.m), oye = host<int32_t>(o.y.e);
        bool same = true;
        for (size_t k = 0; k < order.size(); ++k) {
            const size_t q = size_t(order[k]);
            same = same && std::equal(oy.begin() + std::ptrdiff_t(k * lt * vd), oy.begin() + std::ptrdiff_t((k + 1) * lt * vd),
                                      by.begin() + std::ptrdiff_t(q * lt * vd));
            same = same && std::equal(oye.begin() + std::ptrdiff_t(k * lt), oye.begin() + std::ptrdiff_t((k + 1) * lt),
                                      bye.begin() + std::ptrdiff_t(q * lt));
            const rt::FxGdnState a = rt::fx_gdn_state_host(L, o.state, int(k)), b = rt::fx_gdn_state_host(L, base.state, int(q));
            same = same && a.S == b.S && a.S_e == b.S_e && a.conv_m == b.conv_m && a.conv_e == b.conv_e;
        }
        CHECK(same);
    }
    // Compiled.
    auto f = mx::compile([&g](const std::vector<mx::array>& in) {
        const rt::FxGdnMlxOut o = rt::fx_gdn(g, {in[0], in[1]}, {in[2], in[3]}, {in[4], in[5]}, {in[6], in[7]},
                                             {in[8], in[9], in[10], in[11]}, stream());
        return std::vector<mx::array>{o.y.m, o.y.e, o.state.conv_m, o.state.conv_e, o.state.S, o.state.S_e};
    });
    const auto cmp = f({c_all.qkv.m, c_all.qkv.e, c_all.z.m, c_all.z.e, c_all.a.m, c_all.a.e, c_all.b.m, c_all.b.e,
                        st_all.conv_m, st_all.conv_e, st_all.S, st_all.S_e});
    const std::vector<mx::array> ref = {base.y.m, base.y.e, base.state.conv_m, base.state.conv_e, base.state.S,
                                        base.state.S_e};
    for (size_t i = 0; i < ref.size(); ++i) CHECK(mx::array_equal(cmp[i], ref[i]).item<bool>());
}

RT_TEST(a_state_read_back_and_passed_in_again_resumes_with_the_same_bits) {
    Draw r{std::mt19937_64(802)};
    const Dims d{1, 2, 128, 64, 4};
    const rt::FxGdnLayer L = make_layer(r, d);
    const rt::FxGdnMlxLayer g = rt::fx_gdn_mlx_layer(L);
    const int n = 2, total = 9;
    const Toks t = make_toks(r, L, n, total);
    const NodeRun whole = node_run(g, t, rt::fx_gdn_mlx_state_zero(L, n), 0, {total});
    // Four tokens, a snapshot to the host (copied twin states), then five more from the snapshot.
    const NodeRun first = node_run(g, t, rt::fx_gdn_mlx_state_zero(L, n), 0, {1, 3});
    std::vector<rt::FxGdnState> snap;
    for (int q = 0; q < n; ++q) snap.push_back(rt::fx_gdn_state_host(L, first.st, q));
    const std::vector<rt::FxGdnState> copy = snap;
    const NodeRun rest = node_run(g, t, rt::fx_gdn_mlx_state(L, ptrs(copy)), 4, {5});
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    bool same = true;
    for (int q = 0; q < n; ++q) {
        same = same && std::equal(first.y.begin() + std::ptrdiff_t(size_t(q) * 4 * vd),
                                  first.y.begin() + std::ptrdiff_t(size_t(q + 1) * 4 * vd),
                                  whole.y.begin() + std::ptrdiff_t(size_t(q) * total * vd));
        same = same && std::equal(rest.y.begin() + std::ptrdiff_t(size_t(q) * 5 * vd),
                                  rest.y.begin() + std::ptrdiff_t(size_t(q + 1) * 5 * vd),
                                  whole.y.begin() + std::ptrdiff_t((size_t(q) * total + 4) * vd));
        same = same && rest.ye[size_t(q) * 5 + 4] == whole.ye[size_t(q) * total + 8];
        const rt::FxGdnState a = rt::fx_gdn_state_host(L, rest.st, q), b = rt::fx_gdn_state_host(L, whole.st, q);
        same = same && a.S == b.S && a.S_e == b.S_e && a.conv_m == b.conv_m && a.conv_e == b.conv_e;
    }
    CHECK(same);
    // The twin from a fresh state agrees with the whole run.
    std::vector<rt::FxGdnState> tw(static_cast<size_t>(n));
    for (auto& s : tw) rt::fx_gdn_state_init(L, s);
    const TwinRun want = twin_run(L, t, tw, 0, total);
    CHECK(want.y == whole.y && want.ye == whole.ye && state_equal(L, whole.st, tw));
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
    Draw r{std::mt19937_64(803)};
    const rt::FxGdnLayer L = make_layer(r, {1, 2, 16, 8, 4});
    const rt::FxGdnMlxLayer g = rt::fx_gdn_mlx_layer(L);
    const int n = 2, lt = 3, cd = L.cd, vd = L.Hv * L.Dv;
    const rt::FxArr qkv{mx::zeros({n, lt, cd}, mx::int32), mx::zeros({n, lt}, mx::int32)};
    const rt::FxArr z{mx::zeros({n, lt, vd}, mx::int32), mx::zeros({n, lt}, mx::int32)};
    const rt::FxArr ab{mx::zeros({n, lt, L.Hv}, mx::int32), mx::zeros({n, lt}, mx::int32)};
    const rt::FxGdnMlxState st = rt::fx_gdn_mlx_state_zero(L, n);
    auto run = [&](const rt::FxGdnMlxLayer& gg, const rt::FxArr& q, const rt::FxArr& zz, const rt::FxArr& a,
                   const rt::FxArr& b, const rt::FxGdnMlxState& s) {
        const rt::FxGdnMlxOut o = rt::fx_gdn(gg, q, zz, a, b, s, stream());
        mx::eval({o.y.m, o.state.S});
    };
    // The layer: not loaded, a head dim above the kernels' maximum.
    CHECK(throws([&] { run(rt::FxGdnMlxLayer{}, qkv, z, ab, ab, st); }));
    rt::FxGdnLayer big = make_layer(r, {1, 1, 16, 8, 4});
    big.Dk = 512;
    CHECK(throws([&] { rt::fx_gdn_mlx_layer(big); }));
    big = make_layer(r, {1, 1, 288, 8, 4});
    CHECK(throws([&] { rt::fx_gdn_mlx_layer(big); }));
    // The inputs: rank, n or LT zero, dtype, widths, exponents.
    CHECK(throws([&] { run(g, {mx::zeros({n, cd}, mx::int32), mx::zeros({n}, mx::int32)}, z, ab, ab, st); }));
    CHECK(throws([&] { run(g, {mx::zeros({n, 0, cd}, mx::int32), mx::zeros({n, 0}, mx::int32)}, z, ab, ab, st); }));
    CHECK(throws([&] { run(g, {mx::zeros({n, lt, cd}, mx::int64), qkv.e}, z, ab, ab, st); }));
    CHECK(throws([&] { run(g, {mx::zeros({n, lt, cd - 1}, mx::int32), qkv.e}, z, ab, ab, st); }));
    CHECK(throws([&] { run(g, {qkv.m, mx::zeros({n}, mx::int32)}, z, ab, ab, st); }));
    CHECK(throws([&] { run(g, qkv, {mx::zeros({n, lt, vd + 1}, mx::int32), z.e}, ab, ab, st); }));
    CHECK(throws([&] { run(g, qkv, z, {mx::zeros({n, lt, L.Hv}, mx::int32), mx::zeros({n, lt}, mx::uint32)}, ab, st); }));
    CHECK(throws([&] { run(g, qkv, z, ab, {mx::zeros({n, 1, L.Hv}, mx::int32), mx::zeros({n, 1}, mx::int32)}, st); }));
    // The state: sequence count, dtypes, shapes.
    CHECK(throws([&] { run(g, qkv, z, ab, ab, rt::fx_gdn_mlx_state_zero(L, n + 1)); }));
    CHECK(throws([&] {
        run(g, qkv, z, ab, ab, {st.conv_m, st.conv_e, mx::zeros({n, L.Hv, L.Dv, L.Dk}, mx::int32), st.S_e});
    }));
    CHECK(throws([&] {
        run(g, qkv, z, ab, ab, {mx::zeros({n, L.K, cd}, mx::int32), st.conv_e, st.S, st.S_e});
    }));
    CHECK(throws([&] {
        run(g, qkv, z, ab, ab, {st.conv_m, st.conv_e, mx::zeros({n, L.Hv, L.Dk, L.Dv + 1}, mx::int64), st.S_e});
    }));
    CHECK(throws([&] { run(g, qkv, z, ab, ab, {st.conv_m, st.conv_e, st.S, mx::zeros({n, L.Hv + 1}, mx::int32)}); }));
    CHECK(throws([&] { rt::fx_gdn_mlx_state(L, {}); }));
    rt::FxGdnState wrong;
    CHECK(throws([&] { rt::fx_gdn_mlx_state(L, {&wrong}); }));
    CHECK(throws([&] { rt::fx_gdn_state_host(L, st, n); }));
    // What it takes, it takes.
    CHECK(!throws([&] { run(g, qkv, z, ab, ab, st); }));
}

}  // namespace

RT_TEST_MAIN()

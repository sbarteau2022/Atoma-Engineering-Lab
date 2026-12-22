// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-4 (ONE_MIND.md 3.4.5.5, FX-G, and
// preregistration PR-FX-1 hypothesis H-FX-3). No source counterpart. PROPOSED.
//
// The FX-4 twin (rt_fx_gdn.h) against definitions and long double: the parts of float32 and bf16; the two-term
// rounded sum against an exact 256-bit reference, ties and far spreads included; exp (the load-time A), log2(1 + p)
// and the decay g against long double with their stated bounds; the conv + SiLU, the q/k norms with q's readout
// scale, the head's delta, state words and readout, and the gated output, each against long double within its
// stated bound; the state top-bit rule; H-FX-3, the drift of the FX state against a long double recurrence of the
// whole layer by position to 4,096 tokens; the same bits in any batch row order and token chunking; BAD
// propagation; the named refusals; no float type in the shared text; one digest over fixed integer cases, equal to
// fx_digests.txt's gdn_cases line under every compiler.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "rt_fx_gdn.h"
#include "tests/rt_dd.h"
#include "tests/rt_test.h"

namespace {

typedef unsigned __int128 u128;
typedef __int128 i128;
typedef long double ld;

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return double(next() >> 11) / 9007199254740992.0; }
    double normal() {
        const double u1 = (double(next() >> 11) + 0.5) / 9007199254740992.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    int64_t signed_bits(int bits) {  // uniform magnitude below 2^bits, random sign
        const uint64_t mag = next() & ((uint64_t(1) << bits) - 1);
        const uint64_t sgn = next() & 1;
        return sgn ? -int64_t(mag) : int64_t(mag);
    }
};

i128 to_i(rtfx_u128 a) { return i128((u128(a.hi) << 64) | a.lo); }
rtfx_u128 from_i(i128 a) { return rtfx_mk(uint64_t(u128(a) >> 64), uint64_t(u128(a))); }

uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint16_t bf(double v) {
    const float f = float(v);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
ld bf_val(uint16_t b) {
    if (((b >> 7) & 0xff) == 0) return 0.0L;
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return ld(f);
}
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
ld f32_val(uint32_t b) {
    if (((b >> 23) & 0xff) == 0) return 0.0L;
    float f;
    std::memcpy(&f, &b, 4);
    return ld(f);
}

// ---- An exact signed 256-bit integer, for the reference of rtfx_add2_round. ----
struct I256 {
    u128 hi, lo;  // two's complement
};
I256 i256(i128 v) { return I256{v < 0 ? ~u128(0) : u128(0), u128(v)}; }
I256 shl(I256 a, int s) {
    if (s == 0) return a;
    if (s >= 128) return I256{a.lo << (s - 128), 0};
    return I256{(a.hi << s) | (a.lo >> (128 - s)), a.lo << s};
}
I256 add(I256 a, I256 b) {
    const u128 lo = a.lo + b.lo;
    return I256{a.hi + b.hi + (lo < a.lo ? 1 : 0), lo};
}
bool neg(I256 a) { return (a.hi >> 127) != 0; }
I256 negate(I256 a) { return add(I256{~a.hi, ~a.lo}, I256{0, 1}); }
bool bit(I256 a, int i) { return i >= 128 ? ((a.hi >> (i - 128)) & 1) != 0 : ((a.lo >> i) & 1) != 0; }
bool any_below(I256 a, int i) {  // any bit below position i
    if (i <= 0) return false;
    if (i >= 128) return a.lo != 0 || (i > 128 && (a.hi << (256 - i)) != 0);
    return (a.lo << (128 - i)) != 0;
}
I256 shr(I256 a, int s) {
    if (s == 0) return a;
    if (s >= 128) return I256{0, a.hi >> (s - 128)};
    return I256{a.hi >> s, (a.lo >> s) | (a.hi << (128 - s))};
}
// round(V / 2^s), ties to even (symmetric), V exact; the result must fit 127 bits.
i128 rne256(I256 V, int s) {
    if (s >= 256) return 0;  // |V| < 2^255 <= 2^(s-1)
    const bool n = neg(V);
    const I256 A = n ? negate(V) : V;
    I256 q = s > 0 ? shr(A, s) : A;
    if (s > 0 && bit(A, s - 1) && (any_below(A, s - 1) || (q.lo & 1))) q = add(q, I256{0, 1});
    const i128 r = i128(q.lo);
    return n ? -r : r;
}
int top_i(i128 v, int e) {
    if (v == 0) return -1000000;
    const u128 a = v < 0 ? u128(-v) : u128(v);
    int b = 127;
    while (((a >> b) & 1) == 0) --b;
    return b + e;
}
const i128 kSkip = i128(1) << 126;
// The exact round((a 2^ea + b 2^eb) / 2^y); kSkip when the case is outside what this reference covers.
i128 add2_ref(i128 a, int ea, i128 b, int eb, int y) {
    if (a == 0 && b == 0) return 0;
    const int lo = std::min(std::min(ea, eb), y);
    if (std::max(ea, eb) - lo <= 125) {
        const I256 V = add(shl(i256(a), ea - lo), shl(i256(b), eb - lo));
        return rne256(V, y - lo);
    }
    // Far spread: the finer term acts only by its sign when it lies below half a unit of the grid m = min(ec, y - 2).
    const bool a_coarse = (b == 0) || (a != 0 && ea > eb);
    const i128 c = a_coarse ? a : b, f = a_coarse ? b : a;
    const int ec = a_coarse ? ea : eb, ef = a_coarse ? eb : ea;
    const int m = std::min(ec, y - 2);
    if (f != 0 && top_i(f, ef) > m - 2) return kSkip;
    const I256 C = shl(i256(c), ec - m);
    I256 V = shl(C, 1);
    if (f > 0) V = add(V, I256{0, 1});
    if (f < 0) V = add(V, negate(I256{0, 1}));
    return rne256(V, y - m + 1);
}

// ---- A layer as a long double reference, and the FX inputs as values. ----
ld fx_val(int64_t m, int e) { return std::ldexp(ld(m), e); }
ld silu(ld x) { return x / (1.0L + std::exp(-x)); }
ld sigm(ld x) { return 1.0L / (1.0L + std::exp(-x)); }
ld softplus(ld z) { return z > 0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z)); }

struct Weights {
    int Hk, Hv, Dk, Dv, K;
    std::vector<uint16_t> conv_w, norm_w;
    std::vector<uint32_t> A_log, dt_bias;
    uint32_t l2_eps, rms_eps;
    rt::FxGdnSpec spec() const {
        rt::FxGdnSpec s;
        s.key_heads = Hk;
        s.value_heads = Hv;
        s.key_dim = Dk;
        s.value_dim = Dv;
        s.conv_kernel = K;
        s.conv_w = conv_w.data();
        s.norm_w = norm_w.data();
        s.A_log = A_log.data();
        s.dt_bias = dt_bias.data();
        s.l2_eps = l2_eps;
        s.rms_eps = rms_eps;
        return s;
    }
    int cd() const { return 2 * Hk * Dk + Hv * Dv; }
};

// Realistic-scale weights (stated in the H-FX-3 report): conv taps N(0, 0.4^2) as bf16, norm weight 1 + N(0, 0.2^2),
// A = exp(A_log) uniform in [1, 16] (the Mamba-2 / Qwen3-Next initialisation), dt_bias = softplus^-1(dt) with dt
// log-uniform in [1e-3, 1e-1]; eps 1e-6.
Weights realistic(Rng& r, int Hk, int Hv, int Dk, int Dv, int K) {
    Weights w{Hk, Hv, Dk, Dv, K, {}, {}, {}, {}, f32_bits(1e-6f), f32_bits(1e-6f)};
    for (int i = 0; i < w.cd() * K; ++i) w.conv_w.push_back(bf(0.4 * r.normal()));
    for (int i = 0; i < Dv; ++i) w.norm_w.push_back(bf(1.0 + 0.2 * r.normal()));
    for (int h = 0; h < Hv; ++h) {
        const double A = 1.0 + 15.0 * r.uniform();
        w.A_log.push_back(f32_bits(float(std::log(A))));
        const double dt = std::exp(std::log(1e-3) + (std::log(1e-1) - std::log(1e-3)) * r.uniform());
        w.dt_bias.push_back(f32_bits(float(std::log(std::expm1(dt)))));
    }
    return w;
}

// An int32 block vector (top bit 29) of the given values.
void to_block(const std::vector<double>& x, std::vector<int32_t>& m, int32_t& e) {
    double mx = 0;
    for (double v : x) mx = std::max(mx, std::fabs(v));
    m.assign(x.size(), 0);
    if (mx == 0) {
        e = 0;
        return;
    }
    int e2 = 0;
    std::frexp(mx, &e2);  // mx < 2^e2
    e = e2 - 30;
    for (size_t i = 0; i < x.size(); ++i) m[i] = int32_t(std::llround(std::ldexp(x[i], -e)));
}

struct Token {
    std::vector<int32_t> qkv, z, a, b;
    int32_t qkv_e, z_e, a_e, b_e;
};
// Realistic-scale projections: qkv N(0,1) with 1 in 100 entries x 8 (outlier channels), z N(0,1), a N(0,1),
// b N(0, 1.5^2).
Token realistic_token(Rng& r, const Weights& w) {
    Token t;
    std::vector<double> x(static_cast<size_t>(w.cd()));
    for (auto& v : x) {
        const double n = r.normal();
        const bool outlier = (r.next() % 100) == 0;
        v = outlier ? 8.0 * n : n;
    }
    to_block(x, t.qkv, t.qkv_e);
    std::vector<double> z(size_t(w.Hv) * size_t(w.Dv)), a(static_cast<size_t>(w.Hv)), b(static_cast<size_t>(w.Hv));
    for (auto& v : z) v = r.normal();
    for (auto& v : a) v = r.normal();
    for (auto& v : b) v = 1.5 * r.normal();
    to_block(z, t.z, t.z_e);
    to_block(a, t.a, t.a_e);
    to_block(b, t.b, t.b_e);
    return t;
}

// The float layer in long double, on the FX inputs' exact values. State [Hv][Dv][Dk].
struct RefLayer {
    const Weights& w;
    std::vector<ld> conv;  // [(K-1)][cd]
    std::vector<ld> S;
    explicit RefLayer(const Weights& w_)
        : w(w_),
          conv(size_t(w_.K - 1) * size_t(w_.cd()), 0.0L),
          S(size_t(w_.Hv) * size_t(w_.Dv) * size_t(w_.Dk), 0.0L) {}
    std::vector<ld> step(const Token& t) {
        const int cd = w.cd(), K = w.K, Hk = w.Hk, Hv = w.Hv, Dk = w.Dk, Dv = w.Dv, kd = Hk * Dk;
        std::vector<ld> c(static_cast<size_t>(cd));
        for (int ch = 0; ch < cd; ++ch) {
            ld s = 0;
            for (int j = 0; j < K; ++j) {
                const ld x = j < K - 1 ? conv[size_t(j) * size_t(cd) + size_t(ch)] : fx_val(t.qkv[size_t(ch)], t.qkv_e);
                s += bf_val(w.conv_w[size_t(ch) * size_t(K) + size_t(j)]) * x;
            }
            c[size_t(ch)] = silu(s);
        }
        for (int j = 0; j + 1 < K - 1; ++j)
            for (int ch = 0; ch < cd; ++ch)
                conv[size_t(j) * size_t(cd) + size_t(ch)] = conv[size_t(j + 1) * size_t(cd) + size_t(ch)];
        for (int ch = 0; ch < cd; ++ch)
            conv[size_t(K - 2) * size_t(cd) + size_t(ch)] = fx_val(t.qkv[size_t(ch)], t.qkv_e);
        const ld l2 = f32_val(w.l2_eps), rms = f32_val(w.rms_eps);
        std::vector<ld> q(c.begin(), c.begin() + kd), k(c.begin() + kd, c.begin() + 2 * kd),
            v(c.begin() + 2 * kd, c.end());
        for (int h = 0; h < Hk; ++h) {
            ld sq = 0, sk = 0;
            for (int j = 0; j < Dk; ++j) {
                sq += q[size_t(h * Dk + j)] * q[size_t(h * Dk + j)];
                sk += k[size_t(h * Dk + j)] * k[size_t(h * Dk + j)];
            }
            const ld fq = 1.0L / (std::sqrt(sq + l2) * std::sqrt(ld(Dk))), fk = 1.0L / std::sqrt(sk + l2);
            for (int j = 0; j < Dk; ++j) {
                q[size_t(h * Dk + j)] *= fq;
                k[size_t(h * Dk + j)] *= fk;
            }
        }
        std::vector<ld> y(size_t(Hv) * size_t(Dv));
        const int rep = Hv / Hk;
        for (int h = 0; h < Hv; ++h) {
            const ld A = std::exp(f32_val(w.A_log[size_t(h)]));
            const ld g = std::exp(-A * softplus(fx_val(t.a[size_t(h)], t.a_e) + f32_val(w.dt_bias[size_t(h)])));
            const ld beta = sigm(fx_val(t.b[size_t(h)], t.b_e));
            ld* Sh = &S[size_t(h) * size_t(Dv) * size_t(Dk)];
            const ld* kh = &k[size_t(h / rep) * size_t(Dk)];
            const ld* qh = &q[size_t(h / rep) * size_t(Dk)];
            std::vector<ld> o(static_cast<size_t>(Dv));
            for (int i = 0; i < Dv; ++i) {
                ld r = 0;
                for (int j = 0; j < Dk; ++j) {
                    Sh[i * Dk + j] *= g;
                    r += Sh[i * Dk + j] * kh[j];
                }
                const ld d = beta * (v[size_t(h * Dv + i)] - r);
                ld s = 0;
                for (int j = 0; j < Dk; ++j) {
                    Sh[i * Dk + j] += kh[j] * d;
                    s += Sh[i * Dk + j] * qh[j];
                }
                o[size_t(i)] = s;
            }
            ld ms = 0;
            for (int i = 0; i < Dv; ++i) ms += o[size_t(i)] * o[size_t(i)];
            const ld inv = 1.0L / std::sqrt(ms / Dv + rms);
            for (int i = 0; i < Dv; ++i) {
                const ld z = fx_val(t.z[size_t(h * Dv + i)], t.z_e);
                y[size_t(h * Dv + i)] = silu(z) * o[size_t(i)] * inv * bf_val(w.norm_w[size_t(i)]);
            }
        }
        return y;
    }
};

// ---------------------------------------------------------------------------------------------------------------

RT_TEST(the_float32_and_bf16_parts_are_exact) {
    Rng r{1};
    for (int i = 0; i < 200000; ++i) {
        const uint32_t b = uint32_t(r.next());
        if (((b >> 23) & 0xff) == 0xff) continue;
        CHECK(std::ldexp(ld(rtfx_f32_sig(b)), rtfx_f32_exp(b)) == f32_val(b));
        const uint16_t h = uint16_t(r.next());
        if (((h >> 7) & 0xff) == 0xff) continue;
        CHECK(std::ldexp(ld(rtfx_bf16_sig(h)), rtfx_bf16_exp(h)) == bf_val(h));
    }
}

RT_TEST(the_two_term_sum_is_one_rounding_of_the_exact_sum) {
    Rng r{3};
    int far = 0, truncated = 0, skipped = 0, done = 0;
    for (int i = 0; i < 400000; ++i) {
        const int ba = int(r.next() % 126), bb = int(r.next() % 126);
        i128 a = i128(r.next()) << 64;
        a |= i128(r.next());
        i128 b = i128(r.next()) << 64;
        b |= i128(r.next());
        a = ba == 0 ? 0 : i128(u128(a) >> (128 - ba));
        b = bb == 0 ? 0 : i128(u128(b) >> (128 - bb));
        if (r.next() & 1) a = -a;
        if (r.next() & 1) b = -b;
        const int ea = int(r.next() % 400) - 200;
        const int mode = int(r.next() % 4);
        const int spread = mode == 0 ? 126 + int(r.next() % 300) : int(r.next() % 140);
        const int eb = (r.next() & 1) ? ea - spread : ea + spread;
        const int tmax = std::max(top_i(a, ea), top_i(b, eb));
        if (tmax == -1000000) continue;
        const int y = tmax - 120 + int(r.next() % 180);  // the domain: y >= tmax - 120
        const i128 want = add2_ref(a, ea, b, eb, y);
        if (want == kSkip) {
            ++skipped;
            continue;
        }
        const i128 got = to_i(rtfx_add2_round(from_i(a), ea, from_i(b), eb, y));
        const int W = tmax - 124;
        truncated += (a != 0 && ea < W) || (b != 0 && eb < W);
        far += spread > 125;
        ++done;
        if (got != want) {
            std::printf("  a=%.6Lg ea=%d b=%.6Lg eb=%d y=%d: wrong\n", ld(a), ea, ld(b), eb, y);
            CHECK(false);
            break;
        }
    }
    std::printf("  %d cases equal the exact reference (%d with a truncated term, %d far spreads; %d outside it)\n",
                done, truncated, far, skipped);
    CHECK(done > 300000 && truncated > 50000 && far > 20000);
    // Ties by hand, y = 0: 2.5 -> 2, 3.5 -> 4, 2.5 + 2^-300 -> 3, 2.5 - 2^-300 -> 2, -2.5 -> -2, -2.5 - tiny -> -3.
    auto r0 = [](i128 a, int ea, i128 b, int eb) { return to_i(rtfx_add2_round(from_i(a), ea, from_i(b), eb, 0)); };
    CHECK(r0(5, -1, 0, -9) == 2 && r0(7, -1, 0, -9) == 4 && r0(5, -1, 1, -300) == 3 && r0(5, -1, -1, -300) == 2);
    CHECK(r0(-5, -1, 0, 0) == -2 && r0(-5, -1, -1, -300) == -3 && r0(0, 0, 0, 0) == 0);
}

RT_TEST(exp_and_the_load_time_A_are_within_2_to_the_minus_33) {
    Rng r{5};
    double worst = 0;
    for (int i = 0; i < 200000; ++i) {
        const uint32_t bits = f32_bits(float((r.uniform() * 2 - 1) * 12.0));  // |x| <= 12: A up to e^12
        rtfx_i32 e = 0;
        const uint64_t M = rtfx_exp_fx(rtfx_f32_sig(bits), rtfx_f32_exp(bits), &e);
        CHECK(e != rt::kFxgClamped && M >= (uint64_t(1) << 62));
        const ld want = std::exp(f32_val(bits));
        worst = std::max(worst, double(std::fabs(std::ldexp(ld(M), e) / want - 1.0L)));
    }
    std::printf("  exp worst relative error %.3g (bound 2^-33 = %.3g)\n", worst, std::ldexp(1.0, -33));
    CHECK(worst < std::ldexp(1.0, -33));
    rtfx_i32 e = 0;
    rtfx_exp_fx(1, 21, &e);  // e^(2^21): clamped and flagged
    CHECK(e == rt::kFxgClamped);
    CHECK(rtfx_exp_fx(0, 0, &e) == (uint64_t(1) << 62) && e == -62);  // e^0 = 1 exactly
}

RT_TEST(log2_of_1_plus_p_is_within_2_to_the_minus_44) {
    Rng r{7};
    double worst = 0;
    for (int i = 0; i < 300000; ++i) {
        const uint64_t P = (uint64_t(1) << 62) | (r.next() & ((uint64_t(1) << 62) - 1));
        const int ep = -63 - int(r.next() % 80);  // p < 1 (p = 1 only as P = 2^62, ep = -62)
        const ld p = std::ldexp(ld(P), ep);
        const ld got = std::ldexp(ld(rtfx_log2_1p(P, ep)), -44);
        const ld want = std::log1p(p) / std::log(2.0L);
        worst = std::max(worst, double(std::fabs(got - want)));
    }
    std::printf("  log2(1 + p) worst |error| %.3g (bound 2^-44 = %.3g)\n", worst, std::ldexp(1.0, -44));
    CHECK(worst < std::ldexp(1.0, -44));
    CHECK(rtfx_log2_1p(uint64_t(1) << 62, -62) == (uint64_t(1) << 44));  // log2(2) = 1
    CHECK(rtfx_log2_1p(uint64_t(1) << 62, -200) == 0);                   // log2(1 + 2^-138) rounds to 0
    // Monotone in p along a sweep.
    uint64_t prev = 0;
    bool mono = true;
    for (uint64_t P = uint64_t(1) << 62; P < (uint64_t(1) << 63) - (uint64_t(1) << 52); P += uint64_t(1) << 52) {
        const uint64_t l = rtfx_log2_1p(P, -63);
        mono = mono && l >= prev;
        prev = l;
    }
    CHECK(mono);
}

RT_TEST(the_decay_is_within_its_stated_bound) {
    // |ln g_fx - ln g| <= (|ln g| + A + 1) 2^-33, compared as logs (g can be below long double's range).
    Rng r{11};
    double worst_ratio = 0, worst_rel = 0;
    for (int i = 0; i < 200000; ++i) {
        const bool wide = i % 5 == 0;
        const int64_t am = r.signed_bits(30);
        const int ae = wide ? -30 + int(r.next() % 14) - 4 : -30 + int(r.next() % 4);  // |a| up to 2^10 or 2^3
        const uint32_t dtb = f32_bits(float(-12.0 + 16.0 * r.uniform()));
        const uint32_t alb = f32_bits(float(-6.0 + 9.0 * r.uniform()));  // A in [e^-6, e^3]
        rtfx_i32 eA = 0;
        const uint64_t MA = rtfx_exp_fx(rtfx_f32_sig(alb), rtfx_f32_exp(alb), &eA);
        rtfx_i32 eg = 0;
        const uint64_t G = rtfx_gdn_decay(am, ae, rtfx_f32_sig(dtb), rtfx_f32_exp(dtb), MA, eA, &eg);
        const ld A = std::exp(f32_val(alb));
        const ld lng = -A * softplus(fx_val(am, ae) + f32_val(dtb));
        if (-lng / std::log(2.0L) >= 16777216.0L) continue;  // beyond the clamp of t
        const ld got = std::log(ld(G)) + eg * std::log(2.0L);
        const ld err = std::fabs(got - lng);
        const ld bound = (std::fabs(lng) + A + 1.0L) * std::ldexp(1.0L, -33);
        worst_ratio = std::max(worst_ratio, double(err / bound));
        if (std::fabs(lng) < 50) worst_rel = std::max(worst_rel, double(err));
        CHECK(G >= (uint64_t(1) << 62));
    }
    std::printf("  decay: worst |ln g error| / bound %.3f; worst |ln g error| for g > e^-50: %.3g\n", worst_ratio,
                worst_rel);
    CHECK(worst_ratio < 1.0);
    // The clamps. a = 2^69, A = 1: w is clamped to 2^17, so g = 2^-131072 exactly. The same a with A = e^10: A L is
    // above 2^24, so t is clamped and g = 2^-16777216. a = -2^69: L rounds to 0 and g = 1.
    rtfx_i32 eA = 0, eg = 0;
    const uint64_t MA = rtfx_exp_fx(0, 0, &eA);  // A = 1
    CHECK(rtfx_gdn_decay(int64_t(1) << 29, 40, 0, 0, MA, eA, &eg) == (uint64_t(1) << 62) && eg == -131072 - 62);
    CHECK(rtfx_gdn_decay(-(int64_t(1) << 29), 40, 0, 0, MA, eA, &eg) == (uint64_t(1) << 62) && eg == -62);
    rtfx_i32 eB = 0;
    const uint32_t ten = f32_bits(10.0f);
    const uint64_t MB = rtfx_exp_fx(rtfx_f32_sig(ten), rtfx_f32_exp(ten), &eB);
    CHECK(rtfx_gdn_decay(int64_t(1) << 29, 40, 0, 0, MB, eB, &eg) == (uint64_t(1) << 62) && eg == -16777216 - 62);
}

// A small random layer and state for the sub-op tests (wide exponents across the conv rows).
struct Small {
    Weights w;
    rt::FxGdnLayer L;
    rt::FxGdnState st;
};
Small small_layer(Rng& r, int Hk, int Hv, int Dk, int Dv, int K) {
    Small s{realistic(r, Hk, Hv, Dk, Dv, K), {}, {}};
    const char* why = rt::fx_gdn_load(s.w.spec(), s.L);
    CHECK(why == nullptr);
    rt::fx_gdn_state_init(s.L, s.st);
    for (int j = 0; j < K - 1; ++j) {
        for (int c = 0; c < s.L.cd; ++c)
            s.st.conv_m[size_t(j) * size_t(s.L.cd) + size_t(c)] = int32_t(r.signed_bits(30));
        s.st.conv_e[size_t(j)] = -30 + int(r.next() % 9) - 4;
    }
    return s;
}

RT_TEST(the_conv_and_silu_are_within_half_a_step_and_the_sigmoid_error) {
    Rng r{13};
    double worst = 0, worst_steps = 0;
    int top_bad = 0;
    for (int t = 0; t < 60; ++t) {
        Small s = small_layer(r, 2, 4, 32, 16, t % 3 == 0 ? 2 : 4);
        const rt::FxGdnLayer& L = s.L;
        std::vector<int32_t> qkv(static_cast<size_t>(L.cd));
        for (auto& v : qkv) v = int32_t(r.signed_bits(30));
        const int32_t qkv_e = -30 + int(r.next() % 9) - 4;
        const int kd = L.Hk * L.Dk;
        std::vector<int64_t> q(static_cast<size_t>(kd)), k(static_cast<size_t>(kd)), v(size_t(L.Hv) * size_t(L.Dv));
        std::vector<int32_t> qe(static_cast<size_t>(L.Hk)), ke(static_cast<size_t>(L.Hk)),
            ve(static_cast<size_t>(L.Hv));
        rt::fx_gdn_conv(L, s.st, qkv.data(), qkv_e, q.data(), qe.data(), k.data(), ke.data(), v.data(), ve.data());
        for (int c = 0; c < L.cd; ++c) {
            ld C = 0;
            for (int j = 0; j < L.K; ++j) {
                const ld x = j < L.K - 1
                                 ? fx_val(s.st.conv_m[size_t(j) * size_t(L.cd) + size_t(c)], s.st.conv_e[size_t(j)])
                                 : fx_val(qkv[size_t(c)], qkv_e);
                C += bf_val(L.conv_w[size_t(c) * size_t(L.K) + size_t(j)]) * x;
            }
            const ld want = silu(C);
            ld got;
            int ge;
            int64_t gm;
            if (c < kd) {
                gm = q[size_t(c)];
                ge = qe[size_t(c / L.Dk)];
            } else if (c < 2 * kd) {
                gm = k[size_t(c - kd)];
                ge = ke[size_t((c - kd) / L.Dk)];
            } else {
                gm = v[size_t(c - 2 * kd)];
                ge = ve[size_t((c - 2 * kd) / L.Dv)];
            }
            got = fx_val(gm, ge);
            const ld step = std::ldexp(1.0L, ge);
            const ld beyond = std::fabs(got - want) - step / 2;
            if (beyond > 0 && C != 0) worst = std::max(worst, double(beyond / std::fabs(C)));
            worst_steps = std::max(worst_steps, double(std::fabs(got - want) / step));
        }
        for (int h = 0; h < L.Hk; ++h) {  // the head block rule: top bit 61 (62 after a carry)
            int top = -1;
            for (int j = 0; j < L.Dk; ++j) top = std::max(top, rt::fx_msb_abs64(q[size_t(h * L.Dk + j)]));
            top_bad += !(top == 61 || top == 62 || top < 0);
        }
    }
    std::printf(
        "  conv+silu: worst error beyond half a step %.3g of |C| (bound 2^-34 + 2^-61 = %.3g); worst %.3f steps\n",
        worst, std::ldexp(1.0, -34) + std::ldexp(1.0, -61), worst_steps);
    CHECK(worst < std::ldexp(1.0, -34) + std::ldexp(1.0, -61));
    CHECK(top_bad == 0);
}

RT_TEST(q_and_k_are_their_l2_norms_with_q_scaled_by_dk_to_the_minus_half) {
    Rng r{17};
    double worst_q = 0, worst_k = 0;
    for (int t = 0; t < 400; ++t) {
        const int Dk = t % 4 == 0 ? 128 : (t % 4 == 1 ? 64 : (t % 4 == 2 ? 96 : 7));
        Small s = small_layer(r, 1, 1, Dk, 8, 4);
        std::vector<int64_t> q(static_cast<size_t>(Dk)), k(static_cast<size_t>(Dk));
        for (auto& v : q) v = r.signed_bits(61);
        for (auto& v : k) v = r.signed_bits(61 - int(r.next() % 3));
        const int qe = -61 + int(r.next() % 7) - 3 - (t % 23 == 0 ? 60 : 0);  // some tiny: eps matters
        const int ke = -61 + int(r.next() % 7) - 3;
        std::vector<int32_t> qo(static_cast<size_t>(Dk)), ko(static_cast<size_t>(Dk));
        int32_t qoe = 0, koe = 0;
        CHECK(rt::fx_gdn_qk(s.L, q.data(), qe, k.data(), ke, qo.data(), &qoe, ko.data(), &koe));
        ld sq = 0, sk = 0;
        for (int j = 0; j < Dk; ++j) {
            sq += fx_val(q[size_t(j)], qe) * fx_val(q[size_t(j)], qe);
            sk += fx_val(k[size_t(j)], ke) * fx_val(k[size_t(j)], ke);
        }
        const ld eps = f32_val(s.w.l2_eps);
        const ld fq = 1.0L / (std::sqrt(sq + eps) * std::sqrt(ld(Dk))), fk = 1.0L / std::sqrt(sk + eps);
        ld mq = 0;
        for (int j = 0; j < Dk; ++j) mq = std::max(mq, std::fabs(fx_val(q[size_t(j)], qe) * fq * std::sqrt(ld(Dk))));
        // q: the norm's own grid (top 29 of the unscaled norm, step at most 2^(ceil(log2 max) - 29)), its error
        // 2^-29 relative beyond half a step (FX-2), then the scale's product rounded once more onto q's grid.
        const ld step_n = std::ldexp(1.0L, int(std::ceil(std::log2(double(mq)))) - 29);
        for (int j = 0; j < Dk; ++j) {
            const ld wq = fx_val(q[size_t(j)], qe) * fq, wk = fx_val(k[size_t(j)], ke) * fk;
            const ld eq =
                std::fabs(fx_val(qo[size_t(j)], qoe) - wq) - std::ldexp(1.0L, qoe) / 2 - step_n / 2 / std::sqrt(ld(Dk));
            const ld ek = std::fabs(fx_val(ko[size_t(j)], koe) - wk) - std::ldexp(1.0L, koe) / 2;
            if (eq > 0) worst_q = std::max(worst_q, double(eq / std::fabs(wq)));
            if (ek > 0) worst_k = std::max(worst_k, double(ek / std::fabs(wk)));
        }
    }
    std::printf("  q: worst error beyond its two half steps %.3g relative; k beyond half a step %.3g (bound 2^-29)\n",
                worst_q, worst_k);
    CHECK(worst_q < std::ldexp(1.0, -29) && worst_k < std::ldexp(1.0, -29));
}

RT_TEST(the_head_step_delta_state_and_readout_are_within_their_bounds) {
    // The reference here is double-double (tests/rt_dd.h): the bounds carry the reference's own rounding as 2^-62 and
    // 2^-63 terms, which long double cannot meet where it is 53 bits (Apple arm64; night of 2026-12-22 at 17a321ae:
    // state word 341x and readout 914x their bounds). Inputs enter exactly (from_i64), as they did under x87.
    using rtdd::dd;
    const auto fv = [](int64_t m, int e) { return rtdd::ldexp(dd::from_i64(m), e); };
    const auto p2 = [](int e) { return dd(std::ldexp(1.0, e)); };
    Rng r{19};
    double worst_d = 0, worst_s = 0, worst_o = 0;
    int top_bad = 0, loose = 0;
    for (int t = 0; t < 120; ++t) {
        const int Dk = t % 2 ? 128 : 16, Dv = t % 3 ? 64 : 8;
        std::vector<int64_t> S(size_t(Dv) * size_t(Dk)), v(static_cast<size_t>(Dv)), o(static_cast<size_t>(Dv)),
            dl(static_cast<size_t>(Dv));
        std::vector<int32_t> q(static_cast<size_t>(Dk)), k(static_cast<size_t>(Dk));
        const int sbits = t % 7 == 0 ? 0 : 61 - int(r.next() % 4);
        for (auto& w : S) w = sbits == 0 ? 0 : r.signed_bits(sbits);
        int32_t Se = -70 + int(r.next() % 20);
        for (auto& x : q) x = int32_t(r.signed_bits(30));
        for (auto& x : k) x = int32_t(r.signed_bits(30));
        for (auto& x : v) x = r.signed_bits(61);
        const int32_t qe = -30 - 4, ke = -30 - 3, ve = -61 + int(r.next() % 5);
        rtfx_i32 eA = 0, eg = 0;
        const uint32_t alb = f32_bits(float(std::log(1.0 + 15.0 * r.uniform())));
        const uint64_t MA = rtfx_exp_fx(rtfx_f32_sig(alb), rtfx_f32_exp(alb), &eA);
        const uint64_t G = rtfx_gdn_decay(r.signed_bits(30), -32, rtfx_f32_sig(f32_bits(-4.0f)),
                                          rtfx_f32_exp(f32_bits(-4.0f)), MA, eA, &eg);
        const uint64_t beta = rtfx_sigmoid62(r.signed_bits(30), -29);
        const dd g = fv(int64_t(G), eg), b = fv(int64_t(beta), -62);
        // Long double of the step from the same inputs.
        std::vector<dd> S0(S.size());
        for (size_t w = 0; w < S.size(); ++w) S0[w] = fv(S[w], Se);
        std::vector<dd> dref(static_cast<size_t>(Dv)), gr(static_cast<size_t>(Dv)), grmag(static_cast<size_t>(Dv));
        for (int i = 0; i < Dv; ++i) {
            dd rr = 0.0, mag = 0.0;
            for (int j = 0; j < Dk; ++j) {
                rr += S0[size_t(i * Dk + j)] * fv(k[size_t(j)], ke);
                mag += rtdd::fabs(S0[size_t(i * Dk + j)] * fv(k[size_t(j)], ke));
            }
            gr[size_t(i)] = g * rr;
            grmag[size_t(i)] = g * mag;
            dref[size_t(i)] = b * (fv(v[size_t(i)], ve) - g * rr);
        }
        int32_t oe = 0, de = 0;
        rt::fx_gdn_head(Dk, Dv, S.data(), &Se, q.data(), qe, k.data(), ke, v.data(), ve, G, eg, beta, o.data(), &oe,
                        dl.data(), &de);
        // delta: half its step, plus beta times d's rounding (2^-60 of the larger operand) and r's (2^-61 of g r),
        // and long double's own sum (Dk 2^-63 of the sum of magnitudes).
        for (int i = 0; i < Dv; ++i) {
            const dd big = rtdd::max(rtdd::fabs(fv(v[size_t(i)], ve)), rtdd::fabs(gr[size_t(i)]));
            const dd allow = p2(de - 1) +
                             b * (big * p2(-59) + rtdd::fabs(gr[size_t(i)]) * p2(-60) +
                                  grmag[size_t(i)] * dd(double(Dk)) * p2(-63));
            const dd err = rtdd::fabs(fv(dl[size_t(i)], de) - dref[size_t(i)]);
            worst_d = std::max(worst_d, double(err / allow));
        }
        // state words: one rounding of g S + k delta (the FX delta), so within half a step (and long double's own
        // 2^-63 of the product).
        int top = -1;
        for (int i = 0; i < Dv; ++i)
            for (int j = 0; j < Dk; ++j) {
                const size_t w = size_t(i * Dk + j);
                const dd kd = fv(k[size_t(j)], ke) * fv(dl[size_t(i)], de);
                const dd want = g * S0[w] + kd;
                const dd allow = p2(Se - 1) + (rtdd::fabs(g * S0[w]) + rtdd::fabs(kd)) * p2(-62);
                worst_s = std::max(worst_s, double(rtdd::fabs(fv(S[w], Se) - want) / allow));
                top = std::max(top, rt::fx_msb_abs64(S[w]));
            }
        top_bad += top > rt::kFxStateTop;
        loose += top >= 0 && top < 57;
        // readout: one rounding of the exact S' q.
        for (int i = 0; i < Dv; ++i) {
            dd want = 0.0, mag = 0.0;
            for (int j = 0; j < Dk; ++j) {
                want += fv(S[size_t(i * Dk + j)], Se) * fv(q[size_t(j)], qe);
                mag += rtdd::fabs(fv(S[size_t(i * Dk + j)], Se) * fv(q[size_t(j)], qe));
            }
            const dd allow = p2(oe - 1) + mag * p2(-62);
            worst_o = std::max(worst_o, double(rtdd::fabs(fv(o[size_t(i)], oe) - want) / allow));
        }
    }
    std::printf(
        "  head: worst error / bound: delta %.6f, state word %.6f, readout %.6f; state top above 61: %d heads\n",
        worst_d, worst_s, worst_o, top_bad);
    CHECK(worst_d <= 1.0 && worst_s <= 1.0 && worst_o <= 1.0);
    CHECK(top_bad == 0 && loose == 0);
}

RT_TEST(the_gated_output_is_within_its_bound) {
    Rng r{23};
    double worst = 0;
    for (int t = 0; t < 100; ++t) {
        Small s = small_layer(r, 1, 3, 8, t % 2 ? 128 : 33, 4);
        const rt::FxGdnLayer& L = s.L;
        const size_t n = size_t(L.Hv) * size_t(L.Dv);
        std::vector<int64_t> o(n);
        std::vector<int32_t> oe(static_cast<size_t>(L.Hv)), z(n), y(n);
        for (auto& v : o) v = r.signed_bits(61);
        for (auto& v : oe) v = -61 + int(r.next() % 11) - 5 - (t % 13 == 0 ? 80 : 0);
        for (auto& v : z) v = int32_t(r.signed_bits(30));
        const int32_t ze = -30 + int(r.next() % 5) - 1;
        int32_t ye = 0;
        CHECK(rt::fx_gdn_out(L, o.data(), oe.data(), z.data(), ze, y.data(), &ye));
        for (int h = 0; h < L.Hv; ++h) {
            ld ms = 0;
            for (int i = 0; i < L.Dv; ++i)
                ms += fx_val(o[size_t(h * L.Dv + i)], oe[size_t(h)]) * fx_val(o[size_t(h * L.Dv + i)], oe[size_t(h)]);
            const ld inv = 1.0L / std::sqrt(ms / L.Dv + f32_val(L.rms_eps));
            ld nmax = 0;
            for (int i = 0; i < L.Dv; ++i)
                nmax = std::max(nmax, std::fabs(fx_val(o[size_t(h * L.Dv + i)], oe[size_t(h)]) * inv *
                                                bf_val(L.norm_w[size_t(i)])));
            const ld step_n = std::ldexp(1.0L, int(std::ceil(std::log2(double(nmax)))) - 29);
            for (int i = 0; i < L.Dv; ++i) {
                const size_t e = size_t(h * L.Dv + i);
                const ld nref = fx_val(o[e], oe[size_t(h)]) * inv * bf_val(L.norm_w[size_t(i)]);
                const ld zz = fx_val(z[e], ze);
                const ld want = silu(zz) * nref;
                // half y's step; the norm's half step and 2^-29 (FX-2) times |silu z|; sigmoid62's 2^-34 times |z n|.
                const ld allow = std::ldexp(1.0L, ye) / 2 +
                                 std::fabs(silu(zz)) * (step_n / 2 + std::fabs(nref) * std::ldexp(1.0L, -29)) +
                                 std::fabs(zz * nref) * std::ldexp(1.0L, -34);
                worst = std::max(worst, double(std::fabs(fx_val(y[e], ye) - want) / allow));
            }
        }
    }
    std::printf("  gated output: worst error / bound %.3f\n", worst);
    CHECK(worst <= 1.0);
}

// H-FX-3 (ONE_MIND.md PR-FX-1): the FX state against a long double recurrence of the whole layer, by position.
RT_TEST(h_fx_3_state_drift_to_4096_tokens) {
    Rng r{29};
    const int Hk = 1, Hv = 2, Dk = 128, Dv = 128, K = 4, N = 4096;
    const Weights w = realistic(r, Hk, Hv, Dk, Dv, K);
    rt::FxGdnLayer L;
    CHECK(rt::fx_gdn_load(w.spec(), L) == nullptr);
    rt::FxGdnState st;
    rt::fx_gdn_state_init(L, st);
    RefLayer ref(w);
    std::vector<int32_t> y(size_t(Hv) * size_t(Dv));
    double worst = 0, worst_y = 0;
    int worst_pos = 0;
    std::vector<double> curve;
    for (int p = 1; p <= N; ++p) {
        const Token t = realistic_token(r, w);
        int32_t ye = 0;
        CHECK(rt::fx_gdn_step(L, st, t.qkv.data(), t.qkv_e, t.z.data(), t.z_e, t.a.data(), t.a_e, t.b.data(), t.b_e,
                              y.data(), &ye) == nullptr);
        const std::vector<ld> yr = ref.step(t);
        ld num = 0, den = 0, yn = 0, yd = 0;
        for (int h = 0; h < Hv; ++h)
            for (size_t i = 0; i < size_t(Dv) * size_t(Dk); ++i) {
                const size_t wi = size_t(h) * size_t(Dv) * size_t(Dk) + i;
                const ld d = fx_val(st.S[wi], st.S_e[size_t(h)]) - ref.S[wi];
                num += d * d;
                den += ref.S[wi] * ref.S[wi];
            }
        for (size_t i = 0; i < y.size(); ++i) {
            const ld d = fx_val(y[i], ye) - yr[i];
            yn += d * d;
            yd += yr[i] * yr[i];
        }
        const double e = double(std::sqrt(num / den));
        curve.push_back(e);
        if (e > worst) {
            worst = e;
            worst_pos = p;
        }
        worst_y = std::max(worst_y, double(std::sqrt(yn / yd)));
        int top = -1;
        for (int64_t v : st.S) top = std::max(top, rt::fx_msb_abs64(v));
        CHECK(top <= rt::kFxStateTop);
    }
    // Monotone growth: is the curve non-decreasing, and how do window means move?
    int rises = 0;
    for (size_t i = 1; i < curve.size(); ++i) rises += curve[i] >= curve[i - 1];
    auto mean = [&](int a, int b) {
        double s = 0;
        for (int i = a; i < b; ++i) s += curve[size_t(i)];
        return s / (b - a);
    };
    std::printf("  H-FX-3 (Hk %d, Hv %d, Dk %d, Dv %d, K %d; A_log, dt_bias:", Hk, Hv, Dk, Dv, K);
    for (int h = 0; h < Hv; ++h)
        std::printf(" %.4Lg/%.4Lg", f32_val(w.A_log[size_t(h)]), f32_val(w.dt_bias[size_t(h)]));
    std::printf(")\n  relative Frobenius error of the state: pos 64 %.3g, 256 %.3g, 1024 %.3g, 4096 %.3g\n", curve[63],
                curve[255], curve[1023], curve[4095]);
    std::printf("  window means: [1,64] %.3g, (64,256] %.3g, (256,1024] %.3g, (1024,4096] %.3g\n", mean(0, 64),
                mean(64, 256), mean(256, 1024), mean(1024, 4096));
    std::printf("  worst %.3g at position %d; non-decreasing steps %d of %zu; monotone: %s\n", worst, worst_pos, rises,
                curve.size() - 1, rises == int(curve.size()) - 1 ? "yes" : "no");
    std::printf("  output: worst relative error %.3g; prediction (< 1e-4, not monotone): %s\n", worst_y,
                worst < 1e-4 && rises != int(curve.size()) - 1 ? "holds" : "does not hold");
    // The second kill line: a least-squares line through log(error) against log(position), over positions 64 to
    // 4096, extrapolated to 32,768.
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int cnt = 0;
    for (int p = 64; p <= N; ++p) {
        const double x = std::log(double(p)), yv = std::log(curve[size_t(p - 1)]);
        sx += x;
        sy += yv;
        sxx += x * x;
        sxy += x * yv;
        ++cnt;
    }
    const double slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx), icpt = (sy - slope * sx) / cnt;
    const double at32k = std::exp(icpt + slope * std::log(32768.0));
    std::printf("  fitted log-log slope %.4f (positions 64..4096); extrapolated error at 32768: %.3g\n", slope, at32k);
    CHECK(worst < 1e-2);  // the preregistered kill lines: above 1e-2 at any position,
    CHECK(at32k < 1e-2);  // or a fitted slope that predicts 1e-2 before 32k
}

RT_TEST(the_same_bits_in_any_row_order_and_chunking) {
    Rng r{31};
    Small s = small_layer(r, 2, 4, 16, 8, 4);
    const rt::FxGdnLayer& L = s.L;
    const int n = 5, steps = 12;
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    std::vector<std::vector<Token>> toks(static_cast<size_t>(n));
    for (auto& seq : toks)
        for (int t = 0; t < steps; ++t) seq.push_back(realistic_token(r, s.w));
    // Alone: each sequence by itself.
    std::vector<rt::FxGdnState> alone(static_cast<size_t>(n));
    std::vector<std::vector<int32_t>> y_alone(static_cast<size_t>(n));
    std::vector<std::vector<int32_t>> ye_alone(static_cast<size_t>(n));
    for (int q = 0; q < n; ++q) {
        rt::fx_gdn_state_init(L, alone[size_t(q)]);
        for (const Token& t : toks[size_t(q)]) {
            std::vector<int32_t> y(vd);
            int32_t ye = 0;
            CHECK(rt::fx_gdn_step(L, alone[size_t(q)], t.qkv.data(), t.qkv_e, t.z.data(), t.z_e, t.a.data(), t.a_e,
                                  t.b.data(), t.b_e, y.data(), &ye) == nullptr);
            y_alone[size_t(q)].insert(y_alone[size_t(q)].end(), y.begin(), y.end());
            ye_alone[size_t(q)].push_back(ye);
        }
    }
    // Batched, in a different row order every step.
    std::vector<rt::FxGdnState> st(static_cast<size_t>(n));
    std::vector<rt::FxGdnState*> ptr;
    for (auto& x : st) {
        rt::fx_gdn_state_init(L, x);
        ptr.push_back(&x);
    }
    bool same = true;
    for (int t = 0; t < steps; ++t) {
        std::vector<int32_t> qkv, z, a, b, qkv_e, z_e, a_e, b_e, y(size_t(n) * vd), ye(static_cast<size_t>(n));
        for (int q = 0; q < n; ++q) {
            const Token& k = toks[size_t(q)][size_t(t)];
            qkv.insert(qkv.end(), k.qkv.begin(), k.qkv.end());
            z.insert(z.end(), k.z.begin(), k.z.end());
            a.insert(a.end(), k.a.begin(), k.a.end());
            b.insert(b.end(), k.b.begin(), k.b.end());
            qkv_e.push_back(k.qkv_e);
            z_e.push_back(k.z_e);
            a_e.push_back(k.a_e);
            b_e.push_back(k.b_e);
        }
        std::vector<int> order(static_cast<size_t>(n));
        for (int q = 0; q < n; ++q) order[size_t(q)] = (q * 3 + t) % n;
        CHECK(rt::fx_gdn_rows(L, ptr.data(), n, order.data(), qkv.data(), qkv_e.data(), z.data(), z_e.data(), a.data(),
                              a_e.data(), b.data(), b_e.data(), y.data(), ye.data()) == nullptr);
        for (int q = 0; q < n; ++q) {
            same = same && ye[size_t(q)] == ye_alone[size_t(q)][size_t(t)];
            for (size_t i = 0; i < vd; ++i)
                same = same && y[size_t(q) * vd + i] == y_alone[size_t(q)][size_t(t) * vd + i];
        }
    }
    for (int q = 0; q < n; ++q)
        same = same && st[size_t(q)].S == alone[size_t(q)].S && st[size_t(q)].S_e == alone[size_t(q)].S_e &&
               st[size_t(q)].conv_m == alone[size_t(q)].conv_m && st[size_t(q)].conv_e == alone[size_t(q)].conv_e;
    CHECK(same);
    // A copied state continues with the same bits (a snapshot taken mid-sequence and resumed).
    rt::FxGdnState snap;
    rt::fx_gdn_state_init(L, snap);
    for (int t = 0; t < 6; ++t) {
        const Token& k = toks[0][size_t(t)];
        std::vector<int32_t> y(vd);
        int32_t ye = 0;
        rt::fx_gdn_step(L, snap, k.qkv.data(), k.qkv_e, k.z.data(), k.z_e, k.a.data(), k.a_e, k.b.data(), k.b_e,
                        y.data(), &ye);
    }
    rt::FxGdnState resumed = snap;
    for (int t = 6; t < steps; ++t) {
        const Token& k = toks[0][size_t(t)];
        std::vector<int32_t> y(vd);
        int32_t ye = 0;
        rt::fx_gdn_step(L, resumed, k.qkv.data(), k.qkv_e, k.z.data(), k.z_e, k.a.data(), k.a_e, k.b.data(), k.b_e,
                        y.data(), &ye);
    }
    CHECK(resumed.S == alone[0].S && resumed.S_e == alone[0].S_e);
}

RT_TEST(bad_inputs_poison_what_a_nan_would) {
    Rng r{37};
    Small s = small_layer(r, 1, 2, 8, 8, 4);
    const rt::FxGdnLayer& L = s.L;
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    std::vector<Token> toks;
    for (int t = 0; t < 8; ++t) toks.push_back(realistic_token(r, s.w));
    auto run = [&](int bad_at, int which, std::vector<int32_t>& out_e, rt::FxGdnState& st) {
        rt::fx_gdn_state_init(L, st);
        for (int t = 0; t < 8; ++t) {
            Token k = toks[size_t(t)];
            if (t == bad_at) {
                if (which == 0) k.qkv_e = RTFX_BAD;
                if (which == 1) k.a_e = RTFX_BAD;
                if (which == 2) k.b_e = RTFX_BAD;
                if (which == 3) k.z_e = RTFX_BAD;
            }
            std::vector<int32_t> y(vd);
            int32_t ye = 0;
            CHECK(rt::fx_gdn_step(L, st, k.qkv.data(), k.qkv_e, k.z.data(), k.z_e, k.a.data(), k.a_e, k.b.data(), k.b_e,
                                  y.data(), &ye) == nullptr);
            out_e.push_back(ye);
            if (ye == RTFX_BAD)
                for (int32_t v : y) CHECK(v == 0);
        }
    };
    for (int which = 0; which < 4; ++which) {
        std::vector<int32_t> e;
        rt::FxGdnState st;
        run(3, which, e, st);
        for (int t = 0; t < 3; ++t) CHECK(e[size_t(t)] != RTFX_BAD);
        CHECK(e[3] == RTFX_BAD);
        if (which < 3) {  // the state is poisoned and stays so
            for (int t = 4; t < 8; ++t) CHECK(e[size_t(t)] == RTFX_BAD);
            for (int32_t x : st.S_e) CHECK(x == RTFX_BAD);
        } else {  // z alone: this token's output only
            for (int t = 4; t < 8; ++t) CHECK(e[size_t(t)] != RTFX_BAD);
            for (int32_t x : st.S_e) CHECK(x != RTFX_BAD);
        }
    }
}

RT_TEST(the_refusals_are_named) {
    Rng r{41};
    Weights w = realistic(r, 2, 4, 8, 8, 4);
    rt::FxGdnLayer L;
    auto refuse = [&](Weights x, const char* want) {
        const char* got = rt::fx_gdn_load(x.spec(), L);
        const bool ok = got != nullptr && std::string(got) == want;
        if (!ok) std::printf("  want \"%s\", got \"%s\"\n", want, got == nullptr ? "(none)" : got);
        CHECK(ok);
    };
    Weights x = w;
    x.Hv = 3;
    refuse(x, "fx_gdn_load: value_heads is not a multiple of key_heads");
    x = w;
    x.Dk = 0;
    refuse(x, "fx_gdn_load: a head count or head dim is not positive");
    x = w;
    x.K = 1;
    refuse(x, "fx_gdn_load: conv_kernel is below 2");
    x = w;
    x.K = 65;
    refuse(x, "fx_gdn_load: conv_kernel is above 64");
    x = w;
    x.conv_w[5] = 0x7fc0;
    refuse(x, "fx_gdn_load: a conv1d weight is not finite");
    x = w;
    x.norm_w[2] = 0xff80;
    refuse(x, "fx_gdn_load: a gated norm weight is not finite");
    x = w;
    x.A_log[1] = 0x7f800000u;
    refuse(x, "fx_gdn_load: an A_log is not finite");
    x = w;
    x.A_log[1] = f32_bits(3e6f);
    refuse(x, "fx_gdn_load: an A_log is outside |A_log log2(e)| < 2^20");
    x = w;
    x.dt_bias[0] = 0xffc00000u;
    refuse(x, "fx_gdn_load: a dt_bias is not finite");
    x = w;
    x.l2_eps = 0;
    refuse(x, "fx_gdn_load: l2_eps is not a positive normal float32");
    x = w;
    x.rms_eps = f32_bits(-1e-6f);
    refuse(x, "fx_gdn_load: rms_eps is not a positive normal float32");
    CHECK(rt::fx_gdn_load(w.spec(), L) == nullptr);
    rt::FxGdnState st;  // not initialised for this layer
    std::vector<int32_t> qkv(static_cast<size_t>(L.cd)), z(32), ab(4), y(32);
    int32_t ye = 0;
    const char* why = rt::fx_gdn_step(L, st, qkv.data(), 0, z.data(), 0, ab.data(), 0, ab.data(), 0, y.data(), &ye);
    CHECK(why != nullptr && std::string(why) == "fx_gdn_step: the state does not have this layer's shape");
}

RT_TEST(no_float_type_appears_in_the_shared_text) {
    const std::string s = rtfxg_source_text();
    for (const char* word : {"float", "half", "double", "bfloat"}) CHECK(s.find(word) == std::string::npos);
    CHECK(s.find('#') == std::string::npos);  // no preprocessor line inside
    CHECK(std::string(rtfxg_metal_header()).back() == '\n');
}

RT_TEST(the_digest_of_the_fixed_cases) {
    // Integers only (no libm), so the M1 must print the same digest.
    Rng r{43};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t ahi = r.next(), alo = r.next(), bhi = r.next(), blo = r.next();
        const int sa = int(r.next() % 4) + 3, sb = int(r.next() % 4) + 3;
        const rtfx_u128 a = rtfx_mk(uint64_t(int64_t(ahi) >> sa), alo), b = rtfx_mk(uint64_t(int64_t(bhi) >> sb), blo);
        const int ea = int(r.next() % 300) - 150;
        const int eb = int(r.next() % 300) - 150;
        const int tmax = std::max(rtfx_top128(a, ea), rtfx_top128(b, eb));
        const int y = tmax - 120 + int(r.next() % 150);
        const rtfx_u128 s = rtfx_add2_round(a, ea, b, eb, y);
        h = fnv(fnv(h, s.lo), s.hi);
        const uint64_t P = (uint64_t(1) << 62) | (r.next() >> 2);
        const int ep = -62 - int(r.next() % 70);
        h = fnv(h, rtfx_log2_1p(P, ep));
        const uint32_t alb = uint32_t(r.next() % 0x40800000u);  // positive floats below 4
        rtfx_i32 eA = 0, eg = 0;
        const uint64_t MA = rtfx_exp_fx(rtfx_f32_sig(alb), rtfx_f32_exp(alb), &eA);
        const int64_t am = r.signed_bits(30);
        const int ae = -30 + int(r.next() % 8) - 2;
        const uint32_t dtb = uint32_t(r.next() % 0x41000000u) | 0x80000000u;  // negative, above -8
        const uint64_t G = rtfx_gdn_decay(am, ae, rtfx_f32_sig(dtb), rtfx_f32_exp(dtb), MA, eA, &eg);
        h = fnv(fnv(fnv(fnv(h, MA), uint64_t(uint32_t(eA))), G), uint64_t(uint32_t(eg)));
    }
    // A whole layer over 48 tokens of two sequences, inputs and weights from integers.
    for (int cfg = 0; cfg < 2; ++cfg) {
        const int Hk = cfg ? 2 : 1, Hv = cfg ? 4 : 3, Dk = cfg ? 32 : 16, Dv = cfg ? 16 : 24, K = cfg ? 4 : 3;
        Weights w{Hk, Hv, Dk, Dv, K, {}, {}, {}, {}, 0x358637bdu, 0x358637bdu};  // eps 1e-6f
        for (int i = 0; i < w.cd() * K; ++i) {
            const uint16_t mag = uint16_t(0x3c00u + (r.next() % 0x380u));
            const uint16_t sgn = uint16_t((r.next() & 1) ? 0x8000u : 0u);
            w.conv_w.push_back(uint16_t(mag | sgn));
        }
        for (int i = 0; i < Dv; ++i) {
            const uint16_t mag = uint16_t(0x3f40u + (r.next() % 0x80u));
            w.norm_w.push_back(mag);
        }
        for (int q = 0; q < Hv; ++q) {
            const uint32_t al = uint32_t((124u + r.next() % 5u) << 23);
            w.A_log.push_back(al | uint32_t(r.next() & 0x7fffffu));
            const uint32_t dt = uint32_t((126u + r.next() % 4u) << 23) | 0x80000000u;
            w.dt_bias.push_back(dt | uint32_t(r.next() & 0x7fffffu));
        }
        rt::FxGdnLayer L;
        CHECK(rt::fx_gdn_load(w.spec(), L) == nullptr);
        for (int q = 0; q < Hv; ++q) h = fnv(fnv(h, L.A_m[size_t(q)]), uint64_t(uint32_t(L.A_e[size_t(q)])));
        h = fnv(h, L.rq);
        rt::FxGdnState st[2];
        rt::fx_gdn_state_init(L, st[0]);
        rt::fx_gdn_state_init(L, st[1]);
        const size_t vd = size_t(Hv) * size_t(Dv);
        for (int t = 0; t < 48; ++t)
            for (int sq = 0; sq < 2; ++sq) {
                std::vector<int32_t> qkv(static_cast<size_t>(L.cd)), z(vd), a(static_cast<size_t>(Hv)),
                    b(static_cast<size_t>(Hv)), y(vd);
                for (auto& v : qkv) v = int32_t(r.signed_bits(30));
                for (auto& v : z) v = int32_t(r.signed_bits(30));
                for (auto& v : a) v = int32_t(r.signed_bits(30));
                for (auto& v : b) v = int32_t(r.signed_bits(30));
                const int32_t qe = -30 + int(r.next() % 5) - 2;
                const int32_t ze = -30 + int(r.next() % 5) - 2;
                const int32_t ae = -30 + int(r.next() % 5) - 2;
                const int32_t be = -30 + int(r.next() % 5) - 2;
                int32_t ye = 0;
                CHECK(rt::fx_gdn_step(L, st[sq], qkv.data(), qe, z.data(), ze, a.data(), ae, b.data(), be, y.data(),
                                      &ye) == nullptr);
                for (int32_t v : y) h = fnv(h, uint64_t(uint32_t(v)));
                h = fnv(h, uint64_t(uint32_t(ye)));
            }
        for (int sq = 0; sq < 2; ++sq) {
            for (int64_t v : st[sq].S) h = fnv(h, uint64_t(v));
            for (int32_t v : st[sq].S_e) h = fnv(h, uint64_t(uint32_t(v)));
            for (int32_t v : st[sq].conv_m) h = fnv(h, uint64_t(uint32_t(v)));
        }
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h);
    std::printf("  digest %s\n", hex);
    std::ifstream f("native/rt/fx_digests.txt");  // run from the repository root, as run_tests.sh does
    CHECK(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    CHECK(ss.str().find(std::string("gdn_cases ") + hex) != std::string::npos);
}

}  // namespace

RT_TEST_MAIN()

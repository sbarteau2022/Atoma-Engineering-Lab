// Provenance: moved out of test_fx_gdn.cpp unchanged (packet T-S1e, stage FX-4) so that the H-FX-3 run on
// checkpoint activations (fx_gdn_real.cpp, PR-FX-ACC-1 in ONE_MIND.md 3.4.5.5) uses the same long double reference
// as the random-input test. PROPOSED.
//
// The float layer of a gated-delta layer in long double, evaluated on the exact values of the FX inputs (block
// vectors: int32 mantissas, one exponent each), with the bf16/float32 helpers it needs.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "rt_fx_gdn.h"

namespace fxref {

typedef long double ld;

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

}  // namespace fxref

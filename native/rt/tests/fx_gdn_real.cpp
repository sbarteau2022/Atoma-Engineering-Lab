// Provenance: written in Atoma-Engineering-Lab for PR-FX-ACC-1 part A (ONE_MIND.md 3.4.5.5): H-FX-3 of PR-FX-1 on
// checkpoint activations. No source counterpart. PROPOSED.
//
// One gated-delta layer of a real checkpoint, stepped token by token through the FX twin (rt_fx_gdn.h, the code the
// served fixed step runs) and through the long double recurrence of fx_gdn_ref.h, on the same inputs: the layer's
// four projections captured from a float32 forward pass (scripts/fx/capture_gdn_inputs.py), each token's qkv, z, a
// and b put on an int32 block grid once (top bit 29, one exponent a vector, as the FX step holds them). Both arms
// see those exact values, so the difference is the FX layer's own arithmetic.
//
// Usage: fx_gdn_real <layer.w> <layer.f32> <Hk> <Hv> <Dk> <Dv> <K> <tokens> <rms_eps> <l2_eps> <name> <out prefix>
// Writes <out prefix>.txt (one line per head and one for the layer) and <out prefix>.curve.tsv (per position: the
// layer's error and the worst head's). Exit status 0 when the run completed (the reader judges), 2 on bad input.
//
// Per head h and position p: E_h(p) = ||S_fx - S_ref||_F / ||S_ref||_F over the head's Dv x Dk words. The census of
// stalled decays: a state word whose decay g |w| moves it by less than half a step of its head's grid,
// (1 - g_ref) |m| < 1/2 with m the word's FX mantissa, is a word whose decay the rounding can swallow. Reported per
// head: the largest fraction of such words over positions, and the largest Frobenius share they hold.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tests/fx_gdn_ref.h"

using namespace fxref;

namespace {

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "fx_gdn_real: %s\n", m.c_str());
    std::exit(2);
}

void to_block(const float* x, size_t n, std::vector<int32_t>& m, int32_t& e) {
    std::vector<double> v(x, x + n);
    for (double d : v)
        if (!std::isfinite(d)) die("a captured input is not finite");
    fxref::to_block(v, m, e);
}

struct Fit {
    double slope, at32k;
};
Fit fit(const std::vector<double>& c) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int cnt = 0;
    for (size_t p = 64; p <= c.size(); ++p) {
        const double x = std::log(double(p)), y = std::log(std::max(c[p - 1], 1e-300));
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        ++cnt;
    }
    const double slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx), icpt = (sy - slope * sx) / cnt;
    return {slope, std::exp(icpt + slope * std::log(32768.0))};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 13) die("usage: <layer.w> <layer.f32> <Hk> <Hv> <Dk> <Dv> <K> <tokens> <rms_eps> <l2_eps> <name> <out>");
    const int Hk = std::atoi(argv[3]), Hv = std::atoi(argv[4]), Dk = std::atoi(argv[5]), Dv = std::atoi(argv[6]),
              K = std::atoi(argv[7]), N = std::atoi(argv[8]);
    const float rms_eps = std::strtof(argv[9], nullptr), l2_eps = std::strtof(argv[10], nullptr);
    const std::string name = argv[11], out = argv[12];
    Weights w{Hk, Hv, Dk, Dv, K, {}, {}, {}, {}, f32_bits(l2_eps), f32_bits(rms_eps)};
    const int cd = w.cd(), vd = Hv * Dv, row = cd + vd + 2 * Hv;
    {
        FILE* f = std::fopen(argv[1], "rb");
        if (!f) die(std::string("cannot open ") + argv[1]);
        w.conv_w.resize(size_t(cd) * size_t(K));
        w.norm_w.resize(size_t(Dv));
        w.A_log.resize(size_t(Hv));
        w.dt_bias.resize(size_t(Hv));
        bool ok = std::fread(w.conv_w.data(), 2, w.conv_w.size(), f) == w.conv_w.size() &&
                  std::fread(w.norm_w.data(), 2, w.norm_w.size(), f) == w.norm_w.size() &&
                  std::fread(w.A_log.data(), 4, w.A_log.size(), f) == w.A_log.size() &&
                  std::fread(w.dt_bias.data(), 4, w.dt_bias.size(), f) == w.dt_bias.size();
        ok = ok && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) die(std::string(argv[1]) + " is not this layer's weight file (size)");
    }
    std::vector<float> in(size_t(N) * size_t(row));
    {
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) die(std::string("cannot open ") + argv[2]);
        const bool ok = std::fread(in.data(), 4, in.size(), f) == in.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) die(std::string(argv[2]) + " does not hold tokens x row float32");
    }
    rt::FxGdnLayer L;
    if (const char* e = rt::fx_gdn_load(w.spec(), L)) die(e);
    rt::FxGdnState st;
    rt::fx_gdn_state_init(L, st);
    RefLayer ref(w);

    const size_t hw = size_t(Dv) * size_t(Dk);
    std::vector<std::vector<double>> curve(static_cast<size_t>(Hv), std::vector<double>(static_cast<size_t>(N)));
    const size_t n_pos = static_cast<size_t>(N);
    std::vector<double> layer_curve(n_pos), worst_head_curve(n_pos), y_curve(n_pos);
    std::vector<double> stall_frac(static_cast<size_t>(Hv), 0.0), stall_share(static_cast<size_t>(Hv), 0.0);
    std::vector<int32_t> y(static_cast<size_t>(vd));
    for (int p = 0; p < N; ++p) {
        const float* r = &in[size_t(p) * size_t(row)];
        Token t;
        to_block(r, size_t(cd), t.qkv, t.qkv_e);
        to_block(r + cd, size_t(vd), t.z, t.z_e);
        to_block(r + cd + vd, size_t(Hv), t.a, t.a_e);
        to_block(r + cd + vd + Hv, size_t(Hv), t.b, t.b_e);
        int32_t ye = 0;
        if (const char* e = rt::fx_gdn_step(L, st, t.qkv.data(), t.qkv_e, t.z.data(), t.z_e, t.a.data(), t.a_e,
                                            t.b.data(), t.b_e, y.data(), &ye))
            die(e);
        const std::vector<ld> yr = ref.step(t);
        ld lnum = 0, lden = 0, yn = 0, yd = 0;
        double worst = 0;
        for (int h = 0; h < Hv; ++h) {
            const ld A = std::exp(f32_val(w.A_log[size_t(h)]));
            const ld one_minus_g = -std::expm1(-A * softplus(fx_val(t.a[size_t(h)], t.a_e) +
                                                              f32_val(w.dt_bias[size_t(h)])));
            ld num = 0, den = 0, sn = 0;
            size_t stalled = 0;
            for (size_t i = 0; i < hw; ++i) {
                const size_t wi = size_t(h) * hw + i;
                const int64_t m = st.S[wi];
                const ld d = fx_val(m, st.S_e[size_t(h)]) - ref.S[wi];
                num += d * d;
                den += ref.S[wi] * ref.S[wi];
                if (m != 0 && one_minus_g * std::fabs(ld(m)) < 0.5L) {
                    ++stalled;
                    sn += ld(m) * ld(m);
                }
            }
            ld fxn = 0;
            for (size_t i = 0; i < hw; ++i) fxn += ld(st.S[size_t(h) * hw + i]) * ld(st.S[size_t(h) * hw + i]);
            const double e = den > 0 ? double(std::sqrt(num / den)) : 0.0;
            curve[size_t(h)][size_t(p)] = e;
            worst = std::max(worst, e);
            lnum += num;
            lden += den;
            stall_frac[size_t(h)] = std::max(stall_frac[size_t(h)], double(stalled) / double(hw));
            if (fxn > 0) stall_share[size_t(h)] = std::max(stall_share[size_t(h)], double(std::sqrt(sn / fxn)));
        }
        for (size_t i = 0; i < y.size(); ++i) {
            const ld d = fx_val(y[i], ye) - yr[i];
            yn += d * d;
            yd += yr[i] * yr[i];
        }
        layer_curve[size_t(p)] = lden > 0 ? double(std::sqrt(lnum / lden)) : 0.0;
        worst_head_curve[size_t(p)] = worst;
        y_curve[size_t(p)] = yd > 0 ? double(std::sqrt(yn / yd)) : 0.0;
    }

    FILE* f = std::fopen((out + ".txt").c_str(), "w");
    FILE* c = std::fopen((out + ".curve.tsv").c_str(), "w");
    if (!f || !c) die("cannot write " + out);
    auto at = [&](const std::vector<double>& v, int p) { return p <= N ? v[size_t(p - 1)] : NAN; };
    auto line = [&](const char* who, int h, const std::vector<double>& v) {
        double worst = 0;
        int wp = 0, rises = 0;
        for (int p = 0; p < N; ++p) {
            if (v[size_t(p)] > worst) {
                worst = v[size_t(p)];
                wp = p + 1;
            }
            if (p > 0) rises += v[size_t(p)] >= v[size_t(p - 1)];
        }
        const Fit ft = fit(v);
        std::fprintf(f,
                     "%s %s head %d worst %.4g at %d e64 %.4g e256 %.4g e1024 %.4g e4096 %.4g slope %.5f at32k %.4g "
                     "nondecreasing %d of %d monotone %s",
                     name.c_str(), who, h, worst, wp, at(v, 64), at(v, 256), at(v, 1024), at(v, 4096), ft.slope,
                     ft.at32k, rises, N - 1, rises == N - 1 ? "yes" : "no");
        if (h >= 0)
            std::fprintf(f, " A_log %.6Lg dt_bias %.6Lg stalled_frac %.4g stalled_share %.4g",
                         f32_val(w.A_log[size_t(h)]), f32_val(w.dt_bias[size_t(h)]), stall_frac[size_t(h)],
                         stall_share[size_t(h)]);
        std::fprintf(f, "\n");
    };
    for (int h = 0; h < Hv; ++h) line("state", h, curve[size_t(h)]);
    line("state-layer", -1, layer_curve);
    line("output", -1, y_curve);
    std::fprintf(c, "pos\tlayer\tworst_head\toutput\n");
    for (int p = 0; p < N; ++p)
        std::fprintf(c, "%d\t%.6g\t%.6g\t%.6g\n", p + 1, layer_curve[size_t(p)], worst_head_curve[size_t(p)],
                     y_curve[size_t(p)]);
    std::fclose(f);
    std::fclose(c);
    return 0;
}

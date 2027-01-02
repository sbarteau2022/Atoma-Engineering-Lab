// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R and FX-A).
// No source counterpart. PROPOSED.
//
// The FX-3 twin (rt_fx_trig.h, rt_fx_attn.h) against the Rust, definitions and long double:
//  - the ported CORDIC equals om_fixed::cordic::sin_cos_pi bit for bit on the pinned vectors
//    (native/rt/tests/fx_cordic_vectors.txt, which crates/om-fixed/tests/fx_cordic_vectors.rs checks against the
//    Rust), and its table and gain are the Rust file's digits;
//  - the CORDIC at 2^60 and RoPE within stated bounds of long double; the frozen RoPE tables against their digest
//    and long double;
//  - attention within half a step plus a stated relative bound of long double softmax attention;
//  - split-invariance: every chunking, merged in any order, and the keys in any order, give the one-pass bits, and
//    the one-pass state equals an independent global (two-pass) construction of the buckets;
//  - batch and row invariance (other heads, paging, page size and block-table order change no bit), BAD
//    propagation, the named refusals, no float type in the shared text, and one digest over integer-only cases,
//    equal to fx_digests.txt's attn_cases line under every compiler.
#include "rt_fx_attn.h"
#include "tests/rt_test.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

typedef __int128 i128;

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int range(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }
    double normal() {
        const double u1 = (double(next() >> 11) + 0.5) / 9007199254740992.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

uint64_t fnv(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::string read_file(const char* path) {
    std::ifstream f(path);  // run from the repository root, as run_tests.sh does
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

const long double kPi = 3.141592653589793238462643383279502884L;

// A block fixed-point vector of v: top bit at 29.
int to_block(const std::vector<double>& v, int32_t* m) {
    double mx = 0;
    for (double x : v) mx = std::max(mx, std::fabs(x));
    if (mx == 0) {
        std::fill(m, m + v.size(), 0);
        return 0;
    }
    int e2 = 0;
    std::frexp(mx, &e2);
    const int e = e2 - 30;
    for (size_t i = 0; i < v.size(); ++i) m[i] = int32_t(std::llround(std::ldexp(v[i], -e)));
    return e;
}

int top_bit(const int32_t* m, int n) {
    int t = -1;
    for (int i = 0; i < n; ++i) t = std::max(t, rt::fx_msb_abs64(m[i]));
    return t;
}

// ---- The CORDIC port -------------------------------------------------------------------------------------------

std::vector<long long> rust_array(const std::string& src, const char* name) {
    std::vector<long long> out;
    size_t at = src.find(name);
    if (at == std::string::npos) return out;
    at = src.find('=', at);
    const size_t end = src.find("];", at);
    long long cur = 0;
    bool in = false;
    for (size_t i = at; i < end; ++i) {
        const char c = src[i];
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in = true;
        } else if (c != '_' && in) {
            out.push_back(cur);
            cur = 0;
            in = false;
        }
    }
    if (in) out.push_back(cur);
    return out;
}

RT_TEST(the_cordic_table_and_gain_are_the_rust_files_digits) {
    const std::string src = read_file("crates/om-fixed/src/cordic.rs");
    CHECK(!src.empty());
    const std::vector<long long> tab = rust_array(src, "pub const ATAN_PI");
    CHECK(tab.size() == 48);
    for (size_t i = 0; i < tab.size() && i < 48; ++i) CHECK(tab[i] == rtfx_atan_pi_tab[i]);
    CHECK(src.find("pub const CIRCULAR_GAIN: i128 = 700_114_967_507_363_238;") != std::string::npos);
    CHECK(std::string(rtfxt_source_text()).find("700114967507363238") != std::string::npos);
}

RT_TEST(the_ported_cordic_equals_the_rust_bit_for_bit) {
    std::ifstream f("native/rt/tests/fx_cordic_vectors.txt");
    CHECK(f.good());
    std::string line;
    int n = 0, bad = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        long long a = 0, s = 0, c = 0;
        if (std::sscanf(line.c_str(), "%lld %lld %lld", &a, &s, &c) != 3) {
            std::printf("  unparsed vector line: %s\n", line.c_str());
            CHECK(false);
            continue;
        }
        rtfx_i64 gs = 0, gc = 0;
        rtfx_sin_cos_pi_q31(a, &gs, &gc);
        if (gs != s || gc != c) {
            if (bad++ < 5)
                std::printf("  angle %lld: port (%lld, %lld) rust (%lld, %lld)\n", a, (long long)gs, (long long)gc, s,
                            c);
        }
        ++n;
    }
    std::printf("  %d Rust vectors, %d differ\n", n, bad);
    CHECK(n == 2151);
    CHECK(bad == 0);
}

RT_TEST(the_cordic_at_2_to_the_60_is_within_its_bound) {
    Rng r{101};
    long double worst = 0;
    for (int i = 0; i < 400000; ++i) {
        rtfx_i64 z = rtfx_i64(r.next() & ((uint64_t(1) << 61) - 1)) - (rtfx_i64(1) << 60);  // [-2^60, 2^60)
        if (i < 64) z = (rtfx_i64(i) - 32) << 55;                                              // the sixteenths
        rtfx_i64 s = 0, c = 0;
        rtfx_sincos_pi60(z, &s, &c);
        const long double ang = kPi * std::ldexp((long double)z, -60);
        worst = std::max(worst, std::fabs(std::ldexp((long double)s, -60) - std::sin(ang)));
        worst = std::max(worst, std::fabs(std::ldexp((long double)c, -60) - std::cos(ang)));
    }
    std::printf("  sin/cos at 2^60: worst |error| %.3Lg (bound 2^-44 = %.3g)\n", worst, std::ldexp(1.0, -44));
    CHECK(worst < std::ldexp(1.0L, -44));
    // The exact angles.
    rtfx_i64 s = 0, c = 0;
    rtfx_sincos_pi60(0, &s, &c);
    CHECK(s == 0 && c == (rtfx_i64(1) << 60));
    rtfx_sincos_pi60(rtfx_i64(1) << 59, &s, &c);
    CHECK(s == (rtfx_i64(1) << 60) && c == 0);
    rtfx_sincos_pi60(-(rtfx_i64(1) << 60), &s, &c);
    CHECK(s == 0 && c == -(rtfx_i64(1) << 60));
}

// ---- FX-R ------------------------------------------------------------------------------------------------------

RT_TEST(the_rope_tables_are_the_committed_ones_and_near_long_double) {
    const rtfx_u64 thetas[RTFX_ROPE_CONFIGS] = {RTFX_ROPE_THETA_VALUES};
    const int dims[RTFX_ROPE_CONFIGS] = {RTFX_ROPE_DIMS_VALUES};
    uint64_t h = 0xcbf29ce484222325ULL;
    long double worst = 0;
    for (int c = 0; c < RTFX_ROPE_CONFIGS; ++c) {
        const rtfx_u64* ift = nullptr;
        CHECK(rt::fx_rope_table(thetas[c], dims[c], &ift).empty());
        h = fnv(fnv(h, thetas[c]), uint64_t(dims[c]));
        for (int i = 0; i < dims[c] / 2; ++i) {
            h = fnv(h, ift[i]);
            const long double want =
                std::pow((long double)thetas[c], -(long double)(2 * i) / dims[c]) / kPi * std::ldexp(1.0L, 62);
            worst = std::max(worst, std::fabs((long double)ift[i] - want));
        }
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h);
    std::printf("  rope table digest %s, worst |table - long double| %.3Lg units of 2^-62\n", hex, worst);
    CHECK(std::string(hex) == RTFX_ROPE_DIGEST_TEXT);
    CHECK(read_file("native/rt/fx_digests.txt").find(std::string("rope_ift ") + RTFX_ROPE_DIGEST_TEXT) !=
          std::string::npos);
    // On 80-bit x86 long double (LDBL_MANT_DIG >= 64), pow() is within 2 units of 2^-62.
    // On 64-bit arm64 long double (LDBL_MANT_DIG == 53), double rounding at 2^60 is 256 units of 2^-62;
    // the exact 62-bit table bits are already pinned by RTFX_ROPE_DIGEST_TEXT above.
    const long double table_tol = LDBL_MANT_DIG >= 64 ? 2.0L : std::ldexp(2.0L, 62 - LDBL_MANT_DIG);
    CHECK(worst < table_tol);
    // The first frozen pair is Qwen3.5-0.8B's: theta 1e7, 64 rotated dims.
    CHECK(thetas[0] == 10000000 && dims[0] == 64);
}

RT_TEST(rope_refuses_by_name) {
    rt::FxRope r;
    CHECK(rt::fx_rope_spec(256, 64, false, f32_bits(1e7f), r).empty() && r.ift != nullptr);
    std::string w = rt::fx_rope_spec(256, 64, false, f32_bits(1e6f), r);
    CHECK(w.find("no frozen inverse-frequency table") != std::string::npos);
    std::printf("  %s\n", w.c_str());
    CHECK(rt::fx_rope_spec(256, 63, false, f32_bits(1e7f), r).find("not even") != std::string::npos);
    CHECK(rt::fx_rope_spec(64, 128, false, f32_bits(1e4f), r).find("at most head_dim") != std::string::npos);
    CHECK(rt::fx_rope_spec(1024, 64, false, f32_bits(1e7f), r).find("head_dim 1024") != std::string::npos);
    CHECK(rt::fx_rope_spec(256, 64, false, f32_bits(10000.5f), r).find("not an integer") != std::string::npos);
    CHECK(rt::fx_rope_spec(256, 64, false, f32_bits(-1e7f), r).find("not a positive") != std::string::npos);
    CHECK(rt::fx_rope_spec(256, 64, false, 0x7fc00000u, r).find("not a positive") != std::string::npos);
}

// RoPE of xm 2^xe in long double, both pair layouts, the dims past rope_dims passed through.
std::vector<long double> rope_ref(const rt::FxRope& spec, const std::vector<int32_t>& xm, int xe, int D, int rd,
                                  bool inter, long double theta, long long pos) {
    std::vector<long double> y(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) y[size_t(i)] = std::ldexp((long double)xm[size_t(i)], xe);
    for (int i = 0; i < rd / 2; ++i) {
        const int a = inter ? 2 * i : i, b = inter ? 2 * i + 1 : i + rd / 2;
        long double ang;
        if constexpr (LDBL_MANT_DIG >= 64) {
            ang = (long double)pos * std::pow(theta, -(long double)(2 * i) / rd);
        } else {
            // 53-bit long double (arm64) loses ~31 bits of phase at pos ~ 2^31; reduce exact 62-bit
            // turns mod 2 in 128-bit integer arithmetic so the CORDIC/scaling bound stays tight.
            const unsigned __int128 prod = (unsigned __int128)(uint64_t)pos * (unsigned __int128)spec.ift[i];
            const uint64_t rem = (uint64_t)(prod & ((1ULL << 63) - 1));
            ang = std::ldexp((long double)rem, -62) * kPi;
        }
        const long double c = std::cos(ang), s = std::sin(ang);
        const long double x0 = std::ldexp((long double)xm[size_t(a)], xe), x1 = std::ldexp((long double)xm[size_t(b)], xe);
        y[size_t(a)] = x0 * c - x1 * s;
        y[size_t(b)] = x0 * s + x1 * c;
    }
    return y;
}

RT_TEST(rope_is_within_half_a_step_and_its_stated_error) {
    Rng r{103};
    const struct {
        float theta;
        int D, rd;
    } cfg[] = {{1e7f, 256, 64}, {1e4f, 64, 64}, {1e4f, 128, 128}, {1e6f, 128, 128}, {5e5f, 128, 128}, {1e4f, 256, 256}};
    long double worst = 0;
    for (int t = 0; t < 1200; ++t) {
        const auto& c = cfg[t % 6];
        const bool inter = (t / 6) % 2 == 1;
        rt::FxRope spec;
        CHECK(rt::fx_rope_spec(c.D, c.rd, inter, f32_bits(c.theta), spec).empty());
        std::vector<double> x(static_cast<size_t>(c.D));
        for (auto& v : x) {
            const double g = r.normal();  // one draw a statement
            v = g * ((r.next() % 50) == 0 ? 30.0 : 1.0);
        }
        std::vector<int32_t> xm(static_cast<size_t>(c.D)), ym(static_cast<size_t>(c.D));
        const int xe = to_block(x, xm.data()) + r.range(-40, 40);
        const long long pos = t % 5 == 0 ? (long long)(r.next() % (1ull << 31)) : (long long)(r.next() % (1u << 20));
        int32_t ye = 0;
        rt::fx_rope(spec, xm.data(), xe, uint32_t(pos), ym.data(), &ye);
        const int tb = top_bit(ym.data(), c.D);
        CHECK(tb == 29 || tb == 30);
        const std::vector<long double> want = rope_ref(spec, xm, xe, c.D, c.rd, inter, (long double)c.theta, pos);
        long double xmax = 0;
        for (int32_t v : xm) xmax = std::max(xmax, std::fabs(std::ldexp((long double)v, xe)));
        const long double step = std::ldexp(1.0L, ye);
        for (int i = 0; i < c.D; ++i) {
            const long double beyond = std::fabs(std::ldexp((long double)ym[size_t(i)], ye) - want[size_t(i)]) - step / 2;
            // The stated bound: (pos + 2) 2^-61 pi (the table's and the angle's roundings) + 2^-43 (the CORDIC and
            // long double's own angle), relative to the vector's largest |x|.
            const long double bound = ((long double)(pos + 2) * std::ldexp(1.0L, -61) * kPi + std::ldexp(1.0L, -43)) * xmax;
            if (beyond > 0) worst = std::max(worst, beyond / bound);
        }
    }
    std::printf("  rope: worst error beyond half a step, as a fraction of the stated bound: %.3Lg\n", worst);
    CHECK(worst <= 1.0L);
    // Position 0 is the identity, exactly; BAD propagates.
    rt::FxRope spec;
    CHECK(rt::fx_rope_spec(256, 64, false, f32_bits(1e7f), spec).empty());
    std::vector<int32_t> xm(256), ym(256);
    for (auto& v : xm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
    xm[3] = (1 << 29);
    int32_t ye = 0;
    rt::fx_rope(spec, xm.data(), -7, 0, ym.data(), &ye);
    CHECK(ye == -7 && ym == xm);
    rt::fx_rope(spec, xm.data(), RTFX_BAD, 5, ym.data(), &ye);
    CHECK(ye == RTFX_BAD && top_bit(ym.data(), 256) < 0);
}

// ---- FX-A ------------------------------------------------------------------------------------------------------

// A contiguous KV for tests, as FX KV pages: page_tokens, the pages in a scattered order given by a permutation.
struct TestKv {
    rt::FxKvLayout L;
    std::vector<int32_t> pool;
    std::vector<uint32_t> table;
    rt::FxKvView view() const {
        rt::FxKvView v;
        v.pool = pool.data();
        v.block_table = table.data();
        v.L = L;
        return v;
    }
};

// K rows km [n][Hkv][D] with ke [n][Hkv], V the same.
struct KvData {
    int n = 0, Hkv = 0, D = 0;
    std::vector<int32_t> km, vm, ke, ve;
};

TestKv page_kv(const KvData& d, uint32_t page_tokens, Rng& r, uint64_t pad) {
    TestKv t;
    t.L.page_tokens = page_tokens;
    t.L.kv_heads = uint32_t(d.Hkv);
    t.L.head_dim = uint32_t(d.D);
    t.L.base = pad;
    t.L.page_words = pad + t.L.slot_words() + pad;
    const uint32_t pages = uint32_t((d.n + page_tokens - 1) / page_tokens);
    t.table.resize(pages);
    for (uint32_t i = 0; i < pages; ++i) t.table[i] = i;
    for (uint32_t i = pages; i > 1; --i) std::swap(t.table[i - 1], t.table[r.next() % i]);  // a scattered order
    t.pool.assign(size_t(pages) * t.L.page_words, int32_t(0x5a5a5a5a));                    // junk between slots
    for (int tok = 0; tok < d.n; ++tok)
        for (int h = 0; h < d.Hkv; ++h) {
            const size_t row = (size_t(tok) * d.Hkv + h);
            rt::fx_kv_write(t.pool.data(), t.L, t.table[tok / page_tokens], tok % page_tokens, 0, h, &d.km[row * d.D],
                            d.ke[row]);
            rt::fx_kv_write(t.pool.data(), t.L, t.table[tok / page_tokens], tok % page_tokens, 1, h, &d.vm[row * d.D],
                            d.ve[row]);
        }
    return t;
}

// Random K and V: amp sets the score spread; V rows carry their own exponents spread over vspread binades, with a
// few zero rows.
KvData random_kv(Rng& r, int n, int Hkv, int D, double amp, int vspread) {
    KvData d;
    d.n = n;
    d.Hkv = Hkv;
    d.D = D;
    d.km.resize(size_t(n) * Hkv * D);
    d.vm.resize(d.km.size());
    d.ke.resize(size_t(n) * Hkv);
    d.ve.resize(d.ke.size());
    std::vector<double> x(static_cast<size_t>(D));
    for (int row = 0; row < n * Hkv; ++row) {
        for (auto& v : x) {
            const double g = r.normal();
            v = g * amp * ((r.next() % 64) == 0 ? 8.0 : 1.0);
        }
        d.ke[size_t(row)] = to_block(x, &d.km[size_t(row) * D]);
        const double vs = std::ldexp(1.0, vspread > 0 ? r.range(-vspread, vspread) : 0);
        for (auto& v : x) v = r.normal() * vs;
        if (r.next() % 40 == 0) std::fill(x.begin(), x.end(), 0.0);
        d.ve[size_t(row)] = to_block(x, &d.vm[size_t(row) * D]);
    }
    return d;
}

// Long double softmax attention of one head over the integer inputs.
std::vector<long double> attn_ref(const int32_t* q, int qe, const KvData& d, int g, int n, long double scale) {
    const int D = d.D;
    std::vector<long double> s(static_cast<size_t>(n));
    long double mx = -1e300L;
    for (int t = 0; t < n; ++t) {
        i128 dot = 0;
        const size_t row = size_t(t) * d.Hkv + g;
        for (int i = 0; i < D; ++i) dot += i128(int64_t(q[i]) * int64_t(d.km[row * D + i]));
        s[size_t(t)] = std::ldexp((long double)dot, qe + d.ke[row]) * scale;
        mx = std::max(mx, s[size_t(t)]);
    }
    std::vector<long double> y(static_cast<size_t>(D), 0.0L);
    long double z = 0;
    for (int t = 0; t < n; ++t) {
        const long double w = std::exp(s[size_t(t)] - mx);
        z += w;
        const size_t row = size_t(t) * d.Hkv + g;
        for (int i = 0; i < D; ++i) y[size_t(i)] += w * std::ldexp((long double)d.vm[row * D + i], d.ve[row]);
    }
    for (auto& v : y) v /= z;
    return y;
}

RT_TEST(attention_is_within_half_a_step_and_its_stated_error) {
    Rng r{107};
    long double worst = 0, worst_steps = 0;
    int dropped_cases = 0;
    for (int t = 0; t < 160; ++t) {
        const int D = t % 2 ? 256 : 64, Hkv = 2, Hq = 8;
        const int n = t % 7 == 0 ? 1 : r.range(2, 400);
        const double amp = t % 4 == 0 ? 6.0 : (t % 4 == 1 ? 1.0 : 2.5);  // up to very sharp attention
        const KvData d = random_kv(r, n, Hkv, D, amp, t % 3 == 0 ? 0 : 20);
        const float scale = t % 3 == 2 ? 0.0883883476f : 1.0f / std::sqrt(float(D));
        rt::FxAttnScale sc;
        CHECK(rt::fx_attn_scale(f32_bits(scale), sc).empty());
        std::vector<int32_t> qm(size_t(Hq) * D), qe(static_cast<size_t>(Hq)), ym(qm.size()), ye(qe.size());
        std::vector<double> x(static_cast<size_t>(D));
        for (int h = 0; h < Hq; ++h) {
            for (auto& v : x) v = r.normal() * amp;
            qe[size_t(h)] = to_block(x, &qm[size_t(h) * D]);
        }
        TestKv kv = page_kv(d, uint32_t(1u << r.range(0, 5)), r, uint64_t(r.range(0, 3)));
        CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), kv.view(), n, ym.data(), ye.data()).empty());
        for (int h = 0; h < Hq; ++h) {
            const int g = h / (Hq / Hkv);
            const std::vector<long double> want = attn_ref(&qm[size_t(h) * D], qe[size_t(h)], d, g, n, scale);
            long double vmax = 0;
            for (int tok = 0; tok < n; ++tok) {
                const size_t row = size_t(tok) * Hkv + g;
                for (int i = 0; i < D; ++i)
                    vmax = std::max(vmax, std::fabs(std::ldexp((long double)d.vm[row * D + i], d.ve[row])));
            }
            const int tb = top_bit(&ym[size_t(h) * D], D);
            CHECK(tb == 29 || tb == 30 || tb < 0);
            const long double step = std::ldexp(1.0L, ye[size_t(h)]);
            for (int i = 0; i < D; ++i) {
                const long double got = std::ldexp((long double)ym[size_t(h) * D + i], ye[size_t(h)]);
                const long double err = std::fabs(got - want[size_t(i)]);
                worst_steps = std::max(worst_steps, err / step);
                const long double beyond = err - step / 2;
                if (beyond > 0) worst = std::max(worst, beyond / vmax);
            }
        }
        dropped_cases += amp >= 6.0;
    }
    std::printf("  attention: worst error beyond half a step %.3Lg of max |v| (bound 2^-31 = %.3g); worst %.3Lg steps; "
                "%d sharp cases\n",
                worst, std::ldexp(1.0, -31), worst_steps, dropped_cases);
    CHECK(worst < std::ldexp(1.0L, -31));
}

// Feeds a state with keys [b, e) of the scores and V rows.
struct Keys {
    int D = 0;
    std::vector<int64_t> u;
    std::vector<int32_t> vm, ve;
};
void feed(rt::FxSmx& s, const Keys& k, const std::vector<int>& order, size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
        const int t = order[i];
        rt::fx_smx_add(s, k.u[size_t(t)], &k.vm[size_t(t) * k.D], k.ve[size_t(t)]);
    }
}
bool same_state(const rt::FxSmx& a, const rt::FxSmx& b) {
    if (a.bad != b.bad || a.kz != b.kz || a.kn != b.kn) return false;
    for (int i = 0; i < 3; ++i)
        if (!rtfx_eq(a.z[i], b.z[i])) return false;
    for (size_t i = 0; i < a.n.size(); ++i)
        if (!rtfx_eq(a.n[i], b.n[i])) return false;
    return true;
}

// Keys with scores spread over hundreds of binades (so the 64-binade window drops terms), V exponents over 80.
Keys wide_keys(Rng& r, int n, int D) {
    Keys k;
    k.D = D;
    for (int t = 0; t < n; ++t) {
        const int64_t whole = r.range(-260, 40), frac = int64_t(r.next() & 0xffffffffu);
        k.u.push_back(whole * (int64_t(1) << 32) + frac);
        for (int i = 0; i < D; ++i) k.vm.push_back(int32_t(r.next() % (1u << 30)) - (1 << 29));
        if (r.next() % 25 == 0) std::fill(k.vm.end() - D, k.vm.end(), 0);
        k.ve.push_back(r.range(-80, 0));
    }
    return k;
}

RT_TEST(softermax_is_split_invariant_and_equals_its_global_definition) {
    Rng r{109};
    int chunkings = 0, dropped = 0;
    for (int t = 0; t < 120; ++t) {
        const int n = r.range(1, 300), D = t % 2 ? 16 : 5;
        const Keys k = wide_keys(r, n, D);
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[size_t(i)] = i;
        rt::FxSmx one;
        rt::fx_smx_init(one, D);
        feed(one, k, order, 0, size_t(n));
        // The global definition, built directly: the maxima first, then every kept term into its bucket.
        rt::FxSmx g;
        rt::fx_smx_init(g, D);
        g.kz = rt::kFxSmxEmpty;
        g.kn = rt::kFxSmxEmpty;
        for (int i = 0; i < n; ++i) {
            const int64_t fu = k.u[size_t(i)] >> 32;
            g.kz = std::max(g.kz, fu >> 5);
            bool any = false;
            for (int j = 0; j < D; ++j) any = any || k.vm[size_t(i) * D + j] != 0;
            if (any) g.kn = std::max(g.kn, (fu + k.ve[size_t(i)]) >> 5);
        }
        for (int i = 0; i < n; ++i) {
            const int64_t fu = k.u[size_t(i)] >> 32;
            const uint64_t w = rtfx_attn_w40(k.u[size_t(i)]);
            const int64_t dz = g.kz - (fu >> 5);
            if (dz <= 2) g.z[dz] = rtfx_add(g.z[dz], rtfx_shl(rtfx_mk(0, w), int(fu & 31)));
            const int64_t b = fu + k.ve[size_t(i)], dn = g.kn - (b >> 5);
            if (dn > 2) {
                ++dropped;
                continue;
            }
            for (int j = 0; j < D; ++j) {
                const int32_t v = k.vm[size_t(i) * D + j];
                if (v != 0) g.n[size_t(j) * 3 + dn] = rtfx_add(g.n[size_t(j) * 3 + dn], rtfx_shl(rtfx_mul_i64(int64_t(w), v), int(b & 31)));
            }
        }
        CHECK(same_state(one, g));
        std::vector<int32_t> y1(static_cast<size_t>(D)), y2(static_cast<size_t>(D));
        int32_t e1 = 0, e2 = 0;
        CHECK(rt::fx_smx_finish(one, y1.data(), &e1).empty());
        // Every chunking: random cut points, the parts merged in a random order of random pairs.
        for (int c = 0; c < 12; ++c, ++chunkings) {
            std::vector<int> ord = order;
            if (c % 3 == 2)
                for (int i = n; i > 1; --i) std::swap(ord[size_t(i - 1)], ord[r.next() % uint64_t(i)]);  // key order too
            std::vector<size_t> cuts{0, size_t(n)};
            const int ncut = c == 0 ? 0 : r.range(1, std::min(n, 40));
            for (int i = 0; i < ncut; ++i) cuts.push_back(r.next() % size_t(n + 1));
            std::sort(cuts.begin(), cuts.end());
            std::vector<rt::FxSmx> parts;
            for (size_t i = 0; i + 1 < cuts.size(); ++i) {
                rt::FxSmx p;
                rt::fx_smx_init(p, D);
                feed(p, k, ord, cuts[i], cuts[i + 1]);
                parts.push_back(p);
            }
            while (parts.size() > 1) {
                const size_t a = r.next() % parts.size();
                size_t b = r.next() % (parts.size() - 1);
                if (b >= a) ++b;
                rt::fx_smx_merge(parts[a], parts[b]);
                parts.erase(parts.begin() + long(b));
            }
            CHECK(same_state(parts[0], one));
            CHECK(rt::fx_smx_finish(parts[0], y2.data(), &e2).empty());
            CHECK(e1 == e2 && y1 == y2);
        }
    }
    std::printf("  %d chunkings equal to the one-pass bits; %d terms dropped by the window\n", chunkings, dropped);
    CHECK(dropped > 100);
}

RT_TEST(the_192_bit_rounding_meets_an_independent_reference) {
    // Reference: the bucket sum as 32-bit limbs (the shifts are whole limbs), then the magnitude, its top bit and a
    // ties-to-even rounding to `keep` bits, by hand.
    Rng r{113};
    for (int i = 0; i < 200000; ++i) {
        rtfx_u128 b[3];
        for (auto& v : b) {
            const int bits = r.range(0, 126);
            const uint64_t hi = bits > 64 ? (r.next() & ((uint64_t(1) << (bits - 64)) - 1)) : 0;
            const uint64_t lo = bits >= 64 ? r.next() : (bits == 0 ? 0 : r.next() & ((uint64_t(1) << bits) - 1));
            v = rtfx_mk(hi, lo);
            if (r.next() & 1) v = rtfx_neg(v);
        }
        const int keep = i % 2 ? 126 : 62;
        // limbs: 8 x 32 bits, two's complement
        uint32_t L[8] = {0};
        for (int k = 0; k < 3; ++k) {
            const int sh = 2 - k;  // b[0] << 64, b[1] << 32, b[2]
            const bool neg = rtfx_is_neg(b[k]);
            uint32_t w[8];
            for (int j = 0; j < 8; ++j) w[j] = neg ? 0xffffffffu : 0;
            const uint32_t src[4] = {uint32_t(b[k].lo), uint32_t(b[k].lo >> 32), uint32_t(b[k].hi), uint32_t(b[k].hi >> 32)};
            for (int j = 0; j < 8; ++j) {
                const int s = j - sh;
                if (s >= 0 && s < 4) w[j] = src[s];
                else if (s < 0) w[j] = 0;
            }
            uint64_t carry = 0;
            for (int j = 0; j < 8; ++j) {
                const uint64_t t = uint64_t(L[j]) + w[j] + carry;
                L[j] = uint32_t(t);
                carry = t >> 32;
            }
        }
        const bool neg = (L[7] >> 31) != 0;
        if (neg) {
            uint64_t carry = 1;
            for (auto& v : L) {
                const uint64_t t = uint64_t(~v) + carry;
                v = uint32_t(t);
                carry = t >> 32;
            }
        }
        int msb = -1;
        for (int j = 255; j >= 0; --j)
            if ((L[j / 32] >> (j % 32)) & 1) {
                msb = j;
                break;
            }
        const int s = std::max(0, msb - keep + 1);
        auto bit = [&](int j) { return j >= 0 && j < 256 && ((L[j / 32] >> (j % 32)) & 1); };
        unsigned __int128 q = 0;
        for (int j = 127; j >= 0; --j) q = (q << 1) | unsigned(bit(j + s));
        bool sticky = false;
        for (int j = 0; j < s - 1; ++j) sticky = sticky || bit(j);
        if (s > 0 && bit(s - 1) && (sticky || (q & 1))) q += 1;
        rtfx_u192 A = rtfx_smx_sum(b[0], b[1], b[2]);
        CHECK(rtfx_is_neg192(A) == neg);
        if (neg) A = rtfx_neg192(A);
        CHECK(rtfx_msb192(A) == msb);
        int32_t got_s = -1;
        const rtfx_u128 got = rtfx_round192(A, keep, &got_s);
        if (got_s != s || got.lo != uint64_t(q) || got.hi != uint64_t(q >> 64)) {
            CHECK(false);
            break;
        }
    }
}

RT_TEST(attention_is_row_head_and_paging_invariant) {
    Rng r{127};
    for (int t = 0; t < 30; ++t) {
        const int D = 64, Hkv = 2, Hq = 6, n = r.range(1, 150);
        const KvData d = random_kv(r, n, Hkv, D, 2.0, 10);
        rt::FxAttnScale sc;
        CHECK(rt::fx_attn_scale(f32_bits(0.125f), sc).empty());
        std::vector<int32_t> qm(size_t(Hq) * D), qe(static_cast<size_t>(Hq)), y0(qm.size()), e0(qe.size());
        std::vector<double> x(static_cast<size_t>(D));
        for (int h = 0; h < Hq; ++h) {
            for (auto& v : x) v = r.normal() * 2.0;
            qe[size_t(h)] = to_block(x, &qm[size_t(h) * D]);
        }
        const TestKv a = page_kv(d, 16, r, 0);
        CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), n, y0.data(), e0.data()).empty());
        // Another page size, another block-table order, padding between slots, chunked: the same bits.
        for (uint32_t P : {1u, 3u, 32u, 256u}) {
            const TestKv b = page_kv(d, P, r, 5);
            std::vector<int32_t> y1(qm.size()), e1(qe.size());
            CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), b.view(), n, y1.data(), e1.data(),
                                   r.range(0, n))
                      .empty());
            CHECK(y1 == y0 && e1 == e0);
        }
        // The other heads' queries change no bit of a head (row and head independence), including a BAD one.
        std::vector<int32_t> q2 = qm, qe2 = qe, y2(qm.size()), e2(qe.size());
        for (int h = 1; h < Hq; ++h) {
            for (int i = 0; i < D; ++i) q2[size_t(h) * D + i] = int32_t(r.next() % (1u << 30)) - (1 << 29);
            qe2[size_t(h)] = h == 3 ? RTFX_BAD : r.range(-50, 50);
        }
        CHECK(rt::fx_attention(Hq, Hkv, D, sc, q2.data(), qe2.data(), a.view(), n, y2.data(), e2.data()).empty());
        CHECK(std::equal(y2.begin(), y2.begin() + D, y0.begin()) && e2[0] == e0[0]);
        CHECK(e2[3] == RTFX_BAD && top_bit(&y2[3 * D], D) < 0);
        // A batch of query rows (a prefill's positions, each over its own prefix) gives each row's bits alone.
        const int rows = std::min(n, 4);
        for (int row = 0; row < rows; ++row) {
            const long long ctx = n - row;
            std::vector<int32_t> yb(qm.size()), eb(qe.size()), ya(qm.size()), ea(qe.size());
            CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), ctx, yb.data(), eb.data(), 7).empty());
            CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), ctx, ya.data(), ea.data()).empty());
            CHECK(ya == yb && ea == eb);
        }
    }
}

RT_TEST(bad_inputs_propagate_by_head) {
    Rng r{131};
    const int D = 32, Hkv = 2, Hq = 4, n = 20;
    KvData d = random_kv(r, n, Hkv, D, 1.0, 4);
    rt::FxAttnScale sc;
    CHECK(rt::fx_attn_scale(f32_bits(0.17677669f), sc).empty());
    std::vector<int32_t> qm(size_t(Hq) * D), qe(static_cast<size_t>(Hq)), y(qm.size()), e(qe.size());
    for (auto& v : qm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
    for (auto& v : qe) v = -30;
    // A BAD K row of KV head 1 at token 7: heads 2 and 3 are BAD, heads 0 and 1 are not.
    d.ke[7 * Hkv + 1] = RTFX_BAD;
    TestKv a = page_kv(d, 8, r, 0);
    CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), n, y.data(), e.data()).empty());
    CHECK(e[0] != RTFX_BAD && e[1] != RTFX_BAD && e[2] == RTFX_BAD && e[3] == RTFX_BAD);
    CHECK(top_bit(&y[2 * D], 2 * D) < 0);
    // A BAD V row of KV head 0 past the context changes nothing; inside it, heads 0 and 1 go BAD.
    d.ke[7 * Hkv + 1] = -30;
    d.ve[15 * Hkv + 0] = RTFX_BAD;
    a = page_kv(d, 8, r, 0);
    CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), 15, y.data(), e.data()).empty());
    CHECK(e[0] != RTFX_BAD && e[2] != RTFX_BAD);
    CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), a.view(), 16, y.data(), e.data()).empty());
    CHECK(e[0] == RTFX_BAD && e[1] == RTFX_BAD && e[2] != RTFX_BAD);
    // A BAD state merged into a good one is BAD.
    rt::FxSmx s1, s2;
    rt::fx_smx_init(s1, D);
    rt::fx_smx_init(s2, D);
    rt::fx_smx_add(s1, 5, &qm[0], -3);
    rt::fx_smx_add(s2, 5, &qm[0], RTFX_BAD);
    rt::fx_smx_merge(s1, s2);
    int32_t ye = 0;
    CHECK(rt::fx_smx_finish(s1, y.data(), &ye).empty() && ye == RTFX_BAD);
    // The gate: a BAD head or a BAD gate makes the vector BAD.
    std::vector<int32_t> g(size_t(Hq) * D, 1 << 28), o(g.size()), eh{-30, RTFX_BAD, -30, -30};
    int32_t oe = 0;
    rt::fx_attn_gate(y.data(), eh.data(), Hq, D, g.data(), -29, o.data(), &oe);
    CHECK(oe == RTFX_BAD && top_bit(o.data(), Hq * D) < 0);
    eh[1] = -30;
    rt::fx_attn_gate(y.data(), eh.data(), Hq, D, g.data(), RTFX_BAD, o.data(), &oe);
    CHECK(oe == RTFX_BAD);
}

RT_TEST(attention_refuses_by_name) {
    rt::FxAttnScale sc;
    CHECK(rt::fx_attn_scale(0u, sc).find("attn_scale") != std::string::npos);
    CHECK(rt::fx_attn_scale(f32_bits(-0.125f), sc).find("not a positive") != std::string::npos);
    CHECK(rt::fx_attn_scale(0x7f800000u, sc).find("not a positive") != std::string::npos);
    CHECK(rt::fx_attn_scale(0x7fc00000u, sc).find("not a positive") != std::string::npos);
    CHECK(rt::fx_attn_scale(1u, sc).find("not a positive") != std::string::npos);  // subnormal
    CHECK(rt::fx_attn_scale(f32_bits(0.125f), sc).empty());
    CHECK(rt::fx_attn_refusal(6, 4, 64, 10).find("multiple of kv_heads") != std::string::npos);
    CHECK(rt::fx_attn_refusal(8, 2, 0, 10).find("head_dim 0") != std::string::npos);
    CHECK(rt::fx_attn_refusal(8, 2, 513, 10).find("exact score bound") != std::string::npos);
    CHECK(rt::fx_attn_refusal(8, 2, 64, 0).find("at least one") != std::string::npos);
    CHECK(rt::fx_attn_refusal(8, 2, 64, 1ll << 24).find("exact-sum bound") != std::string::npos);
    CHECK(rt::fx_attn_refusal(8, 2, 512, (1ll << 24) - 1).empty());
    rt::FxSmx s;
    rt::fx_smx_init(s, 4);
    int32_t y[4], e = 0;
    CHECK(rt::fx_smx_finish(s, y, &e).find("saw no key") != std::string::npos);
    rt::FxKvLayout L;
    L.page_tokens = 4;
    L.kv_heads = 1;
    L.head_dim = 8;
    L.page_words = 10;
    CHECK(rt::fx_kv_refusal(L).find("below the slot's end") != std::string::npos);
    // The view's layout must be the attention's.
    std::vector<int32_t> pool(1000, 0), qm(16, 0), qe(2, 0), ym(16), ye(2);
    std::vector<uint32_t> table{0};
    L.page_words = L.slot_words();
    rt::FxKvView v;
    v.pool = pool.data();
    v.block_table = table.data();
    v.L = L;
    CHECK(rt::fx_attention(2, 1, 4, sc, qm.data(), qe.data(), v, 2, ym.data(), ye.data()).find("head_dim differs") !=
          std::string::npos);
    // The FX KV page is 2 + 2/head_dim times bf16's bytes.
    CHECK(rt::fx_kv_slot_bytes(16, 2, 256) * 256 == rt::bf16_kv_slot_bytes(16, 2, 256) * 2 * 257);
}

RT_TEST(the_gate_is_within_half_a_step_and_the_sigmoid_error) {
    Rng r{137};
    long double worst = 0;
    for (int t = 0; t < 100; ++t) {
        const int heads = 8, D = 64;
        std::vector<int32_t> ym(size_t(heads) * D), ye(static_cast<size_t>(heads)), gm(ym.size()), om(ym.size());
        for (auto& v : ym) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
        for (auto& v : ye) v = r.range(-45, -15);
        for (auto& v : gm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
        const int ge = r.range(-33, -26);
        int32_t oe = 0;
        rt::fx_attn_gate(ym.data(), ye.data(), heads, D, gm.data(), ge, om.data(), &oe);
        CHECK(top_bit(om.data(), heads * D) == 29 || top_bit(om.data(), heads * D) == 30);
        for (size_t i = 0; i < ym.size(); ++i) {
            const long double y = std::ldexp((long double)ym[i], ye[i / D]), g = std::ldexp((long double)gm[i], ge);
            const long double want = y / (1.0L + std::exp(-g));
            const long double beyond = std::fabs(std::ldexp((long double)om[i], oe) - want) - std::ldexp(1.0L, oe) / 2;
            if (beyond > 0) worst = std::max(worst, beyond / std::fabs(y));
        }
    }
    std::printf("  gate: worst error beyond half a step %.3Lg of |y| (sigmoid bound 2^-34 = %.3g)\n", worst,
                std::ldexp(1.0, -34));
    CHECK(worst < std::ldexp(1.0L, -34));
}

RT_TEST(no_float_type_appears_in_the_shared_text) {
    for (const char* t : {rtfxt_source_text(), rtfxa_source_text()}) {
        const std::string s(t);
        for (const char* word : {"float", "half", "double", "bfloat"}) CHECK(s.find(word) == std::string::npos);
    }
    const std::string h = std::string(rtfx_metal_header()) + rtfxo_metal_header() + rtfxt_metal_header() +
                          rtfxa_metal_header();
    size_t bad = 0;
    for (size_t at = h.find("#define"); at != std::string::npos; at = h.find("#define", at + 1))
        bad += at != 0 && h[at - 1] != '\n';
    CHECK(bad == 0);
    CHECK(h.back() == '\n');
    CHECK(std::string(rtfxt_metal_header()).find("thread rtfx_i64*") != std::string::npos);
    CHECK(std::string(rtfxa_metal_header()).find("thread rtfx_u128*") != std::string::npos);
}

// One FNV-1a digest over fixed cases drawn from integers only (no libm), the same under every compiler and flag set.
RT_TEST(the_digest_of_the_fixed_cases) {
    Rng r{139};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t raw = r.next();
        rtfx_i64 s = 0, c = 0;
        rtfx_sin_cos_pi_q31(rtfx_i64(raw), &s, &c);
        h = fnv(fnv(h, uint64_t(s)), uint64_t(c));
        const uint32_t pos = uint32_t(r.next());
        const uint64_t ift = r.next() >> 3;
        rtfx_sincos_pi60(rtfx_rope_z60(pos, ift), &s, &c);
        h = fnv(fnv(h, uint64_t(s)), uint64_t(c));
        const int64_t dot_hi = int64_t(r.next() % 64) - 32;
        const uint64_t dot_lo = r.next();
        const int sh = int(r.next() % 120) - 100;
        h = fnv(h, uint64_t(rtfx_attn_u(rtfx_mk(uint64_t(dot_hi), dot_lo), (r.next() >> 12) | (1ull << 51), sh)));
    }
    // RoPE on fixed vectors, both layouts.
    for (int t = 0; t < 16; ++t) {
        rt::FxRope spec;
        const uint32_t theta = t % 2 ? 0x461c4000u : 0x4b189680u;  // 1e4, 1e7 as float bits
        CHECK(rt::fx_rope_spec(t % 2 ? 128 : 256, t % 2 ? 128 : 64, t % 4 >= 2, theta, spec).empty());
        std::vector<int32_t> xm(size_t(spec.head_dim)), ym(xm.size());
        for (auto& v : xm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
        int32_t ye = 0;
        const uint32_t pos = uint32_t(r.next() % (1u << 22));
        rt::fx_rope(spec, xm.data(), -31, pos, ym.data(), &ye);
        for (int32_t v : ym) h = fnv(h, uint64_t(uint32_t(v)));
        h = fnv(h, uint64_t(uint32_t(ye)));
    }
    // Attention and the gate over integer KV.
    for (int t = 0; t < 6; ++t) {
        const int D = t % 2 ? 64 : 32, Hkv = 2, Hq = 4, n = 1 + int(r.next() % 200);
        KvData d;
        d.n = n;
        d.Hkv = Hkv;
        d.D = D;
        for (int i = 0; i < n * Hkv * D; ++i) {
            const int32_t a = int32_t(r.next() % (1u << 30)) - (1 << 29);
            d.km.push_back(a);
            const int32_t b = int32_t(r.next() % (1u << 30)) - (1 << 29);
            d.vm.push_back(b);
        }
        for (int i = 0; i < n * Hkv; ++i) {
            d.ke.push_back(-33 + int(r.next() % 6));
            d.ve.push_back(-40 + int(r.next() % 30));
        }
        rt::FxAttnScale sc;
        CHECK(rt::fx_attn_scale(t % 3 ? 0x3e000000u : 0x3db504f3u, sc).empty());  // 1/8, 1/sqrt(128)
        h = fnv(fnv(h, sc.C), uint64_t(uint32_t(sc.eC)));
        std::vector<int32_t> qm(size_t(Hq) * D), qe(static_cast<size_t>(Hq)), ym(qm.size()), ye(qe.size());
        for (auto& v : qm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
        for (auto& v : qe) v = -31 + int(r.next() % 4);
        Rng pr{uint64_t(t)};
        const TestKv kv = page_kv(d, 16, pr, 0);
        CHECK(rt::fx_attention(Hq, Hkv, D, sc, qm.data(), qe.data(), kv.view(), n, ym.data(), ye.data()).empty());
        std::vector<int32_t> gm(qm.size()), om(qm.size());
        for (auto& v : gm) v = int32_t(r.next() % (1u << 30)) - (1 << 29);
        int32_t oe = 0;
        rt::fx_attn_gate(ym.data(), ye.data(), Hq, D, gm.data(), -28, om.data(), &oe);
        for (size_t i = 0; i < ym.size(); ++i) {
            h = fnv(h, uint64_t(uint32_t(ym[i])));
            h = fnv(h, uint64_t(uint32_t(om[i])));
        }
        for (int32_t v : ye) h = fnv(h, uint64_t(uint32_t(v)));
        h = fnv(h, uint64_t(uint32_t(oe)));
    }
    // Softermax states over scores that span the window.
    for (int t = 0; t < 8; ++t) {
        const Keys k = wide_keys(r, 1 + int(r.next() % 200), 8);
        rt::FxSmx s;
        rt::fx_smx_init(s, 8);
        std::vector<int> order(k.u.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        feed(s, k, order, 0, order.size());
        int32_t y[8], e = 0;
        CHECK(rt::fx_smx_finish(s, y, &e).empty());
        for (int32_t v : y) h = fnv(h, uint64_t(uint32_t(v)));
        h = fnv(h, uint64_t(uint32_t(e)));
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h);
    std::printf("  digest %s\n", hex);
    CHECK(read_file("native/rt/fx_digests.txt").find(std::string("attn_cases ") + hex) != std::string::npos);
}

}  // namespace

RT_TEST_MAIN()

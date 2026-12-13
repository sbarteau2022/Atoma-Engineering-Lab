// Kernel throughput: Metal 4.1 int4+E8M0 Split-KV (M4) vs exact bf16 MLX SDPA (B0) and the
// engine's Arm B pattern concatenate + SDPA (B1), at the Qwen3.6Cyber decode shape.
// Method, gates and hypothesis are frozen in docs/RT_METAL4_SPLITKV_THROUGHPUT_PREREGISTRATION.md.
// Build and run through native/rt/tests/run_m4_splitkv_bench.sh (it applies the environment gate).
//
// Usage: bench_m4_splitkv_vs_sdpa [--smoke]
//   --smoke  correctness and wiring only (one ctx, few calls); prints no timings.

#include "rt_metal4_tensorops.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mx = mlx::core;
using clk = std::chrono::steady_clock;

namespace {

constexpr uint32_t kHq = 16, kHkv = 2, kD = 256;  // ~/models/Qwen3.6Cyber/config.json

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }
    int irange(int lo, int hi) { return lo + int(next() % uint32_t(hi - lo + 1)); }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() & 0xFFFFFF) / float(0x1000000); }
};

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

struct Stats { double med, p10, p90; size_t n; };
Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[size_t(q * double(v.size() - 1) + 0.5)]; };
    return {at(0.5), at(0.1), at(0.9), v.size()};
}

double us_since(clk::time_point t0) {
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}

struct Inputs {
    std::vector<uint16_t> q;                 // [Hq][D]
    std::vector<int8_t> kv, vv;              // [Hkv][ctx][D]
    std::vector<uint8_t> ks;                 // [Hkv][ctx][D/32]
    std::vector<uint8_t> vs;                 // [Hkv][ceil(ctx/32)][D]
};

Inputs make_inputs(uint32_t ctx, uint64_t seed) {
    Lcg r(seed);
    Inputs in;
    in.q.resize(size_t(kHq) * kD);
    for (auto& e : in.q) e = f32_to_bf16_rne(r.uniform(-1.0f, 1.0f));
    in.kv.resize(size_t(kHkv) * ctx * kD);
    in.vv.resize(size_t(kHkv) * ctx * kD);
    for (auto& e : in.kv) e = int8_t(r.irange(-8, 7));
    for (auto& e : in.vv) e = int8_t(r.irange(-4, 7));
    in.ks.resize(size_t(kHkv) * ctx * (kD / 32));
    for (auto& e : in.ks) e = uint8_t(0x7E + r.irange(0, 1));
    const uint32_t kb = (ctx + 31) / 32;
    in.vs.resize(size_t(kHkv) * kb * kD);
    for (auto& e : in.vs) e = uint8_t(0x7D + r.irange(0, 2));
    return in;
}

// Dequantized K or V as float [Hkv][ctx][D]; values int4 * 2^(e-127) are exact in bf16.
std::vector<float> dequant(const Inputs& in, uint32_t ctx, bool is_v) {
    std::vector<float> f(size_t(kHkv) * ctx * kD);
    const uint32_t kb = (ctx + 31) / 32;
    for (uint32_t h = 0; h < kHkv; ++h)
        for (uint32_t j = 0; j < ctx; ++j)
            for (uint32_t d = 0; d < kD; ++d) {
                const size_t i = (size_t(h) * ctx + j) * kD + d;
                const uint8_t e = is_v ? in.vs[(size_t(h) * kb + j / 32) * kD + d]
                                       : in.ks[(size_t(h) * ctx + j) * (kD / 32) + d / 32];
                f[i] = float(is_v ? in.vv[i] : in.kv[i]) * std::ldexp(1.0f, int(e) - 127);
            }
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    const bool smoke = argc > 1 && std::string(argv[1]) == "--smoke";
    char err[256] = {0};
    const rt::Metal4TensorOpsCaps caps = rt::rt_metal4_probe();
    if (!caps.supported) {
        std::fprintf(stderr, "Metal 4.1 unsupported: %s\n", caps.error);
        return 2;
    }
    // Precondition 1: parity suite green in this build.
    {
        std::vector<char> rep(8192, 0);
        const int ok = rt::rt_metal4_verify_parity(rep.data(), uint32_t(rep.size()));
        std::printf("%s", rep.data());
        if (!ok) {
            std::fprintf(stderr, "PRECONDITION FAILED: parity suite not green; no timing taken\n");
            return 3;
        }
    }
    const std::vector<uint32_t> ctxs = smoke ? std::vector<uint32_t>{2048}
                                             : std::vector<uint32_t>{512, 2048, 8192, 32768, 131072};
    const int rounds = smoke ? 1 : 5, singles = smoke ? 3 : 40, chains = smoke ? 1 : 10, warm_s = smoke ? 1 : 20,
              warm_c = smoke ? 1 : 5;
    constexpr uint32_t kChain = 32;
    const float scale = 1.0f / std::sqrt(float(kD));
    std::printf("{\"schema\":\"rt-m4-splitkv-throughput-v1\",\"smoke\":%s,\"Hq\":%u,\"Hkv\":%u,\"D\":%u,\"chain\":%u}\n",
                smoke ? "true" : "false", kHq, kHkv, kD, kChain);
    int exit_code = 0;

    for (uint32_t ctx : ctxs) {
        const Inputs in = make_inputs(ctx, 0xC0FFEEull + ctx);
        rt::M4SplitKvSession* S = rt::rt_metal4_splitkv_session_create(
            kHq, kHkv, kD, ctx, in.q.data(), in.kv.data(), in.ks.data(), in.vv.data(), in.vs.data(), err, sizeof(err));
        if (!S) { std::fprintf(stderr, "ctx=%u session: %s\n", ctx, err); return 4; }

        std::vector<float> qf(in.q.size());
        for (size_t i = 0; i < qf.size(); ++i) qf[i] = bf16_to_f32(in.q[i]);
        const std::vector<float> kf = dequant(in, ctx, false), vf = dequant(in, ctx, true);
        mx::array q0 = mx::astype(mx::array(qf.data(), {1, int(kHq), 1, int(kD)}, mx::float32), mx::bfloat16);
        mx::array K = mx::astype(mx::array(kf.data(), {1, int(kHkv), int(ctx), int(kD)}, mx::float32), mx::bfloat16);
        mx::array V = mx::astype(mx::array(vf.data(), {1, int(kHkv), int(ctx), int(kD)}, mx::float32), mx::bfloat16);
        mx::eval({q0, K, V});
        // B1 inputs: separately materialized past (ctx-1) and new (1) K/V, as the engine holds them.
        mx::array pk = mx::copy(mx::slice(K, {0, 0, 0, 0}, {1, int(kHkv), int(ctx) - 1, int(kD)}));
        mx::array nk = mx::copy(mx::slice(K, {0, 0, int(ctx) - 1, 0}, {1, int(kHkv), int(ctx), int(kD)}));
        mx::array pv = mx::copy(mx::slice(V, {0, 0, 0, 0}, {1, int(kHkv), int(ctx) - 1, int(kD)}));
        mx::array nv = mx::copy(mx::slice(V, {0, 0, int(ctx) - 1, 0}, {1, int(kHkv), int(ctx), int(kD)}));
        if (ctx > 1) mx::eval({pk, nk, pv, nv});

        auto sdpa = [&](const mx::array& q, const mx::array& k, const mx::array& v) {
            return mx::fast::scaled_dot_product_attention(q, k, v, scale);
        };
        auto b1_call = [&](const mx::array& q) {
            auto keys = mx::concatenate({pk, nk}, 2);
            auto vals = mx::concatenate({pv, nv}, 2);
            return sdpa(q, keys, vals);
        };

        // Precondition 2: sanity agreement after one call on identical values.
        rt::rt_metal4_splitkv_session_reset_q(S);
        if (rt::rt_metal4_splitkv_session_run(S, 1, nullptr, err, sizeof(err)) != 0) {
            std::fprintf(stderr, "ctx=%u m4 run: %s\n", ctx, err); return 5;
        }
        std::vector<uint16_t> m4o(size_t(kHq) * kD);
        rt::rt_metal4_splitkv_session_read(S, m4o.data());
        mx::array yb = mx::astype(sdpa(q0, K, V), mx::float32);
        mx::array yb1 = mx::astype(b1_call(q0), mx::float32);
        mx::eval({yb, yb1});
        const float* b0p = yb.data<float>();
        const float* b1p = yb1.data<float>();
        double maxabs = 0, maxdiff = 0, maxdiff_b1 = 0;
        for (size_t i = 0; i < m4o.size(); ++i) {
            maxabs = std::max(maxabs, double(std::fabs(b0p[i])));
            maxdiff = std::max(maxdiff, double(std::fabs(bf16_to_f32(m4o[i]) - b0p[i])));
            maxdiff_b1 = std::max(maxdiff_b1, double(std::fabs(b1p[i] - b0p[i])));
        }
        const double rel = maxabs > 0 ? maxdiff / maxabs : INFINITY;
        const bool sane = rel <= 0.02 && maxdiff_b1 == 0.0;
        std::printf("{\"ctx\":%u,\"sanity\":{\"m4_vs_b0_rel\":%.4g,\"b1_vs_b0_maxdiff\":%.3g,\"max_abs_b0\":%.4g,\"valid\":%s}}\n",
                    ctx, rel, maxdiff_b1, maxabs, sane ? "true" : "false");
        if (!sane) { exit_code = 6; rt::rt_metal4_splitkv_session_destroy(S); continue; }

        // Timers: return wall microseconds per call; M4 also GPU microseconds per call.
        auto t_b0_single = [&]() { auto t0 = clk::now(); auto y = sdpa(q0, K, V); mx::eval(y); return us_since(t0); };
        auto t_b1_single = [&]() { auto t0 = clk::now(); auto y = b1_call(q0); mx::eval(y); return us_since(t0); };
        auto t_b0_chain = [&]() {
            auto t0 = clk::now(); mx::array y = q0;
            for (uint32_t i = 0; i < kChain; ++i) y = sdpa(y, K, V);
            mx::eval(y); return us_since(t0) / kChain;
        };
        auto t_b1_chain = [&]() {
            auto t0 = clk::now(); mx::array y = q0;
            for (uint32_t i = 0; i < kChain; ++i) y = b1_call(y);
            mx::eval(y); return us_since(t0) / kChain;
        };
        double gpu_ms = 0;
        std::vector<double> m4_gpu_chain;
        auto t_m4 = [&](uint32_t n, bool record_gpu) {
            auto t0 = clk::now();
            if (rt::rt_metal4_splitkv_session_run(S, n, &gpu_ms, err, sizeof(err)) != 0) {
                std::fprintf(stderr, "m4 run failed: %s\n", err); std::exit(7);
            }
            const double w = us_since(t0) / n;
            if (record_gpu) m4_gpu_chain.push_back(gpu_ms * 1e3 / n);
            return w;
        };

        for (int i = 0; i < warm_s; ++i) { t_b0_single(); t_b1_single(); t_m4(1, false); }
        for (int i = 0; i < warm_c; ++i) { t_b0_chain(); t_b1_chain(); t_m4(kChain, false); }

        std::vector<double> s_b0, s_b1, s_m4, c_b0, c_b1, c_m4;
        for (int r = 0; r < rounds; ++r) {
            for (int a = 0; a < 3; ++a) {
                const int arm = (a + r) % 3;  // rotate arm order per round
                for (int i = 0; i < singles; ++i) {
                    if (arm == 0) s_b0.push_back(t_b0_single());
                    else if (arm == 1) s_b1.push_back(t_b1_single());
                    else s_m4.push_back(t_m4(1, false));
                }
                for (int i = 0; i < chains; ++i) {
                    if (arm == 0) c_b0.push_back(t_b0_chain());
                    else if (arm == 1) c_b1.push_back(t_b1_chain());
                    else c_m4.push_back(t_m4(kChain, true));
                }
            }
        }
        if (smoke) {
            std::printf("{\"ctx\":%u,\"smoke\":\"wiring ok: B0/B1/M4 single and chain%u executed; timings withheld\"}\n",
                        ctx, kChain);
        } else {
            const double bytes_bf16 = 2.0 * kHkv * ctx * kD * 2.0;
            const double bytes_int4 = 2.0 * kHkv * ctx * kD * 0.5 + 2.0 * kHkv * ctx * kD / 32.0;
            auto emit = [&](const char* arm, const char* mode, const std::vector<double>& v, double bytes) {
                const Stats s = stats(v);
                std::printf("{\"ctx\":%u,\"arm\":\"%s\",\"mode\":\"%s\",\"n\":%zu,\"median_us\":%.2f,\"p10_us\":%.2f,"
                            "\"p90_us\":%.2f,\"kv_GBps_at_median\":%.1f}\n",
                            ctx, arm, mode, s.n, s.med, s.p10, s.p90, bytes / (s.med * 1e3));
            };
            emit("B0", "single", s_b0, bytes_bf16);
            emit("B1", "single", s_b1, bytes_bf16);
            emit("M4", "single", s_m4, bytes_int4);
            emit("B0", "chain32", c_b0, bytes_bf16);
            emit("B1", "chain32", c_b1, bytes_bf16);
            emit("M4", "chain32", c_m4, bytes_int4);
            emit("M4", "chain32_gpu", m4_gpu_chain, bytes_int4);
        }
        rt::rt_metal4_splitkv_session_destroy(S);
    }
    return exit_code;
}

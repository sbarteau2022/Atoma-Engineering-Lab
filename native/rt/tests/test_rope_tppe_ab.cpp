// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_rope_tppe_ab.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// RoPE (A) vs TPPE (B) A/B, preregistered in
// docs/RT_ROPE_TPPE_AB_PREREGISTRATION.md (v1.0.1, fixed before this file
// first ran). Evidence ceiling: COMPONENT-TESTED. No quality claim: neither
// arm is a trained model. Prints every metric; exits non-zero if any
// hypothesis is falsified (the falsification is then the recorded result).
#include "../rt_executor.h"
#include "../rt_position.h"
#include "rt_test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace rt;

namespace {

constexpr uint32_t kHeadDim = 64;
constexpr uint32_t kMaxPos = 262144;  // Qwen3.6 max_position_embeddings

uint64_t g_rng = 0x2545F4914F6CDD1Dull;
double urand() {  // [0, 1)
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return double(g_rng >> 11) * (1.0 / 9007199254740992.0);
}

rt_tppe_desc frozen_tppe() {
    rt_tppe_desc d{};
    d.arm = RT_TPPE_MULTISCALE_SPIRAL_V3;
    d.radial_law = RT_TPPE_LINEAR_LOG_V1;
    d.omega_fast = 0.1;
    d.omega_slow = 0.05;
    d.coupling_fast = 0.3;
    d.coupling_slow = 0.15;
    d.radial_start = 0.0;
    d.radial_span = 0.01;
    d.radial_gain = 0.05;
    d.multiscale_base = 1e4;
    return d;
}

rt_layer_desc arm_layer(bool tppe, uint32_t q, uint32_t kv, uint32_t hd) {
    rt_layer_desc l = rt_attn_layer(q, kv, hd, 0);
    l.position_scheme = tppe ? RT_POS_TPPE : RT_POS_ROPE;
    l.rope_dims = hd;
    l.rope_split = hd / 2;
    l.rope_freq_dims = hd;
    l.rope_layout = RT_ROPE_HALF_SPLIT;
    l.rope_theta = tppe ? 0.0f : 10000.0f;
    return l;
}

std::vector<float> rand_vec(uint32_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = float(urand() * 2.0 - 1.0);
    return v;
}

double norm(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += double(x) * x;
    return std::sqrt(s);
}

double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}

std::vector<float> enc(std::vector<float> v, const rt_layer_desc& L, uint32_t pos, TppeTable* t) {
    apply_position(v.data(), L, pos, t);
    return v;
}

int g_falsified = 0;
void verdict(const char* id, bool pass, const char* what) {
    std::printf("%-3s %-10s %s\n", id, pass ? "PASS" : "FALSIFIED", what);
    if (!pass) ++g_falsified;
}

// ---------------------------------------------------------------- H2
void h2(TppeTable& table) {
    const rt_layer_desc A = arm_layer(false, 4, 2, kHeadDim), B = arm_layer(true, 4, 2, kHeadDim);
    const uint32_t shifts[] = {1, 17, 1000, 100000};
    double worst[2] = {0, 0};
    double min_b = 1e9;
    for (int c = 0; c < 256; ++c) {
        const std::vector<float> q = rand_vec(kHeadDim), k = rand_vec(kHeadDim);
        const uint32_t p = uint32_t(urand() * 160000), pk = uint32_t(urand() * 160000);
        const double nn = norm(q) * norm(k);
        for (int arm = 0; arm < 2; ++arm) {
            const rt_layer_desc& L = arm ? B : A;
            TppeTable* t = arm ? &table : nullptr;
            const double base = dot(enc(q, L, p, t), enc(k, L, pk, t));
            for (uint32_t d : shifts) {
                const double e = std::fabs(dot(enc(q, L, p + d, t), enc(k, L, pk + d, t)) - base) / nn;
                worst[arm] = std::max(worst[arm], e);
                if (arm) min_b = std::min(min_b, e);
            }
        }
    }
    std::printf("    H2 A max |dscore|/(|q||k|) = %.3e  (threshold <= 1e-4)\n", worst[0]);
    std::printf("    H2 B max |dscore|/(|q||k|) = %.3e  (predicted (0, 0.1025]); B min = %.3e\n", worst[1], min_b);
    verdict("H2", worst[0] <= 1e-4 && worst[1] > 0.0 && worst[1] <= 0.1025,
            "A translation-invariant; B deviates only through the radial scale, within the derived bound");
}

// ---------------------------------------------------------------- H3, H4
void h3_h4(TppeTable& table) {
    double phase_err = 0, psi_max = 0;
    bool domain_ok = true;
    uint32_t first_bad = 0;
    double prev_u = -1, prev_rho = -1, prev_w = -1;
    try {
        for (uint32_t p = 0; p <= kMaxPos; ++p) {
            const TppePoint& x = table.at(p);
            phase_err = std::max({phase_err, std::fabs(x.fast - 0.1 * p), std::fabs(x.slow - 0.05 * p)});
            psi_max = std::max(psi_max, std::fabs(x.fast - 2.0 * x.slow));
            const bool ok = std::isfinite(x.rho) && x.rho < 1.0 && x.margin > 0.0 &&
                            (x.revolutions <= prev_w || (x.radius_h > prev_u && x.rho > prev_rho));
            if (!ok && domain_ok) { domain_ok = false; first_bad = p; }
            prev_u = x.radius_h; prev_rho = x.rho; prev_w = x.revolutions;
        }
    } catch (const Failure& e) {
        domain_ok = false;
        std::printf("    H4 TPPE rejected: %s\n", e.what());
    }
    std::printf("    H3 max |theta - linear law| over p <= %u = %.3e rad (threshold <= 1e-5); max |psi| = %.3e\n",
                kMaxPos, phase_err, psi_max);
    verdict("H3", phase_err <= 1e-5, "positional-only TPPE phases are locked to the linear law (delta = 0)");
    if (domain_ok) {
        const TppePoint& end = table.at(kMaxPos);
        std::printf("    H4 at p = %u: w = %.1f turns, u = %.4f, rho = %.12f, margin = %.3e\n", kMaxPos,
                    end.revolutions, end.radius_h, end.rho, end.margin);
    } else {
        std::printf("    H4 first violation at p = %u\n", first_bad);
    }
    verdict("H4", domain_ok, "TPPE stays finite, inside the ball and strictly spiralling to 262144 positions");
}

// ---------------------------------------------------------------- H5
void h5(TppeTable& table) {
    double worst[2] = {0, 0};
    for (int arm = 0; arm < 2; ++arm) {
        const rt_layer_desc L = arm_layer(arm == 1, 4, 2, kHeadDim);
        TppeTable* t = arm ? &table : nullptr;
        for (int c = 0; c < 256; ++c) {
            const std::vector<float> k = rand_vec(kHeadDim);
            const uint32_t p = uint32_t(urand() * 160000), p2 = uint32_t(urand() * 160000);
            std::vector<float> moved = enc(k, L, p, t);
            std::vector<double> ang(kHeadDim / 2);
            for (uint32_t i = 0; i < kHeadDim / 2; ++i)
                ang[i] = position_angle(L, p2, i, t) - position_angle(L, p, i, t);
            rotate_pairs(moved.data(), L, ang.data(), position_scale(L, p2, t) / position_scale(L, p, t));
            const std::vector<float> direct = enc(k, L, p2, t);
            double e = 0;
            for (uint32_t i = 0; i < kHeadDim; ++i) e = std::max(e, double(std::fabs(moved[i] - direct[i])));
            worst[arm] = std::max(worst[arm], e / norm(k));
        }
    }
    std::printf("    H5 relocation error / |k|: A %.3e, B %.3e (threshold <= 1e-4)\n", worst[0], worst[1]);
    verdict("H5", worst[0] <= 1e-4 && worst[1] <= 1e-4,
            "re-rotating a stored key equals encoding it at the new position (toy K is prefix-independent: "
            "says nothing about cross-prefix reuse)");
}

// ---------------------------------------------------------------- H6
void h6(TppeTable& table) {
    double med[2];
    for (int arm = 0; arm < 2; ++arm) {
        const rt_layer_desc L = arm_layer(arm == 1, 4, 2, kHeadDim);
        TppeTable* t = arm ? &table : nullptr;
        std::vector<std::vector<float>> vs;
        std::vector<uint32_t> ps;
        for (int i = 0; i < 20000; ++i) {
            vs.push_back(rand_vec(kHeadDim));
            ps.push_back(uint32_t(urand() * 160000));
        }
        std::vector<double> runs;
        for (int r = 0; r < 5; ++r) {
            auto v = vs;
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < v.size(); ++i) apply_position(v[i].data(), L, ps[i], t);
            const auto t1 = std::chrono::steady_clock::now();
            runs.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / v.size());
        }
        std::sort(runs.begin(), runs.end());
        med[arm] = runs[2];
    }
    std::printf("    H6 ns per encoded 64-dim head (CPU reference, sanitizer build, median of 5): A %.0f, B %.0f\n",
                med[0], med[1]);
    verdict("H6", true, "cost reported (no threshold); TPPE phases are table lookups after the first visit");
}

// ---------------------------------------------------------------- H1
struct Seq {
    uint64_t id;
    std::vector<uint32_t> toks;
    uint32_t ctx;
    std::vector<rt_page_ref> pages;
    rt_snapshot_ref in, out;
};

struct Rig {
    std::vector<rt_layer_desc> layers;
    rt_tppe_desc tppe = frozen_tppe();
    rt_model_desc m{};
    std::unique_ptr<Executor> ex;
    std::unique_ptr<PagePool> pages;
    std::unique_ptr<SnapshotStore> snaps;
    std::unique_ptr<EmbedPool> embeds;
    explicit Rig(bool tppe_arm) {
        layers = {arm_layer(tppe_arm, 4, 2, 16), rt_state_layer(64), arm_layer(tppe_arm, 4, 2, 16)};
        m.abi_version = RT_ABI_VERSION;
        m.layer_count = uint32_t(layers.size());
        m.layers = layers.data();
        m.hidden_size = 32;
        m.vocab_size = 256;
        m.recurrent_state_bytes = 64;
        m.dtype = RT_DTYPE_F32;
        m.tppe = tppe_arm ? &tppe : nullptr;
        ex = make_reference_executor(m, 4);
        pages = std::make_unique<PagePool>(64, 0, ex->page_floats());
        snaps = std::make_unique<SnapshotStore>(16, ex->snapshot_floats());
        embeds = std::make_unique<EmbedPool>(0, 0, m.hidden_size);
    }
    std::vector<std::vector<float>> run(const std::vector<Seq>& seqs) {
        OwnedPlan p;
        p.mode = RT_MODE_DETERMINISTIC;
        p.plan_id = 1;
        p.cu_seqlens.push_back(0);
        for (const Seq& s : seqs) {
            rt_seq_plan sp{};
            sp.seq_id = s.id;
            sp.query_len = uint32_t(s.toks.size());
            sp.context_len = s.ctx;
            sp.first_position = s.ctx;
            sp.block_offset = uint32_t(p.block_table.size());
            sp.block_count = uint32_t(ceil_div(uint64_t(s.ctx) + s.toks.size(), 4));
            for (uint32_t b = 0; b < sp.block_count; ++b) p.block_table.push_back(s.pages.at(b));
            sp.snapshot_in = s.in;
            sp.snapshot_out = s.out;
            sp.emit_logits = 1;
            p.seqs.push_back(sp);
            p.tokens.insert(p.tokens.end(), s.toks.begin(), s.toks.end());
            p.cu_seqlens.push_back(uint32_t(p.tokens.size()));
        }
        PoolShape ps{4, 64, 16};
        validate_plan(p, model_shape(m), ps);
        ExecOutput o;
        ex->execute(p, *pages, *snaps, *embeds, o);
        std::vector<std::vector<float>> logits;
        for (const SeqOutput& so : o.seqs) {
            if (so.status != RT_OK) fail(RT_INTERNAL, "H1 rig: sequence failed");
            logits.push_back(so.logits);
        }
        return logits;
    }
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

void h1() {
    const std::vector<uint32_t> prompt = {5, 17, 3, 3, 60, 1, 0, 42, 9, 9, 11, 63};
    const std::vector<uint32_t> other = {7, 7, 1, 200, 31};
    bool ok[2] = {true, true};
    for (int arm = 0; arm < 2; ++arm) {
        // determinism: two fresh rigs, same plan
        Rig r1(arm), r2(arm);
        auto pg1 = r1.pages->alloc(8);
        auto sn1 = r1.snaps->alloc(4);
        auto pg2 = r2.pages->alloc(8);
        auto sn2 = r2.snaps->alloc(4);
        const auto a1 = r1.run({{1, prompt, 0, {pg1[0], pg1[1], pg1[2]}, {}, sn1[0]}});
        const auto a2 = r2.run({{1, prompt, 0, {pg2[0], pg2[1], pg2[2]}, {}, sn2[0]}});
        const bool det = same(a1[0], a2[0]);
        // batch invariance: same sequence next to another one
        const auto b = r2.run({{9, other, 0, {pg2[4], pg2[5]}, {}, sn2[2]},
                               {1, prompt, 0, {pg2[0], pg2[1], pg2[2]}, {}, sn2[1]}});
        const bool batch = same(a1[0], b[1]);
        // chunked-prefill continuity: 5 + 7 tokens with the state carried
        Rig r3(arm);
        auto pg3 = r3.pages->alloc(8);
        auto sn3 = r3.snaps->alloc(4);
        r3.run({{1, {prompt.begin(), prompt.begin() + 5}, 0, {pg3[0], pg3[1]}, {}, sn3[0]}});
        const auto c = r3.run({{1, {prompt.begin() + 5, prompt.end()}, 5, {pg3[0], pg3[1], pg3[2]}, sn3[0], sn3[1]}});
        const bool chunk = same(a1[0], c[0]);
        std::printf("    H1 arm %c: deterministic %s, batch-invariant %s, chunk-continuous %s\n", arm ? 'B' : 'A',
                    det ? "yes" : "NO", batch ? "yes" : "NO", chunk ? "yes" : "NO");
        ok[arm] = det && batch && chunk;
    }
    verdict("H1", ok[0] && ok[1],
            "both arms keep determinism, batch invariance and chunked-prefill continuity "
            "(prefix-cache exactness: Rust scheduler gates, run separately)");
}

}  // namespace

int main() {
    std::printf("RoPE (A) vs TPPE (B) — preregistration v1.0.1\n");
    try {
        TppeTable table(frozen_tppe());
        h1();
        h2(table);
        h3_h4(table);
        h5(table);
        h6(table);
    } catch (const Failure& e) {
        std::printf("ABORTED rt::Failure(%d): %s\n", e.status, e.what());
        return 2;
    }
    std::printf("%d hypothesis(es) falsified\n", g_falsified);
    return g_falsified == 0 ? 0 : 1;
}

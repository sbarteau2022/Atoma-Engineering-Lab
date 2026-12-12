// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_attention.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Tests for the CPU paged varlen attention oracle. PROPOSED.
// Compares paged_attention_reference against a naive dense double-precision
// implementation over the same contiguous per-sequence K/V, and pins batch
// invariance bitwise.
#include "tests/rt_test.h"
#include "rt_attention_reference.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace rt;

namespace {

uint64_t g_rng = 0x1234567887654321ull;
float rnd() {  // deterministic LCG in [-1, 1]
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return float((g_rng >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
}

struct Seq {
    uint64_t id = 0;
    uint32_t ctx = 0, qlen = 0;
    std::vector<rt_page_ref> pages;  // ceil((ctx+qlen)/pt) pages, out of order
    std::vector<float> k, v;         // [ctx+qlen][kv_heads][head_dim]
    std::vector<float> q;            // [qlen][q_heads][head_dim]
};

struct Cfg {
    uint32_t attention_layers = 1, layer = 0, page_tokens = 4, kv_heads = 2, q_heads = 4,
             head_dim = 8, window = 0;
    KvLayout layout() const {
        KvLayout L;
        L.page_tokens = page_tokens;
        uint64_t base = 0;
        for (uint32_t i = 0; i < attention_layers; ++i) {
            L.slots.push_back(KvSlot{base, kv_heads, head_dim, i});
            L.layer_slot.push_back(int32_t(i));
            base += 2ull * page_tokens * kv_heads * head_dim;
        }
        return L;
    }
    AttentionParams params() const {
        AttentionParams p;
        p.layout = layout();
        p.slot = layer;
        p.q_heads = q_heads;
        p.window = window;
        p.scale = 1.0f / std::sqrt(float(head_dim));
        return p;
    }
};

struct Fixture {
    Cfg cfg;
    PagePool pool;
    std::vector<rt_page_ref> free_pages;  // permuted, handed out from the back
    Fixture(const Cfg& c, uint32_t page_count)
        : cfg(c), pool(page_count, 0, c.layout().page_floats()) {
        free_pages = pool.alloc(page_count);
        // Deterministic shuffle so block tables are non-contiguous and out of order.
        uint64_t s = 0xC0FFEEull;
        for (size_t i = free_pages.size(); i > 1; --i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            size_t j = size_t((s >> 33) % i);
            std::swap(free_pages[i - 1], free_pages[j]);
        }
    }
    Seq make_seq(uint64_t id, uint32_t ctx, uint32_t qlen) {
        Seq s;
        s.id = id;
        s.ctx = ctx;
        s.qlen = qlen;
        uint32_t n = uint32_t(ceil_div(uint64_t(ctx) + qlen, cfg.page_tokens));
        for (uint32_t i = 0; i < n; ++i) {
            s.pages.push_back(free_pages.back());
            free_pages.pop_back();
        }
        const uint64_t kvrow = uint64_t(cfg.kv_heads) * cfg.head_dim;
        s.k.resize((ctx + qlen) * kvrow);
        s.v.resize((ctx + qlen) * kvrow);
        for (auto& x : s.k) x = rnd();
        for (auto& x : s.v) x = rnd();
        s.q.resize(uint64_t(qlen) * cfg.q_heads * cfg.head_dim);
        for (auto& x : s.q) x = 2.0f * rnd();
        return s;
    }
};

// Builds a plan over `seqs`. context_phase: each sequence writes positions
// [0, ctx) as a fresh prefill (sequences with ctx == 0 are skipped).
// Otherwise: context_len = ctx, query_len = qlen.
OwnedPlan build_plan(const Cfg& cfg, const std::vector<const Seq*>& seqs, bool context_phase,
                     std::vector<const Seq*>* included) {
    OwnedPlan plan;
    plan.mode = RT_MODE_DETERMINISTIC;
    plan.plan_id = 1;
    plan.cu_seqlens.push_back(0);
    for (const Seq* s : seqs) {
        uint32_t ctx = context_phase ? 0 : s->ctx;
        uint32_t ql = context_phase ? s->ctx : s->qlen;
        if (ql == 0) continue;
        rt_seq_plan sp{};
        sp.seq_id = s->id;
        sp.query_len = ql;
        sp.context_len = ctx;
        sp.first_position = ctx;
        sp.block_offset = uint32_t(plan.block_table.size());
        sp.block_count = uint32_t(ceil_div(uint64_t(ctx) + ql, cfg.page_tokens));
        sp.sample.kind = RT_SAMPLE_GREEDY;
        for (uint32_t b = 0; b < sp.block_count; ++b) plan.block_table.push_back(s->pages[b]);
        plan.seqs.push_back(sp);
        for (uint32_t i = 0; i < ql; ++i) plan.tokens.push_back(0);
        plan.cu_seqlens.push_back(uint32_t(plan.tokens.size()));
        if (included) included->push_back(s);
    }
    ModelShape ms;
    ms.attention_layers = cfg.attention_layers;
    ms.vocab_size = 16;
    PoolShape ps;
    ps.page_tokens = cfg.page_tokens;
    ps.page_count = 1u << 16;
    validate_plan(plan, ms, ps);  // plans are built to pass the validator
    return plan;
}

// Gathers packed k/v (and q) rows for `plan` from the sequences' contiguous arrays.
void gather(const Cfg& cfg, const OwnedPlan& plan, const std::vector<const Seq*>& inc,
            bool context_phase, std::vector<float>& k, std::vector<float>& v,
            std::vector<float>& q) {
    const uint64_t kvrow = uint64_t(cfg.kv_heads) * cfg.head_dim;
    const uint64_t qrow = uint64_t(cfg.q_heads) * cfg.head_dim;
    k.assign(plan.tokens.size() * kvrow, 0.0f);
    v.assign(plan.tokens.size() * kvrow, 0.0f);
    q.assign(plan.tokens.size() * qrow, 0.0f);
    for (size_t i = 0; i < plan.seqs.size(); ++i) {
        const Seq& s = *inc[i];
        for (uint32_t r = 0; r < plan.seqs[i].query_len; ++r) {
            uint64_t tok = plan.cu_seqlens[i] + r;
            uint64_t pos = plan.seqs[i].context_len + r;
            std::memcpy(&k[tok * kvrow], &s.k[pos * kvrow], kvrow * sizeof(float));
            std::memcpy(&v[tok * kvrow], &s.v[pos * kvrow], kvrow * sizeof(float));
            if (!context_phase) std::memcpy(&q[tok * qrow], &s.q[r * qrow], qrow * sizeof(float));
        }
    }
}

// Writes context K/V, then runs the main plan. Returns packed output and the
// main plan's sequence order.
std::vector<float> run(Fixture& fx, const std::vector<const Seq*>& seqs,
                       std::vector<const Seq*>& order) {
    const Cfg& cfg = fx.cfg;
    AttentionParams p = cfg.params();
    std::vector<float> k, v, q;
    std::vector<const Seq*> ctx_inc;
    OwnedPlan cplan = build_plan(cfg, seqs, true, &ctx_inc);
    if (!cplan.seqs.empty()) {
        gather(cfg, cplan, ctx_inc, true, k, v, q);
        write_kv_reference(k.data(), v.data(), p, cplan, fx.pool);
    }
    order.clear();
    OwnedPlan plan = build_plan(cfg, seqs, false, &order);
    gather(cfg, plan, order, false, k, v, q);
    write_kv_reference(k.data(), v.data(), p, plan, fx.pool);
    std::vector<float> out(q.size(), -12345.0f);
    paged_attention_reference(q.data(), out.data(), p, plan, fx.pool);
    return out;
}

// Naive dense reference in double over contiguous K/V; checks every row.
void check_dense(const Cfg& cfg, const std::vector<float>& out,
                 const std::vector<const Seq*>& order) {
    const uint32_t group = cfg.q_heads / cfg.kv_heads;
    const uint64_t kvrow = uint64_t(cfg.kv_heads) * cfg.head_dim;
    const uint64_t qrow = uint64_t(cfg.q_heads) * cfg.head_dim;
    const double scale = double(1.0f / std::sqrt(float(cfg.head_dim)));
    uint64_t tok = 0;
    double worst = 0.0;
    for (const Seq* s : order) {
        for (uint32_t r = 0; r < s->qlen; ++r, ++tok) {
            uint32_t p = s->ctx + r;
            uint32_t lo = (cfg.window > 0 && p + 1 > cfg.window) ? p + 1 - cfg.window : 0;
            for (uint32_t h = 0; h < cfg.q_heads; ++h) {
                uint32_t kvh = h / group;
                const float* qv = &s->q[r * qrow + uint64_t(h) * cfg.head_dim];
                std::vector<double> sc;
                double mx = -INFINITY;
                for (uint32_t t = lo; t <= p; ++t) {
                    const float* kv = &s->k[t * kvrow + uint64_t(kvh) * cfg.head_dim];
                    double d = 0;
                    for (uint32_t j = 0; j < cfg.head_dim; ++j) d += double(qv[j]) * kv[j];
                    sc.push_back(scale * d);
                    mx = std::max(mx, scale * d);
                }
                double sum = 0;
                for (double& x : sc) sum += (x = std::exp(x - mx));
                for (uint32_t j = 0; j < cfg.head_dim; ++j) {
                    double acc = 0;
                    for (uint32_t t = lo; t <= p; ++t)
                        acc += sc[t - lo] * s->v[t * kvrow + uint64_t(kvh) * cfg.head_dim + j];
                    double ref = acc / sum;
                    double got = out[tok * qrow + uint64_t(h) * cfg.head_dim + j];
                    double err = std::fabs(got - ref);
                    worst = std::max(worst, err / (1.0 + std::fabs(ref)));
                    if (!(err <= 1e-5 * (1.0 + std::fabs(ref)))) {
                        std::fprintf(stderr, "  mismatch seq %llu row %u head %u dim %u: got %.9g ref %.9g\n",
                                     (unsigned long long)s->id, r, h, j, got, ref);
                        ++rt_test::failures();
                        return;
                    }
                }
            }
        }
    }
    CHECK(tok * qrow == out.size());
    (void)worst;
}

void dense_case(Cfg cfg, const std::vector<std::pair<uint32_t, uint32_t>>& shapes) {
    Fixture fx(cfg, 512);
    std::vector<Seq> seqs;
    seqs.reserve(shapes.size());
    uint64_t id = 100;
    for (auto [ctx, ql] : shapes) seqs.push_back(fx.make_seq(id++, ctx, ql));
    std::vector<const Seq*> ptrs;
    for (auto& s : seqs) ptrs.push_back(&s);
    std::vector<const Seq*> order;
    auto out = run(fx, ptrs, order);
    check_dense(cfg, out, order);
}

}  // namespace

RT_TEST(single_sequence_prefill) {
    Cfg c;
    dense_case(c, {{0, 13}});
}

RT_TEST(decode_with_context) {
    Cfg c;
    dense_case(c, {{21, 1}});
    c.page_tokens = 16;
    dense_case(c, {{47, 1}});
}

RT_TEST(three_sequences_one_plan) {
    Cfg c;
    c.page_tokens = 16;
    dense_case(c, {{0, 7}, {10, 5}, {33, 1}});
}

RT_TEST(gqa_ratios_1_2_4) {
    for (uint32_t ratio : {1u, 2u, 4u}) {
        Cfg c;
        c.kv_heads = 2;
        c.q_heads = 2 * ratio;
        dense_case(c, {{0, 9}, {6, 4}, {19, 1}});
    }
}

RT_TEST(sliding_window) {
    for (uint32_t w : {1u, 5u, 64u}) {
        Cfg c;
        c.window = w;
        dense_case(c, {{0, 12}, {14, 6}, {30, 1}});
    }
}

RT_TEST(page_tokens_1_and_16) {
    for (uint32_t pt : {1u, 16u}) {
        Cfg c;
        c.page_tokens = pt;
        dense_case(c, {{0, 17}, {15, 3}, {16, 1}, {31, 2}});  // crosses page boundaries
    }
}

RT_TEST(nonzero_layer_offset) {
    Cfg c;
    c.attention_layers = 3;
    c.layer = 2;
    dense_case(c, {{5, 6}, {0, 3}});
}

RT_TEST(batch_invariance_bitwise) {
    for (uint32_t w : {0u, 4u}) {
        Cfg c;
        c.window = w;
        Fixture fx(c, 512);
        Seq b = fx.make_seq(1, 7, 5);
        Seq a = fx.make_seq(2, 9, 6);
        Seq d = fx.make_seq(3, 0, 11);
        const uint64_t qrow = uint64_t(c.q_heads) * c.head_dim;

        std::vector<const Seq*> order;
        auto alone = run(fx, {&a}, order);
        CHECK(alone.size() == a.qlen * qrow);

        auto batched = run(fx, {&b, &a, &d}, order);
        // A's rows start after B's query rows.
        const uint64_t start = uint64_t(b.qlen) * qrow;
        CHECK(batched.size() == (b.qlen + a.qlen + d.qlen) * qrow);
        CHECK(std::memcmp(alone.data(), batched.data() + start, alone.size() * sizeof(float)) == 0);
        check_dense(c, batched, order);
    }
}

RT_TEST(invalid_head_ratio_and_layer) {
    Cfg c;
    Fixture fx(c, 64);
    Seq s = fx.make_seq(1, 0, 3);
    std::vector<const Seq*> order;
    OwnedPlan plan = build_plan(c, {&s}, false, &order);
    std::vector<float> k(3 * c.kv_heads * c.head_dim, 0.0f), v = k;
    std::vector<float> q(3 * 8 * c.head_dim, 0.0f), out = q;

    AttentionParams p = c.params();
    p.q_heads = 3;  // not a multiple of kv_heads = 2
    CHECK_FAILS(paged_attention_reference(q.data(), out.data(), p, plan, fx.pool), RT_INVALID_ARGUMENT);
    CHECK_FAILS(write_kv_reference(k.data(), v.data(), p, plan, fx.pool), RT_INVALID_ARGUMENT);

    p = c.params();
    p.slot = c.attention_layers;  // out of range
    CHECK_FAILS(paged_attention_reference(q.data(), out.data(), p, plan, fx.pool), RT_INVALID_ARGUMENT);
    CHECK_FAILS(write_kv_reference(k.data(), v.data(), p, plan, fx.pool), RT_INVALID_ARGUMENT);
}

RT_TEST_MAIN()

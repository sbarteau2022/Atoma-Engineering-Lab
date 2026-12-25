// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_reference_executor.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Tests for the deterministic CPU reference executor. PROPOSED.
// Pins: bit-identical reruns, chunked-prefill continuity, batch invariance,
// snapshot copy semantics, sampling rules and construction-time rejections.
#include "tests/rt_test.h"
#include "rt_executor.h"

#include <cstring>
#include <algorithm>
#include <limits>
#include <memory>
#include <set>
#include <vector>

using namespace rt;

namespace {

constexpr uint32_t kPageTokens = 4;

// Partial rotary: rope_dims 6 of head_dim 8, dims 6,7 untouched.
const rt_layer_desc kLayers[] = {
    rt_attn_layer(4, 2, 8, 6),
    rt_state_layer(20),
    rt_attn_layer(4, 2, 8, 6, 3, RT_MLP_MOE),
    rt_state_layer(20),
};

rt_model_desc toy_model() {
    rt_model_desc m{};
    m.abi_version = RT_ABI_VERSION;
    m.layer_count = 4;
    m.layers = kLayers;
    m.hidden_size = 32;
    m.vocab_size = 64;
    m.recurrent_state_bytes = 4 * 10;
    m.dtype = RT_DTYPE_F32;
    return m;
}

struct Harness {
    rt_model_desc md;
    std::unique_ptr<Executor> ex;
    PagePool pages;
    SnapshotStore snaps;
    explicit Harness(const rt_model_desc& m)
        : md(m),
          ex(make_reference_executor(m, kPageTokens)),
          pages(64, 0, ex->page_floats()),
          snaps(16, ex->snapshot_floats()) {}
};

struct SeqIn {
    uint64_t id = 0;
    std::vector<uint32_t> toks;  // query tokens
    uint32_t ctx = 0;
    std::vector<rt_page_ref> pages;  // at least ceil((ctx+q)/pt)
    rt_snapshot_ref in{}, out{};
    rt_sample_spec sample{};
    uint32_t emit = 1;
    std::vector<uint32_t> drafts;
};

OwnedPlan build(const Harness& h, const std::vector<SeqIn>& seqs) {
    OwnedPlan p;
    p.mode = RT_MODE_DETERMINISTIC;
    p.plan_id = 7;
    p.cu_seqlens.push_back(0);
    for (const SeqIn& s : seqs) {
        rt_seq_plan sp{};
        sp.seq_id = s.id;
        sp.query_len = uint32_t(s.toks.size());
        sp.context_len = s.ctx;
        sp.first_position = s.ctx;
        sp.block_offset = uint32_t(p.block_table.size());
        sp.block_count = uint32_t(ceil_div(uint64_t(s.ctx) + s.toks.size(), kPageTokens));
        for (uint32_t b = 0; b < sp.block_count; ++b) p.block_table.push_back(s.pages.at(b));
        sp.snapshot_in = s.in;
        sp.snapshot_out = s.out;
        sp.sample = s.sample;
        sp.draft_offset = uint32_t(p.draft_tokens.size());
        sp.draft_count = uint32_t(s.drafts.size());
        p.draft_tokens.insert(p.draft_tokens.end(), s.drafts.begin(), s.drafts.end());
        sp.emit_logits = s.emit;
        p.seqs.push_back(sp);
        p.tokens.insert(p.tokens.end(), s.toks.begin(), s.toks.end());
        p.cu_seqlens.push_back(uint32_t(p.tokens.size()));
    }
    PoolShape ps;
    ps.page_tokens = kPageTokens;
    ps.page_count = h.pages.page_count();
    ps.snapshot_count = h.snaps.count();
    validate_plan(p, model_shape(h.md), ps);
    return p;
}

ExecOutput run(Harness& h, const OwnedPlan& p) {
    ExecOutput o;
    h.ex->execute(p, h.pages, h.snaps, o);
    return o;
}

bool same_floats(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> snap_copy(const Harness& h, rt_snapshot_ref s) {
    const float* d = h.snaps.data(s);
    return std::vector<float>(d, d + h.snaps.floats_per_snapshot());
}

const std::vector<uint32_t> kPrompt = {5, 17, 3, 3, 60, 1, 0, 42, 9, 9, 11, 63, 20};

rt_sample_spec seeded(uint64_t seed, float temp = 1.0f, uint32_t top_k = 0, float top_p = 1.0f) {
    rt_sample_spec s{};
    s.kind = RT_SAMPLE_SEEDED;
    s.seed = seed;
    s.temperature = temp;
    s.top_k = top_k;
    s.top_p = top_p;
    return s;
}

}  // namespace

RT_TEST(shape_and_layout) {
    rt_model_desc m = toy_model();
    ModelShape s = model_shape(m);
    CHECK(s.attention_layers == 2);
    CHECK(s.recurrent_layers == 2);
    CHECK(s.vocab_size == 64);
    KvLayout L = kv_layout(m, kPageTokens);
    CHECK(L.slots.size() == 2 && L.page_tokens == kPageTokens && L.slots[0].kv_heads == 2 &&
          L.slots[0].head_dim == 8 && L.slots[1].base == L.page_floats() / 2);
    auto ex = make_reference_executor(m, kPageTokens);
    CHECK(ex->page_floats() == L.page_floats());
    CHECK(ex->snapshot_floats() == 10);
    CHECK(ex->determinism_modes() == (RT_MODE_DETERMINISTIC | RT_MODE_FAST));
}

RT_TEST(same_plan_twice_bit_identical) {
    Harness h(toy_model());
    auto pg = h.pages.alloc(8);
    auto sn = h.snaps.alloc(2);
    SeqIn a{1, kPrompt, 0, {pg[3], pg[0], pg[6], pg[1]}, {}, sn[0], {}, 1, {}};
    SeqIn b{2, {7, 8, 9}, 0, {pg[5]}, {}, sn[1], seeded(99, 0.7f, 10, 0.9f), 1, {}};
    OwnedPlan p = build(h, {a, b});
    ExecOutput o1 = run(h, p);
    ExecOutput o2 = run(h, p);
    CHECK(o1.seqs.size() == 2 && o2.seqs.size() == 2);
    for (size_t i = 0; i < 2; ++i) {
        CHECK(o1.seqs[i].status == RT_OK);
        CHECK(o1.seqs[i].seq_id == p.seqs[i].seq_id);
        CHECK(o1.seqs[i].tokens.size() == 1);
        CHECK(o1.seqs[i].tokens == o2.seqs[i].tokens);
        CHECK(o1.seqs[i].logits.size() == 64);
        CHECK(same_floats(o1.seqs[i].logits, o2.seqs[i].logits));
        CHECK(o1.seqs[i].snapshot_out.index == p.seqs[i].snapshot_out.index);
    }
    // Fresh engine state, same inputs -> same bytes.
    Harness h2(toy_model());
    auto pg2 = h2.pages.alloc(8);
    auto sn2 = h2.snaps.alloc(2);
    CHECK(pg2[0].index == pg[0].index && pg2[0].generation == pg[0].generation);
    CHECK(sn2[0].index == sn[0].index);
    ExecOutput o3 = run(h2, p);
    CHECK(o3.seqs[0].tokens == o1.seqs[0].tokens && same_floats(o3.seqs[0].logits, o1.seqs[0].logits));
}

// Full prefill in one step vs the same tokens split across two steps.
RT_TEST(chunked_prefill_continuity) {
    const uint32_t N = uint32_t(kPrompt.size());
    for (uint32_t split : {1u, 4u, 5u, 8u, N - 1}) {  // includes page-aligned and decode-style splits
        for (uint64_t seed : {0ull, 12345ull}) {
            rt_sample_spec spec = seed ? seeded(seed, 0.8f, 20, 0.95f) : rt_sample_spec{};

            Harness one(toy_model());
            auto pg1 = one.pages.alloc(4);
            auto sn1 = one.snaps.alloc(1);
            ExecOutput full = run(one, build(one, {SeqIn{9, kPrompt, 0, pg1, {}, sn1[0], spec, 1, {}}}));
            CHECK(full.seqs[0].status == RT_OK);

            Harness two(toy_model());
            auto pg2 = two.pages.alloc(4);
            auto sn2 = two.snaps.alloc(2);
            std::vector<uint32_t> first(kPrompt.begin(), kPrompt.begin() + split);
            std::vector<uint32_t> rest(kPrompt.begin() + split, kPrompt.end());
            CHECK(first.size() + rest.size() == N && !first.empty() && !rest.empty());
            ExecOutput s1 = run(two, build(two, {SeqIn{9, first, 0, pg2, {}, sn2[0], spec, 1, {}}}));
            CHECK(s1.seqs[0].status == RT_OK);
            std::vector<float> in_before = snap_copy(two, sn2[0]);
            OwnedPlan p2 = build(two, {SeqIn{9, rest, split, pg2, sn2[0], sn2[1], spec, 1, {}}});
            CHECK(p2.seqs[0].context_len == split && p2.seqs[0].query_len == N - split);
            ExecOutput s2 = run(two, p2);
            CHECK(s2.seqs[0].status == RT_OK);

            CHECK(s2.seqs[0].tokens == full.seqs[0].tokens);
            CHECK(same_floats(s2.seqs[0].logits, full.seqs[0].logits));
            CHECK(same_floats(snap_copy(two, sn2[1]), snap_copy(one, sn1[0])));
            // snapshot_in is copied, never mutated.
            CHECK(same_floats(snap_copy(two, sn2[0]), in_before));
            // The first chunk alone must differ from the full prefill (the split is real).
            CHECK(!same_floats(s1.seqs[0].logits, full.seqs[0].logits));
        }
    }
}

RT_TEST(batch_invariance) {
    Harness h(toy_model());
    auto pg = h.pages.alloc(12);
    auto sn = h.snaps.alloc(4);
    SeqIn a{1, kPrompt, 0, {pg[7], pg[2], pg[9], pg[0]}, {}, sn[1], seeded(5), 1, {}};
    ExecOutput alone = run(h, build(h, {a}));
    std::vector<float> a_state = snap_copy(h, sn[1]);

    SeqIn b{2, {4, 4, 4, 4, 4, 4}, 0, {pg[3], pg[11]}, {}, sn[0], {}, 1, {}};
    SeqIn c{3, {1}, 0, {pg[5]}, {}, sn[2], seeded(77, 2.0f), 0, {}};
    ExecOutput batched = run(h, build(h, {b, a, c}));
    CHECK(batched.seqs.size() == 3);
    CHECK(batched.seqs[1].seq_id == 1);
    CHECK(batched.seqs[1].tokens == alone.seqs[0].tokens);
    CHECK(same_floats(batched.seqs[1].logits, alone.seqs[0].logits));
    CHECK(same_floats(snap_copy(h, sn[1]), a_state));
    CHECK(batched.seqs[2].logits.empty());  // emit_logits = 0
    CHECK(batched.seqs[2].tokens.size() == 1);
}

RT_TEST(greedy_is_argmax_lowest_index) {
    Harness h(toy_model());
    auto pg = h.pages.alloc(4);
    auto sn = h.snaps.alloc(1);
    ExecOutput o = run(h, build(h, {SeqIn{1, kPrompt, 0, pg, {}, sn[0], {}, 1, {}}}));
    const auto& lg = o.seqs[0].logits;
    uint32_t want = 0;
    for (uint32_t i = 1; i < lg.size(); ++i)
        if (lg[i] > lg[want]) want = i;
    CHECK(o.seqs[0].tokens.at(0) == want);
    for (uint32_t i = 0; i < want; ++i) CHECK(lg[i] < lg[want]);  // nothing earlier ties
}

// A model whose logits are all exactly zero: every index ties.
RT_TEST(greedy_tie_break_picks_lowest_index) {
    rt_layer_desc mlp_only{};
    mlp_only.kind = RT_LAYER_MLP_ONLY;
    mlp_only.mlp_kind = RT_MLP_DENSE;
    mlp_only.kv_source = -1;
    const rt_layer_desc rec[] = {mlp_only};
    rt_model_desc m = toy_model();
    m.layer_count = 1;
    m.layers = rec;
    // No attention layers and no recurrent state: every logit is 0.0f.
    m.recurrent_state_bytes = 0;
    Harness z(m);
    auto zpg = z.pages.alloc(1);
    // No recurrent layers: both snapshot refs stay none.
    ExecOutput o = run(z, build(z, {SeqIn{1, {3, 2}, 0, zpg, {}, {}, {}, 1, {}}}));
    CHECK(o.seqs[0].status == RT_OK);
    for (float x : o.seqs[0].logits) CHECK(x == 0.0f);
    CHECK(o.seqs[0].tokens.at(0) == 0);
    ExecOutput o2 = run(z, build(z, {SeqIn{1, {3, 2}, 0, zpg, {}, {}, seeded(31, 1.0f, 1), 1, {}}}));
    CHECK(o2.seqs[0].tokens.at(0) == 0);
}

RT_TEST(seeded_sampling_deterministic_and_seed_sensitive) {
    Harness h(toy_model());
    auto pg = h.pages.alloc(4);
    auto sn = h.snaps.alloc(1);
    std::set<uint32_t> seen;
    for (uint64_t seed = 0; seed < 200; ++seed) {
        OwnedPlan p = build(h, {SeqIn{11, kPrompt, 0, pg, {}, sn[0], seeded(seed, 50.0f), 0, {}}});
        ExecOutput a = run(h, p);
        ExecOutput b = run(h, p);
        CHECK(a.seqs[0].status == RT_OK);
        CHECK(a.seqs[0].tokens == b.seqs[0].tokens);
        CHECK(a.seqs[0].tokens.at(0) < 64);
        seen.insert(a.seqs[0].tokens.at(0));
    }
    // Near-uniform at temperature 50 over 64 tokens: 200 draws hit many tokens.
    CHECK(seen.size() >= 20);

    // top_k = 3 restricts draws to the 3 largest logits.
    OwnedPlan g = build(h, {SeqIn{11, kPrompt, 0, pg, {}, sn[0], {}, 1, {}}});
    std::vector<float> lg = run(h, g).seqs[0].logits;
    std::vector<uint32_t> idx(64);
    for (uint32_t i = 0; i < 64; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t x, uint32_t y) { return lg[x] > lg[y]; });
    std::set<uint32_t> top3(idx.begin(), idx.begin() + 3), got;
    for (uint64_t seed = 0; seed < 100; ++seed) {
        OwnedPlan p = build(h, {SeqIn{11, kPrompt, 0, pg, {}, sn[0], seeded(seed, 50.0f, 3), 0, {}}});
        uint32_t t = run(h, p).seqs[0].tokens.at(0);
        CHECK(top3.count(t) == 1);
        got.insert(t);
    }
    CHECK(got.size() >= 2);
}

RT_TEST(construction_rejections) {
    rt_model_desc m = toy_model();
    m.vocab_size = 4097;
    CHECK_FAILS(make_reference_executor(m, kPageTokens), RT_UNSUPPORTED);
    m = toy_model();
    m.recurrent_state_bytes = 6;
    CHECK_FAILS(make_reference_executor(m, kPageTokens), RT_INVALID_ARGUMENT);
    rt_layer_desc ls[4];
    std::memcpy(ls, kLayers, sizeof(ls));
    m = toy_model();
    m.layers = ls;
    ls[0].position_scheme = 7;
    CHECK_FAILS(make_reference_executor(m, kPageTokens), RT_INVALID_ARGUMENT);
    std::memcpy(ls, kLayers, sizeof(ls));
    ls[0].head_dim = 1u << 20;
    ls[0].attn_scale = 1.0f;
    CHECK_FAILS(make_reference_executor(m, kPageTokens), RT_UNSUPPORTED);
    // The limit counts q, k and v: here q and k alone come to it exactly.
    ls[0] = rt_attn_layer(2, 2, 1u << 18, 8);
    CHECK_FAILS(make_reference_executor(m, kPageTokens), RT_UNSUPPORTED);
}

// ABI v2 KV sharing (Gemma 4 style): a sharing layer owns no KV slot, reads
// its source's pages, and its absence of own KV changes the computation.
RT_TEST(kv_sharing_layout_and_behaviour) {
    rt_layer_desc ls[3] = {rt_attn_layer(4, 2, 8, 6), rt_attn_layer(4, 2, 8, 6), rt_attn_layer(4, 2, 8, 6)};
    rt_model_desc own = toy_model();
    own.layers = ls;
    own.layer_count = 3;
    own.recurrent_state_bytes = 0;
    KvLayout Lown = kv_layout(own, kPageTokens);
    rt_layer_desc sh[3] = {ls[0], ls[1], ls[2]};
    sh[2].kv_source = 0;
    rt_model_desc shared = own;
    shared.layers = sh;
    KvLayout Lsh = kv_layout(shared, kPageTokens);
    CHECK(Lown.slots.size() == 3 && Lsh.slots.size() == 2);
    CHECK(Lsh.layer_slot[2] == Lsh.layer_slot[0] && Lsh.layer_slot[1] == 1);
    CHECK(Lsh.page_floats() * 3 == Lown.page_floats() * 2);
    sh[2].kv_source = 1;  // also fine: any earlier own-KV layer with equal geometry
    CHECK(kv_layout(shared, kPageTokens).layer_slot[2] == 1);
    sh[2].kv_source = 2;  // self: rejected
    CHECK_FAILS(validate_model(shared), RT_INVALID_ARGUMENT);
    sh[2].kv_source = 0;
    // Same tokens: sharing changes layer 2's keys, hence the logits; each is deterministic.
    Harness a(own), b(shared), b2(shared);
    auto pa = a.pages.alloc(4), pb = b.pages.alloc(4), pb2 = b2.pages.alloc(4);
    const ExecOutput oa = run(a, build(a, {SeqIn{1, kPrompt, 0, pa, {}, {}, {}, 1, {}}}));
    const ExecOutput ob = run(b, build(b, {SeqIn{1, kPrompt, 0, pb, {}, {}, {}, 1, {}}}));
    const ExecOutput ob2 = run(b2, build(b2, {SeqIn{1, kPrompt, 0, pb2, {}, {}, {}, 1, {}}}));
    CHECK(oa.seqs[0].status == RT_OK && ob.seqs[0].status == RT_OK);
    CHECK(!same_floats(oa.seqs[0].logits, ob.seqs[0].logits));
    CHECK(same_floats(ob.seqs[0].logits, ob2.seqs[0].logits));
}

RT_TEST(drafts_unsupported_on_that_sequence_only) {
    Harness h(toy_model());
    auto pg = h.pages.alloc(8);
    auto sn = h.snaps.alloc(4);
    SeqIn a{1, kPrompt, 0, {pg[0], pg[1], pg[2], pg[3]}, {}, sn[0], {}, 1, {}};
    ExecOutput alone = run(h, build(h, {a}));

    SeqIn d{2, {6, 6}, 0, {pg[4]}, {}, sn[1], {}, 1, {10, 11}};
    ExecOutput o = run(h, build(h, {d, a}));
    CHECK(o.seqs.size() == 2);
    CHECK(o.seqs[0].status == RT_UNSUPPORTED);
    CHECK(o.seqs[0].tokens.empty());
    CHECK(o.seqs[1].status == RT_OK);
    CHECK(o.seqs[1].tokens == alone.seqs[0].tokens);
    CHECK(same_floats(o.seqs[1].logits, alone.seqs[0].logits));

    // Packet B1-LANE: one query token is not enough; a verify pass follows
    // context, so drafts on a step with none are refused as well.
    SeqIn first{3, {6}, 0, {pg[5]}, {}, sn[2], {}, 1, {10}};
    ExecOutput o2 = run(h, build(h, {first}));
    CHECK(o2.seqs.size() == 1);
    CHECK(o2.seqs[0].status == RT_UNSUPPORTED);
    CHECK(o2.seqs[0].tokens.empty());
}

// Packet SV-2, ONE_MIND.md §8.4.9. Stride is 1 page, stated by this test.
// Resuming from the deepest checkpoint equals the bytes a full replay wrote
// at that page, and the bytes a full replay wrote after the page that follows.
RT_TEST(resume_from_the_deepest_checkpoint_matches_a_full_replay) {
    const uint32_t stride_pages = 1;
    CHECK(stride_pages == 1);
    const std::vector<uint32_t> tok(kPrompt.begin(), kPrompt.begin() + 12);
    CHECK(tok.size() == 3 * kPageTokens);

    Harness full(toy_model());
    auto pages = full.pages.alloc(3);
    auto snaps = full.snaps.alloc(3);
    std::vector<std::vector<float>> at_page;
    rt_snapshot_ref in{};
    for (uint32_t p = 0; p < 3; ++p) {
        const std::vector<uint32_t> slice(tok.begin() + p * kPageTokens, tok.begin() + (p + 1) * kPageTokens);
        const ExecOutput o = run(full, build(full, {SeqIn{1, slice, p * kPageTokens, pages, in, snaps[p], {}, 0, {}}}));
        CHECK(o.seqs[0].status == RT_OK);
        at_page.push_back(snap_copy(full, snaps[p]));
        in = snaps[p];
    }

    Harness part(toy_model());
    auto pp = part.pages.alloc(3);
    auto ps = part.snaps.alloc(8);
    rt_snapshot_ref live{};
    rt_snapshot_ref deepest{};
    for (uint32_t p = 0; p < 2; ++p) {
        const std::vector<uint32_t> slice(tok.begin() + p * kPageTokens, tok.begin() + (p + 1) * kPageTokens);
        const rt_snapshot_ref out = ps[p];
        const ExecOutput o = run(part, build(part, {SeqIn{1, slice, p * kPageTokens, pp, live, out, {}, 0, {}}}));
        CHECK(o.seqs[0].status == RT_OK);
        const rt_snapshot_ref fwd = ps[4 + p];
        part.snaps.copy_forward(out, fwd, pp[p].index);
        CHECK(same_floats(snap_copy(part, out), at_page[p]));
        deepest = out;
        live = fwd;
    }
    CHECK(same_floats(snap_copy(part, deepest), at_page[1]));
    const std::vector<uint32_t> last(tok.begin() + 2 * kPageTokens, tok.end());
    const ExecOutput resumed =
        run(part, build(part, {SeqIn{1, last, 2 * kPageTokens, pp, deepest, ps[6], {}, 0, {}}}));
    CHECK(resumed.seqs[0].status == RT_OK);
    CHECK(same_floats(snap_copy(part, ps[6]), at_page[2]));
    const uint64_t n = part.snaps.floats_per_snapshot();
    std::vector<float> junk(n, 0.0f);
    bool threw = false;
    try {
        part.snaps.write_floats(deepest, junk.data(), n);
    } catch (const Failure& e) {
        threw = true;
        CHECK(e.status == RT_INVALID_ARGUMENT);
        CHECK(std::string(e.what()).find("immutable checkpoint") != std::string::npos);
    }
    CHECK(threw);
    CHECK(same_floats(snap_copy(part, deepest), at_page[1]));
}

// Outside audit 2026-12-19 (ONE_MIND.md 8.4.21). A caller can write any bytes into a page (rt_page_write), so a
// NaN can reach the logits of a later step. Before the fix the greedy pick compared against NaN, kept index 0 and
// returned it as the token with RT_OK; the seeded sort had no strict weak order (undefined behaviour). Now the row
// is refused by name, on that sequence alone, and no token is returned for it.
RT_TEST(a_non_finite_logit_row_is_refused_and_not_sampled) {
    for (int kind = 0; kind < 2; ++kind) {
        Harness h(toy_model());
        auto pg = h.pages.alloc(8);
        auto sn = h.snaps.alloc(4);
        SeqIn pre{1, kPrompt, 0, {pg[0], pg[1], pg[2], pg[3]}, {}, sn[0], {}, 1, {}};
        SeqIn other_pre{2, {7, 8, 9}, 0, {pg[4]}, {}, sn[1], {}, 1, {}};
        ExecOutput o0 = run(h, build(h, {pre, other_pre}));
        CHECK(o0.seqs[0].status == RT_OK && o0.seqs[1].status == RT_OK);
        // Poison sequence 1's first page of K/V.
        float* d = h.pages.data(pg[0]);
        for (uint64_t k = 0; k < h.pages.page_floats(); ++k) d[k] = std::numeric_limits<float>::quiet_NaN();
        SeqIn dec{1, {o0.seqs[0].tokens[0]}, uint32_t(kPrompt.size()), {pg[0], pg[1], pg[2], pg[3]}, sn[0], sn[2],
                  kind == 0 ? rt_sample_spec{} : seeded(5, 0.8f, 10, 0.9f), 1, {}};
        SeqIn other{2, {o0.seqs[1].tokens[0]}, 3, {pg[4]}, sn[1], sn[3], {}, 1, {}};
        ExecOutput o = run(h, build(h, {dec, other}));
        CHECK(o.seqs.size() == 2);
        CHECK(o.seqs[0].status == RT_INTERNAL);
        CHECK(o.seqs[0].tokens.empty());
        const std::string why = o.seqs[0].error;
        CHECK(why.find("reference executor: a logit row is empty or holds a non-finite value and is not sampled") !=
              std::string::npos);
        CHECK(why.find("seq_id=1") != std::string::npos && why.find("vocab=64") != std::string::npos);
        if (o.seqs[0].status != RT_INTERNAL) std::fprintf(stderr, "  status %d tokens %zu '%s'\n", o.seqs[0].status, o.seqs[0].tokens.size(), why.c_str());
        // The neighbour in the same step is untouched.
        CHECK(o.seqs[1].status == RT_OK && o.seqs[1].tokens.size() == 1);
    }
}

RT_TEST_MAIN()

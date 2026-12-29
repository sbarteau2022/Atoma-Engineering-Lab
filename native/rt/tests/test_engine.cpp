// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_engine.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Engine tests through the C ABI only (RT_EXECUTOR_REFERENCE). PROPOSED.
//
// Timing-sensitive cases (RT_NOT_READY, RT_BUSY on pinned pages) are made
// deterministic with a test-only gate: the completion callback of the first
// ticket blocks until the test opens the gate, which holds the single worker
// thread so the next queued ticket provably cannot start. The ABI forbids a
// production callback from blocking; the test does it on purpose, and it also
// proves the callback is not invoked under the engine mutex (collect succeeds
// from the test thread while the callback is parked).
#include "rt_abi.h"
#include "rt_executor.h"
#include "rt_testing.h"
#include "tests/rt_test.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- fixtures

const rt_layer_desc kLayers[4] = {
    rt_attn_layer(4, 2, 8, 8),
    rt_attn_layer(4, 2, 8, 8),
    rt_state_layer(256),
    rt_attn_layer(4, 2, 8, 8),
};

rt_model_desc make_model() {
    rt_model_desc m{};
    m.abi_version = RT_ABI_VERSION;
    m.layer_count = 4;
    m.layers = kLayers;
    m.hidden_size = 32;
    m.vocab_size = 256;
    m.recurrent_state_bytes = 256;
    m.dtype = RT_DTYPE_F32;
    m.reserved0 = 0;
    m.weights_manifest = nullptr;
    for (int i = 0; i < 32; ++i) m.weights_sha256[i] = uint8_t(i + 1);
    return m;
}

rt_pool_desc make_pool(uint32_t max_in_flight = 2) {
    rt_pool_desc p{};
    p.page_tokens = 4;
    p.page_count = 64;
    p.host_page_count = 8;
    p.snapshot_count = 16;
    p.max_in_flight = max_in_flight;
    p.executor = RT_EXECUTOR_REFERENCE;
    return p;
}

// Completion tracking (+ optional gate that parks the worker in the callback).
struct Waiter {
    std::mutex m;
    std::condition_variable cv;
    std::set<uint64_t> done;
    int calls = 0;
    bool gate_enabled = false;
    bool gate_open = false;
    int parked = 0;
};

void on_complete(void* ctx, uint64_t ticket) {
    auto* w = static_cast<Waiter*>(ctx);
    std::unique_lock<std::mutex> lk(w->m);
    w->done.insert(ticket);
    ++w->calls;
    w->cv.notify_all();
    if (w->gate_enabled && !w->gate_open) {
        ++w->parked;
        w->cv.notify_all();
        w->cv.wait(lk, [w] { return w->gate_open; });
    }
}

bool wait_done(Waiter& w, uint64_t ticket) {
    std::unique_lock<std::mutex> lk(w.m);
    return w.cv.wait_for(lk, std::chrono::seconds(30), [&] { return w.done.count(ticket) != 0; });
}

bool wait_parked(Waiter& w, int n) {
    std::unique_lock<std::mutex> lk(w.m);
    return w.cv.wait_for(lk, std::chrono::seconds(30), [&] { return w.parked >= n; });
}

void open_gate(Waiter& w) {
    std::lock_guard<std::mutex> lk(w.m);
    w.gate_open = true;
    w.cv.notify_all();
}

rt_engine* create(Waiter* w, uint32_t max_in_flight = 2) {
    rt_model_desc m = make_model();
    rt_pool_desc p = make_pool(max_in_flight);
    rt_error err{};
    rt_engine* e = rt_engine_create(&m, &p, w ? on_complete : nullptr, w, &err);
    if (!e) std::fprintf(stderr, "  create failed: %d %s\n", err.status, err.message);
    return e;
}

std::vector<rt_page_ref> alloc_pages(rt_engine* e, uint32_t n) {
    std::vector<rt_page_ref> v(n);
    if (n && rt_page_alloc(e, n, v.data(), nullptr) != RT_OK) {
        std::fprintf(stderr, "  page alloc failed\n");
        ++rt_test::failures();
    }
    return v;
}

rt_snapshot_ref alloc_snap(rt_engine* e) {
    rt_snapshot_ref s{};
    if (rt_snapshot_alloc(e, 1, &s, nullptr) != RT_OK) {
        std::fprintf(stderr, "  snapshot alloc failed\n");
        ++rt_test::failures();
    }
    return s;
}

// ---------------------------------------------------------------- plans

struct SeqIn {
    uint64_t id = 0;
    std::vector<uint32_t> query;
    uint32_t context_len = 0;
    std::vector<rt_page_ref> pages;  // ceil((context_len + query.size()) / 4)
    rt_snapshot_ref snap_in{};
    rt_snapshot_ref snap_out{};
    uint32_t emit_logits = 0;
    std::vector<uint32_t> drafts;
};

struct PlanBuf {
    std::vector<rt_seq_plan> seqs;
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> cu;
    std::vector<rt_page_ref> bt;
    std::vector<uint32_t> drafts;
    rt_step_plan plan{};
};

void build(PlanBuf& b, const std::vector<SeqIn>& in, uint64_t plan_id) {
    b = PlanBuf{};
    b.cu.push_back(0);
    for (const SeqIn& s : in) {
        rt_seq_plan p{};
        p.seq_id = s.id;
        p.query_len = uint32_t(s.query.size());
        p.context_len = s.context_len;
        p.first_position = s.context_len;
        p.block_offset = uint32_t(b.bt.size());
        p.block_count = uint32_t(s.pages.size());
        p.snapshot_in = s.snap_in;
        p.snapshot_out = s.snap_out;
        p.sample.kind = RT_SAMPLE_GREEDY;
        p.sample.temperature = 1.0f;
        p.sample.top_p = 1.0f;
        p.draft_offset = uint32_t(b.drafts.size());
        p.draft_count = uint32_t(s.drafts.size());
        p.emit_logits = s.emit_logits;
        b.seqs.push_back(p);
        b.tokens.insert(b.tokens.end(), s.query.begin(), s.query.end());
        b.cu.push_back(uint32_t(b.tokens.size()));
        b.bt.insert(b.bt.end(), s.pages.begin(), s.pages.end());
        b.drafts.insert(b.drafts.end(), s.drafts.begin(), s.drafts.end());
    }
    b.plan.abi_version = RT_ABI_VERSION;
    b.plan.mode = RT_MODE_DETERMINISTIC;
    b.plan.plan_id = plan_id;
    b.plan.seqs = b.seqs.data();
    b.plan.seq_count = uint32_t(b.seqs.size());
    b.plan.token_count = uint32_t(b.tokens.size());
    b.plan.tokens = b.tokens.data();
    b.plan.cu_seqlens = b.cu.data();
    b.plan.block_table = b.bt.data();
    b.plan.block_table_len = uint32_t(b.bt.size());
    b.plan.draft_token_count = uint32_t(b.drafts.size());
    b.plan.draft_tokens = b.drafts.empty() ? nullptr : b.drafts.data();
}

struct ResultBuf {
    std::vector<rt_seq_result> seqs;
    std::vector<uint32_t> tokens;
    std::vector<float> logits;
    rt_step_result r{};

    void prepare(uint32_t nseq, uint32_t ntok, uint64_t nlogits) {
        seqs.assign(nseq, rt_seq_result{});
        tokens.assign(ntok, 0);
        logits.assign(nlogits, 0.0f);
        r = rt_step_result{};
        r.seqs = seqs.data();
        r.seq_capacity = nseq;
        r.tokens = tokens.data();
        r.token_capacity = ntok;
        r.logits = nlogits ? logits.data() : nullptr;
        r.logits_capacity = nlogits;
    }
    std::vector<uint32_t> seq_tokens(uint32_t i) const {
        const rt_seq_result& s = seqs[i];
        return std::vector<uint32_t>(tokens.begin() + s.token_offset,
                                     tokens.begin() + s.token_offset + s.token_count);
    }
};

bool receipt_nonzero(const rt_step_result& r) {
    for (uint8_t b : r.receipt_sha256)
        if (b) return true;
    return false;
}

// Submit, wait for the callback, collect into `out` (buffers sized generously).
int32_t run(rt_engine* e, Waiter& w, PlanBuf& b, ResultBuf& out) {
    uint64_t t = 0;
    rt_error err{};
    int32_t st = rt_submit(e, &b.plan, &t, &err);
    if (st != RT_OK) {
        std::fprintf(stderr, "  submit failed: %d %s\n", err.status, err.message);
        return st;
    }
    if (!wait_done(w, t)) {
        std::fprintf(stderr, "  timed out waiting for ticket %llu\n", (unsigned long long)t);
        return RT_INTERNAL;
    }
    out.prepare(b.plan.seq_count, 64, 256u * b.plan.seq_count);
    st = rt_collect(e, t, &out.r, &err);
    if (st != RT_OK) std::fprintf(stderr, "  collect failed: %d %s\n", err.status, err.message);
    return st;
}

// Standard two-sequence prefill: A = 6 tokens (2 pages), B = 3 tokens (1 page).
struct Prefill {
    SeqIn a, b;
};
Prefill make_prefill(rt_engine* e, bool with_b = true) {
    Prefill p;
    p.a.id = 101;
    p.a.query = {1, 2, 3, 4, 5, 6};
    p.a.pages = alloc_pages(e, 2);
    p.a.snap_out = alloc_snap(e);
    p.a.emit_logits = 1;
    if (with_b) {
        p.b.id = 202;
        p.b.query = {7, 8, 9};
        p.b.pages = alloc_pages(e, 1);
        p.b.snap_out = alloc_snap(e);
    }
    return p;
}

bool same_ref(rt_page_ref a, rt_page_ref b) { return a.index == b.index && a.generation == b.generation; }

}  // namespace

// ---------------------------------------------------------------- tests

RT_TEST(version_and_describe) {
    CHECK(rt_abi_version() == RT_ABI_VERSION);
    CHECK(rt_version() != nullptr);
    CHECK(std::string(rt_version()).find("PROPOSED") != std::string::npos);

    rt_engine* e = create(nullptr);
    CHECK(e != nullptr);
    if (!e) return;
    rt_engine_caps c{};
    rt_error err{};
    err.status = -1;
    CHECK(rt_engine_describe(e, &c, &err) == RT_OK);
    CHECK(err.status == RT_OK);
    CHECK(c.abi_version == RT_ABI_VERSION);
    CHECK(c.layer_count == 4);
    CHECK(c.attention_layers == 3);
    CHECK(c.recurrent_layers == 1);
    CHECK(c.max_kv_heads == 2);
    CHECK(c.max_head_dim == 8);
    CHECK(c.page_tokens == 4);
    CHECK(c.page_count == 64);
    CHECK(c.snapshot_count == 16);
    CHECK(c.max_in_flight == 2);
    CHECK(c.executor == RT_EXECUTOR_REFERENCE);
    CHECK((c.determinism_modes & RT_MODE_DETERMINISTIC) != 0);
    // 3 attention layers * K+V * 4 tokens * 2 kv heads * 8 dims * 4 bytes.
    CHECK(c.page_bytes == 3ull * 2 * 4 * 2 * 8 * 4);
    CHECK(c.snapshot_bytes > 0);
    CHECK(c.snapshot_bytes % 4 == 0);
    CHECK(c.page_dtype == RT_DTYPE_F32 && c.snapshot_dtype == RT_DTYPE_F32);

    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.in_flight == 0);
    CHECK(s.pages_free == 64);
    CHECK(s.pages_used == 0);
    CHECK(s.pages_pinned == 0);
    CHECK(s.host_slots_free == 8);
    CHECK(s.snapshots_free == 16);
    CHECK(s.submitted == 0 && s.completed == 0 && s.rejected == 0);
    rt_engine_destroy(e);
}

RT_TEST(invalid_model_descs) {
    struct Case {
        const char* name;
        void (*mutate)(rt_model_desc&, rt_layer_desc*);
    };
    const Case cases[] = {
        {"abi_version", [](rt_model_desc& m, rt_layer_desc*) { m.abi_version = 1; }},
        {"layer_count", [](rt_model_desc& m, rt_layer_desc*) { m.layer_count = 0; }},
        {"layers NULL", [](rt_model_desc& m, rt_layer_desc*) { m.layers = nullptr; }},
        {"layer kind", [](rt_model_desc&, rt_layer_desc* l) { l[1].kind = 99; }},
        {"mlp kind", [](rt_model_desc&, rt_layer_desc* l) { l[2].mlp_kind = 0; }},
        {"attn_scale", [](rt_model_desc&, rt_layer_desc* l) { l[3].attn_scale = 0.0f; }},
        {"state sum", [](rt_model_desc& m, rt_layer_desc*) { m.recurrent_state_bytes = 252; }},
        {"state sum over 64 bits", [](rt_model_desc& m, rt_layer_desc* l) {
             l[1] = rt_state_layer(0ull - 64);
             l[2] = rt_state_layer(128);
             m.recurrent_state_bytes = 64;
         }},
        {"state on attention", [](rt_model_desc&, rt_layer_desc* l) { l[0].state_bytes = 4; }},
        {"rope on recurrent", [](rt_model_desc&, rt_layer_desc* l) { l[2].rope_dims = 2; }},
        {"kv_source forward", [](rt_model_desc&, rt_layer_desc* l) { l[1].kv_source = 3; }},
        {"kv_source recurrent", [](rt_model_desc&, rt_layer_desc* l) { l[3].kv_source = 2; }},
        {"kv_source geometry", [](rt_model_desc&, rt_layer_desc* l) { l[3].kv_source = 0; l[3].head_dim = 4; l[3].rope_dims = 4; l[3].rope_freq_dims = 4; }},
        {"kv_source kind", [](rt_model_desc&, rt_layer_desc* l) { l[3].kv_source = 0; l[3].kind = RT_LAYER_SLIDING_ATTENTION; l[3].window = 4; }},
        {"kv_source window", [](rt_model_desc&, rt_layer_desc* l) {
             l[0].kind = l[3].kind = RT_LAYER_SLIDING_ATTENTION;
             l[0].window = 4;
             l[3].window = 8;
             l[3].kv_source = 0;
         }},
        {"tppe without desc", [](rt_model_desc&, rt_layer_desc* l) { l[0].position_scheme = RT_POS_TPPE; }},
        {"rope odd dims", [](rt_model_desc&, rt_layer_desc* l) { l[0].rope_dims = 7; }},
        {"half split overflow", [](rt_model_desc&, rt_layer_desc* l) { l[0].rope_layout = RT_ROPE_HALF_SPLIT; l[0].rope_split = 6; }},
        {"sliding without window", [](rt_model_desc&, rt_layer_desc* l) { l[1].kind = RT_LAYER_SLIDING_ATTENTION; }},
        {"mlp_only with heads", [](rt_model_desc&, rt_layer_desc* l) { l[2].kind = RT_LAYER_MLP_ONLY; l[2].state_bytes = 0; l[2].q_heads = 1; }},
        {"vocab", [](rt_model_desc& m, rt_layer_desc*) { m.vocab_size = 0; }},
        {"hidden", [](rt_model_desc& m, rt_layer_desc*) { m.hidden_size = 0; }},
        {"q_heads", [](rt_model_desc&, rt_layer_desc* l) { l[0].q_heads = 0; }},
        {"kv_heads", [](rt_model_desc&, rt_layer_desc* l) { l[0].kv_heads = 0; }},
        {"head_dim", [](rt_model_desc&, rt_layer_desc* l) { l[0].head_dim = 0; }},
        {"q%kv", [](rt_model_desc&, rt_layer_desc* l) { l[0].q_heads = 3; }},
        {"position", [](rt_model_desc&, rt_layer_desc* l) { l[0].position_scheme = 7; }},
        {"dtype", [](rt_model_desc& m, rt_layer_desc*) { m.dtype = 9; }},
        {"reserved0", [](rt_model_desc& m, rt_layer_desc*) { m.reserved0 = 1; }},
    };
    for (const Case& c : cases) {
        rt_layer_desc layers[4];
        std::memcpy(layers, kLayers, sizeof(layers));
        rt_model_desc m = make_model();
        m.layers = layers;
        c.mutate(m, layers);
        rt_pool_desc p = make_pool();
        rt_error err{};
        rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        if (e != nullptr || err.status != RT_INVALID_ARGUMENT || err.message[0] == '\0') {
            std::fprintf(stderr, "  model case '%s': engine=%p status=%d\n", c.name, (void*)e, err.status);
            ++rt_test::failures();
        }
        rt_engine_destroy(e);
    }
}

RT_TEST(invalid_pool_descs) {
    struct Case {
        const char* name;
        void (*mutate)(rt_pool_desc&);
    };
    const Case cases[] = {
        {"page_tokens 0", [](rt_pool_desc& p) { p.page_tokens = 0; }},
        {"page_tokens 3", [](rt_pool_desc& p) { p.page_tokens = 3; }},
        {"page_count 0", [](rt_pool_desc& p) { p.page_count = 0; }},
        {"max_in_flight 0", [](rt_pool_desc& p) { p.max_in_flight = 0; }},
        {"max_in_flight 4", [](rt_pool_desc& p) { p.max_in_flight = 4; }},
        {"executor 0", [](rt_pool_desc& p) { p.executor = 0; }},
        {"executor 99", [](rt_pool_desc& p) { p.executor = 99; }},
    };
    for (const Case& c : cases) {
        rt_model_desc m = make_model();
        rt_pool_desc p = make_pool();
        c.mutate(p);
        rt_error err{};
        rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        if (e != nullptr || err.status != RT_INVALID_ARGUMENT) {
            std::fprintf(stderr, "  pool case '%s': engine=%p status=%d\n", c.name, (void*)e, err.status);
            ++rt_test::failures();
        }
        rt_engine_destroy(e);
    }
}

// ESY-14: 16384 layers of 2^50 floats. In 64 bits their sum is 0, and the engine once took such a model.
RT_TEST(a_page_of_more_than_64_bits_is_refused) {
    std::vector<rt_layer_desc> layers(16384, rt_attn_layer(1, 1, 1u << 18, 1u << 18));
    rt_model_desc m = make_model();
    m.layers = layers.data();
    m.layer_count = uint32_t(layers.size());
    m.recurrent_state_bytes = 0;
    rt_pool_desc p = make_pool();
    p.page_tokens = 1u << 31;
    rt_error err{};
    CHECK(rt_engine_create(&m, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT);
    CHECK(std::strstr(err.message, "K/V page") != nullptr);
    // 4096 of them: 2^62 floats, whose bytes do not fit. Then the oracle's own product, which wrapped to 506.
    m.layer_count = 4096;
    CHECK(rt_engine_create(&m, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT && std::strstr(err.message, "K/V page: its bytes") != nullptr);
    m.layer_count = 1;
    layers.assign(1, rt_attn_layer(4278796624u, 267424789u, 3832176961u, 2));
    m.layers = layers.data();
    p.page_tokens = 1;
    CHECK(rt_engine_create(&m, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT && std::strstr(err.message, "floats per token") != nullptr);
}

RT_TEST(mlx_executor_unsupported) {
    rt_model_desc m = make_model();
    rt_pool_desc p = make_pool();
    p.executor = RT_EXECUTOR_MLX;
    rt_error err{};
    rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
    CHECK(e == nullptr);
    CHECK(err.status == RT_UNSUPPORTED);
    CHECK(std::string(err.message).find("MLX") != std::string::npos);
    rt_engine_destroy(e);
}

// Packet MC-1: the call that states no weight conventions is refused in every build; the conventions of the
// call that states them are checked before the pool, so every build checks them.
RT_TEST(weight_conventions_are_stated_and_checked) {
    rt_model_desc m = make_model();
    rt_pool_desc p = make_pool();
    rt_weights_desc w{};
    w.abi_version = RT_ABI_VERSION;
    rt_mlx_settings st{};
    st.abi_version = RT_ABI_VERSION;
    {
        rt_error err{};
        CHECK(rt_engine_create_mlx(&m, &w, &st, &p, nullptr, nullptr, &err) == nullptr);
        CHECK(err.status == RT_UNSUPPORTED);
        CHECK(std::string(err.message).find("rt_engine_create_mlx_conv") != std::string::npos);
    }
    auto refused = [&](const rt_weights_desc& wd, const rt_weight_conventions& cv, int32_t status,
                       std::initializer_list<const char*> needles) {
        rt_error err{};
        CHECK(rt_engine_create_mlx_conv(&m, &wd, &cv, &st, &p, nullptr, nullptr, &err) == nullptr);
        CHECK(err.status == status);
        for (const char* n : needles) {
            if (std::string(err.message).find(n) == std::string::npos) {
                std::fprintf(stderr, "  missing \"%s\" in: %s\n", n, err.message);
                CHECK(false);
            }
        }
    };
    rt_weight_conventions ok{};
    ok.abi_version = RT_ABI_VERSION;
    ok.ffn_activation = RT_ACT_SILU;
    // Valid conventions reach the pool check, which a build without MLX refuses.
    {
        rt_error err{};
        CHECK(rt_engine_create_mlx_conv(&m, &w, &ok, &st, &p, nullptr, nullptr, &err) == nullptr);
        CHECK(err.status == RT_UNSUPPORTED || err.status == RT_INVALID_ARGUMENT);
        CHECK(std::string(err.message).find("conventions.") == std::string::npos);
    }
    rt_weight_conventions c = ok;
    c.abi_version = RT_ABI_VERSION + 1;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.abi_version"});
    c = ok;
    c.ffn_activation = 0;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.ffn_activation", "got=0"});
    c = ok;
    c.gd_conv_activation = RT_ACT_SILU;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.gd_conv_activation", "no gated-delta layer"});
    c = ok;
    c.gd_gate_activation = RT_ACT_SILU;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.gd_gate_activation", "no gated-delta layer"});
    c = ok;
    c.gd_conv_layout = RT_CONV_LAYOUT_CHANNEL_KERNEL;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.gd_conv_layout", "no gated-delta layer"});
    c = ok;
    c.gd_l2_eps = 1e-6f;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.gd_l2_eps", "no gated-delta layer"});
    c = ok;
    c.norm_offset[RT_NORM_ROLE_GATED] = 1.0f;
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.norm_offset", "role=gated"});
    c = ok;
    c.norm_offset[RT_NORM_ROLE_Q] = 1.0f;  // w.attn_qk_norm is 0
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.norm_offset", "role=q"});
    c = ok;
    c.norm_offset[RT_NORM_ROLE_K] = 1.0f;  // R15 F6: role k alone, q at 0
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.norm_offset", "role=k"});
    c = ok;
    c.norm_offset[RT_NORM_ROLE_INPUT] = std::numeric_limits<float>::quiet_NaN();
    refused(w, c, RT_INVALID_ARGUMENT, {"conventions.norm_offset", "role=input", "not a finite"});

    rt_weights_desc gd = w;
    gd.gd_key_heads = 2;
    c = ok;
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_conv_activation", "got=0"});
    c.gd_conv_activation = RT_ACT_SILU;
    // R15 F3: the gate activation is checked on its own, with the conv one stated.
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_gate_activation", "got=0"});
    c.gd_gate_activation = 7;
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_gate_activation", "got=7"});
    c.gd_gate_activation = RT_ACT_SILU;
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_conv_layout", "got=0"});
    c.gd_conv_layout = RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL;
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_l2_eps", "positive finite"});
    c.gd_l2_eps = -1.0f;
    refused(gd, c, RT_INVALID_ARGUMENT, {"conventions.gd_l2_eps", "positive finite"});

    rt_error err{};
    CHECK(rt_engine_create_mlx_conv(&m, &w, nullptr, &st, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(std::string(err.message).find("conventions") != std::string::npos);
}

RT_TEST(null_arguments) {
    rt_model_desc m = make_model();
    rt_pool_desc p = make_pool();
    rt_error err{};
    CHECK(rt_engine_create(nullptr, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_create(&m, nullptr, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT);
    rt_engine* ok = rt_engine_create(&m, &p, nullptr, nullptr, nullptr);  // NULL err accepted
    CHECK(ok != nullptr);
    rt_engine_destroy(ok);
    CHECK(rt_engine_create(nullptr, &p, nullptr, nullptr, nullptr) == nullptr);
    rt_engine_destroy(nullptr);  // must be safe

    rt_engine_caps caps{};
    rt_engine_stats stats{};
    rt_step_result res{};
    uint64_t t = 0;
    rt_page_ref pr{};
    rt_host_ref hr{};
    rt_snapshot_ref sr{};
    rt_step_plan plan{};
    CHECK(rt_engine_describe(nullptr, &caps, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_stats_get(nullptr, &stats, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_submit(nullptr, &plan, &t, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_collect(nullptr, 1, &res, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_alloc(nullptr, 1, &pr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_free(nullptr, &pr, 1, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_copy(nullptr, pr, pr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_spill(nullptr, pr, &hr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_restore(nullptr, hr, &pr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_alloc(nullptr, 1, &sr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_free(nullptr, &sr, 1, &err) == RT_INVALID_ARGUMENT);

    rt_engine* e = create(nullptr);
    CHECK(e != nullptr);
    if (!e) return;
    CHECK(rt_engine_describe(e, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_stats_get(e, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_submit(e, nullptr, &t, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_submit(e, &plan, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_collect(e, 1, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_alloc(e, 1, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_free(e, nullptr, 1, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_spill(e, pr, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_restore(e, hr, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_alloc(e, 1, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_free(e, nullptr, 1, &err) == RT_INVALID_ARGUMENT);
    // count == 0 is a no-op even with NULL pointers; NULL err is accepted.
    CHECK(rt_page_alloc(e, 0, nullptr, nullptr) == RT_OK);
    CHECK(rt_page_free(e, nullptr, 0, nullptr) == RT_OK);
    CHECK(rt_snapshot_alloc(e, 0, nullptr, nullptr) == RT_OK);
    CHECK(rt_snapshot_free(e, nullptr, 0, nullptr) == RT_OK);
    CHECK(rt_collect(e, 1, nullptr, nullptr) == RT_INVALID_ARGUMENT);
    rt_engine_destroy(e);
}

RT_TEST(page_and_snapshot_management) {
    rt_engine* e = create(nullptr);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    std::vector<rt_page_ref> pages(3);
    CHECK(rt_page_alloc(e, 3, pages.data(), &err) == RT_OK);
    for (auto& p : pages) CHECK(p.generation != 0);
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.pages_used == 3 && s.pages_free == 61);

    std::vector<rt_page_ref> too_many(65);
    CHECK(rt_page_alloc(e, 65, too_many.data(), &err) == RT_OUT_OF_PAGES);
    CHECK(err.status == RT_OUT_OF_PAGES);

    // Copy, spill, restore.
    CHECK(rt_page_copy(e, pages[0], pages[1], &err) == RT_OK);
    rt_host_ref host{};
    CHECK(rt_page_spill(e, pages[2], &host, &err) == RT_OK);
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.host_slots_free == 7);
    rt_page_ref restored{};
    CHECK(rt_page_restore(e, host, &restored, &err) == RT_OK);
    CHECK(restored.generation != 0);
    CHECK(rt_page_restore(e, host, &restored, &err) == RT_STALE_REF);  // host ref is now stale
    CHECK(rt_page_free(e, &pages[2], 1, &err) == RT_STALE_REF);         // spilled ref is stale
    pages[2] = restored;
    CHECK(rt_page_free(e, pages.data(), 3, &err) == RT_OK);
    CHECK(rt_page_free(e, pages.data(), 1, &err) == RT_STALE_REF);

    std::vector<rt_snapshot_ref> snaps(4);
    CHECK(rt_snapshot_alloc(e, 4, snaps.data(), &err) == RT_OK);
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.snapshots_free == 12);
    std::vector<rt_snapshot_ref> many(17);
    CHECK(rt_snapshot_alloc(e, 17, many.data(), &err) == RT_OUT_OF_PAGES);
    CHECK(rt_snapshot_free(e, snaps.data(), 4, &err) == RT_OK);
    CHECK(rt_snapshot_free(e, snaps.data(), 4, &err) == RT_STALE_REF);
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.pages_free == 64 && s.snapshots_free == 16 && s.host_slots_free == 8);
    rt_engine_destroy(e);
}

RT_TEST(prefill_two_sequences) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    PlanBuf b;
    build(b, {p.a, p.b}, 7);
    ResultBuf out;
    CHECK(run(e, w, b, out) == RT_OK);
    const rt_step_result& r = out.r;
    CHECK(r.status == RT_OK);
    CHECK(r.plan_id == 7);
    CHECK(r.seq_count == 2);
    CHECK(r.token_count == 2);
    CHECK(out.seqs[0].seq_id == 101 && out.seqs[1].seq_id == 202);
    CHECK(out.seqs[0].token_offset == 0 && out.seqs[0].token_count == 1);
    CHECK(out.seqs[1].token_offset == 1 && out.seqs[1].token_count == 1);
    CHECK(out.seqs[0].status == RT_OK && out.seqs[1].status == RT_OK);
    CHECK(out.seqs[0].accepted_drafts == 0);
    CHECK(out.seqs[0].snapshot_out.index == p.a.snap_out.index &&
          out.seqs[0].snapshot_out.generation == p.a.snap_out.generation);
    CHECK(out.tokens[0] < 256 && out.tokens[1] < 256);
    CHECK(r.logits_count == 256);  // only A emits logits
    CHECK(receipt_nonzero(r));

    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.in_flight == 0);
    CHECK(s.submitted == 1 && s.completed == 1);
    CHECK(s.pages_pinned == 0);
    rt_engine_destroy(e);
}

RT_TEST(determinism_across_fresh_engines) {
    ResultBuf out[2];
    std::vector<rt_page_ref> refs[2];
    for (int i = 0; i < 2; ++i) {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e);
        refs[i] = p.a.pages;
        refs[i].insert(refs[i].end(), p.b.pages.begin(), p.b.pages.end());
        PlanBuf b;
        build(b, {p.a, p.b}, 1);
        CHECK(run(e, w, b, out[i]) == RT_OK);
        rt_engine_destroy(e);
    }
    // Receipts cover page generations, so they can only match when fresh pools
    // hand out identical refs; check that assumption explicitly.
    CHECK(refs[0].size() == refs[1].size());
    for (size_t i = 0; i < refs[0].size() && i < refs[1].size(); ++i) CHECK(same_ref(refs[0][i], refs[1][i]));
    CHECK(out[0].r.token_count == out[1].r.token_count);
    CHECK(out[0].tokens == out[1].tokens);
    CHECK(std::memcmp(out[0].r.receipt_sha256, out[1].r.receipt_sha256, 32) == 0);
    CHECK(out[0].r.logits_count == out[1].r.logits_count);
    CHECK(std::memcmp(out[0].logits.data(), out[1].logits.data(), out[0].r.logits_count * sizeof(float)) == 0);
}

RT_TEST(batch_invariance) {
    ResultBuf alone, batched;
    {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e, /*with_b=*/false);
        PlanBuf b;
        build(b, {p.a}, 1);
        CHECK(run(e, w, b, alone) == RT_OK);
        rt_engine_destroy(e);
    }
    {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e);
        PlanBuf b;
        build(b, {p.a, p.b}, 1);
        CHECK(run(e, w, b, batched) == RT_OK);
        rt_engine_destroy(e);
    }
    CHECK(alone.r.status == RT_OK && batched.r.status == RT_OK);
    CHECK(alone.seq_tokens(0) == batched.seq_tokens(0));
    CHECK(alone.r.logits_count == 256 && batched.r.logits_count == 256);
    CHECK(std::memcmp(alone.logits.data(), batched.logits.data(), 256 * sizeof(float)) == 0);
    // Different plans => different receipts.
    CHECK(std::memcmp(alone.r.receipt_sha256, batched.r.receipt_sha256, 32) != 0);
}

RT_TEST(decode_continues_prefill) {
    std::vector<uint32_t> decoded[2];
    uint8_t receipts[2][32];
    for (int round = 0; round < 2; ++round) {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e, false);
        PlanBuf b;
        build(b, {p.a}, 1);
        ResultBuf pre;
        CHECK(run(e, w, b, pre) == RT_OK);
        CHECK(pre.r.status == RT_OK);

        // Decode one token: context 6, query 1 -> 7 positions -> still 2 pages.
        SeqIn d;
        d.id = p.a.id;
        d.query = pre.seq_tokens(0);
        d.context_len = 6;
        d.pages = p.a.pages;
        d.snap_in = pre.seqs[0].snapshot_out;
        d.snap_out = alloc_snap(e);
        d.emit_logits = 1;
        build(b, {d}, 2);
        ResultBuf dec;
        CHECK(run(e, w, b, dec) == RT_OK);
        CHECK(dec.r.status == RT_OK);
        CHECK(dec.r.seq_count == 1 && dec.seqs[0].token_count == 1);
        CHECK(dec.seqs[0].snapshot_out.index == d.snap_out.index &&
              dec.seqs[0].snapshot_out.generation == d.snap_out.generation);
        CHECK(receipt_nonzero(dec.r));

        // Second decode crosses a page boundary: context 7, query 1 -> 8 positions, 2 pages.
        SeqIn d2 = d;
        d2.query = dec.seq_tokens(0);
        d2.context_len = 7;
        d2.snap_in = d.snap_out;
        d2.snap_out = d.snap_in;  // reuse the prefill snapshot slot as output
        build(b, {d2}, 3);
        ResultBuf dec2;
        CHECK(run(e, w, b, dec2) == RT_OK);
        CHECK(dec2.r.status == RT_OK);

        decoded[round] = {pre.tokens[0], dec.tokens[0], dec2.tokens[0]};
        std::memcpy(receipts[round], dec2.r.receipt_sha256, 32);
        rt_engine_destroy(e);
    }
    CHECK(decoded[0] == decoded[1]);
    CHECK(std::memcmp(receipts[0], receipts[1], 32) == 0);
}

// Restart gate at the ABI level: prefill on engine 1, export the prefix pages
// and the recurrent snapshot, destroy engine 1, import them into a fresh
// engine 2 (different slot indices), and decode. The decode must equal the
// decode engine 1 would have produced (tokens and logits, bit for bit).
RT_TEST(state_io_restart_equals_continuous) {
    rt_engine_caps c{};
    std::vector<std::vector<float>> pages_saved;
    std::vector<float> snap_saved;
    std::vector<uint32_t> next_query;
    ResultBuf cont;  // continuous decode on engine 1
    {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        CHECK(rt_engine_describe(e, &c, nullptr) == RT_OK);
        CHECK(rt_kv_slot_count(e) == 3);
        uint64_t expect_base = 0;
        const uint32_t owners[3] = {0, 1, 3};
        for (uint32_t i = 0; i < 3; ++i) {
            rt_kv_slot_desc d{};
            CHECK(rt_kv_slot_get(e, i, &d, nullptr) == RT_OK);
            CHECK(d.base_float == expect_base);
            CHECK(d.kv_heads == 2 && d.head_dim == 8 && d.model_layer == owners[i]);
            expect_base += 2ull * c.page_tokens * d.kv_heads * d.head_dim;
        }
        CHECK(expect_base * 4 == c.page_bytes);
        rt_kv_slot_desc d{};
        CHECK(rt_kv_slot_get(e, 3, &d, nullptr) == RT_INVALID_ARGUMENT);
        CHECK(rt_kv_slot_count(nullptr) == 0);

        Prefill p = make_prefill(e, false);
        PlanBuf b;
        build(b, {p.a}, 1);
        ResultBuf pre;
        CHECK(run(e, w, b, pre) == RT_OK);
        CHECK(pre.r.status == RT_OK);
        next_query = pre.seq_tokens(0);
        for (rt_page_ref pg : p.a.pages) {
            std::vector<float> buf(c.page_bytes / 4, -1.0f);
            CHECK(rt_page_read(e, pg, buf.data(), buf.size(), nullptr) == RT_OK);
            pages_saved.push_back(buf);
        }
        snap_saved.assign(c.snapshot_bytes / 4, -1.0f);
        CHECK(rt_snapshot_read(e, pre.seqs[0].snapshot_out, snap_saved.data(), snap_saved.size(),
                               nullptr) == RT_OK);
        // Native-dtype (raw) copies equal the float copies byte for byte on an f32 pool; wrong sizes refused.
        {
            std::vector<uint8_t> raw(c.page_bytes, 0xAB);
            CHECK(rt_page_read_raw(e, p.a.pages[0], raw.data(), raw.size(), nullptr) == RT_OK);
            CHECK(std::memcmp(raw.data(), pages_saved[0].data(), raw.size()) == 0);
            std::vector<uint8_t> sraw(c.snapshot_bytes, 0xCD);
            CHECK(rt_snapshot_read_raw(e, pre.seqs[0].snapshot_out, sraw.data(), sraw.size(), nullptr) == RT_OK);
            CHECK(std::memcmp(sraw.data(), snap_saved.data(), sraw.size()) == 0);
            CHECK(rt_page_write_raw(e, p.a.pages[0], raw.data(), raw.size(), nullptr) == RT_OK);
            rt_error rerr{};
            CHECK(rt_page_read_raw(e, p.a.pages[0], raw.data(), raw.size() - 2, &rerr) == RT_INVALID_ARGUMENT);
            CHECK(rt_snapshot_write_raw(e, pre.seqs[0].snapshot_out, sraw.data(), sraw.size() + 4, &rerr) ==
                  RT_INVALID_ARGUMENT);
        }
        // Wrong sizes and stale refs are refused.
        rt_error err{};
        CHECK(rt_page_read(e, p.a.pages[0], pages_saved[0].data(), pages_saved[0].size() - 1, &err) ==
              RT_INVALID_ARGUMENT);
        CHECK(rt_snapshot_write(e, pre.seqs[0].snapshot_out, snap_saved.data(), snap_saved.size() + 1,
                                &err) == RT_INVALID_ARGUMENT);
        rt_page_ref stale = p.a.pages[0];
        stale.generation += 7;
        CHECK(rt_page_write(e, stale, pages_saved[0].data(), pages_saved[0].size(), &err) ==
              RT_STALE_REF);
        CHECK(rt_page_read(e, p.a.pages[0], nullptr, 1, &err) == RT_INVALID_ARGUMENT);

        SeqIn dd;
        dd.id = p.a.id;
        dd.query = next_query;
        dd.context_len = 6;
        dd.pages = p.a.pages;
        dd.snap_in = pre.seqs[0].snapshot_out;
        dd.snap_out = alloc_snap(e);
        dd.emit_logits = 1;
        build(b, {dd}, 2);
        CHECK(run(e, w, b, cont) == RT_OK);
        CHECK(cont.r.status == RT_OK);
        rt_engine_destroy(e);
    }
    {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        // Burn a few slots so the restored refs land on different indices.
        std::vector<rt_page_ref> burn = alloc_pages(e, 5);
        rt_snapshot_ref burn_s = alloc_snap(e);
        std::vector<rt_page_ref> pages = alloc_pages(e, 2);
        rt_snapshot_ref snap = alloc_snap(e);
        for (size_t i = 0; i < pages.size(); ++i)
            CHECK(rt_page_write(e, pages[i], pages_saved[i].data(), pages_saved[i].size(), nullptr) ==
                  RT_OK);
        CHECK(rt_snapshot_write(e, snap, snap_saved.data(), snap_saved.size(), nullptr) == RT_OK);
        std::vector<float> back(c.page_bytes / 4);
        CHECK(rt_page_read(e, pages[1], back.data(), back.size(), nullptr) == RT_OK);
        CHECK(std::memcmp(back.data(), pages_saved[1].data(), back.size() * 4) == 0);

        SeqIn dd;
        dd.id = 101;
        dd.query = next_query;
        dd.context_len = 6;
        dd.pages = pages;
        dd.snap_in = snap;
        dd.snap_out = alloc_snap(e);
        dd.emit_logits = 1;
        PlanBuf b;
        build(b, {dd}, 2);
        ResultBuf rest;
        CHECK(run(e, w, b, rest) == RT_OK);
        CHECK(rest.r.status == RT_OK);
        CHECK(rest.seq_tokens(0) == cont.seq_tokens(0));
        CHECK(std::memcmp(rest.logits.data(), cont.logits.data(), 256 * 4) == 0);
        // Receipts bind the plan's physical page/snapshot refs (by design), and
        // the restored refs differ, so restart equality is on tokens + logits.
        CHECK(receipt_nonzero(rest.r));
        CHECK(std::memcmp(rest.r.receipt_sha256, cont.r.receipt_sha256, 32) != 0);
        (void)burn;
        (void)burn_s;
        rt_engine_destroy(e);
    }
}

RT_TEST(busy_at_max_in_flight_one) {
    Waiter w;
    rt_engine* e = create(&w, 1);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    PlanBuf ba, bb;
    build(ba, {p.a}, 1);
    build(bb, {p.b}, 2);
    rt_error err{};
    uint64_t t1 = 0, t2 = 0;
    CHECK(rt_submit(e, &ba.plan, &t1, &err) == RT_OK);
    CHECK(rt_submit(e, &bb.plan, &t2, &err) == RT_BUSY);
    CHECK(err.status == RT_BUSY);
    CHECK(wait_done(w, t1));
    // A completed-but-uncollected ticket still holds its in-flight slot.
    CHECK(rt_submit(e, &bb.plan, &t2, &err) == RT_BUSY);
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.rejected == 2 && s.submitted == 1 && s.in_flight == 1);
    ResultBuf out;
    out.prepare(1, 8, 256);
    CHECK(rt_collect(e, t1, &out.r, &err) == RT_OK);
    CHECK(rt_submit(e, &bb.plan, &t2, &err) == RT_OK);
    CHECK(wait_done(w, t2));
    out.prepare(1, 8, 256);
    CHECK(rt_collect(e, t2, &out.r, &err) == RT_OK);
    rt_engine_destroy(e);
}

RT_TEST(not_ready_and_pinned_pages_busy) {
    Waiter w;
    w.gate_enabled = true;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    std::vector<rt_page_ref> spare = alloc_pages(e, 1);
    PlanBuf ba, bb;
    build(ba, {p.a}, 1);
    build(bb, {p.b}, 2);
    rt_error err{};
    uint64_t t1 = 0, t2 = 0;
    CHECK(rt_submit(e, &ba.plan, &t1, &err) == RT_OK);
    CHECK(wait_parked(w, 1));  // worker is parked inside t1's callback
    CHECK(rt_submit(e, &bb.plan, &t2, &err) == RT_OK);

    // t2 is queued behind the parked worker: deterministically not ready.
    ResultBuf out;
    out.prepare(1, 8, 256);
    CHECK(rt_collect(e, t2, &out.r, &err) == RT_NOT_READY);
    CHECK(err.status == RT_NOT_READY);

    // Its page and snapshot are pinned.
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.pages_pinned == 1);
    CHECK(s.in_flight == 2);
    rt_host_ref host{};
    CHECK(rt_page_free(e, p.b.pages.data(), 1, &err) == RT_BUSY);
    CHECK(rt_page_spill(e, p.b.pages[0], &host, &err) == RT_BUSY);
    CHECK(rt_page_copy(e, spare[0], p.b.pages[0], &err) == RT_BUSY);
    CHECK(rt_page_copy(e, p.b.pages[0], spare[0], &err) == RT_BUSY);
    CHECK(rt_snapshot_free(e, &p.b.snap_out, 1, &err) == RT_BUSY);
    {
        // State IO refuses pinned refs: an in-flight plan may be writing them.
        rt_engine_caps c{};
        CHECK(rt_engine_describe(e, &c, nullptr) == RT_OK);
        std::vector<float> pg(c.page_bytes / 4), sn(c.snapshot_bytes / 4);
        CHECK(rt_page_read(e, p.b.pages[0], pg.data(), pg.size(), &err) == RT_BUSY);
        std::vector<uint8_t> row(rt_page_row_bytes(e));
        CHECK(rt_page_row(e, p.b.pages[0], nullptr, 0, row.data(), row.size(), &err) == RT_BUSY);
        CHECK(rt_page_write(e, p.b.pages[0], pg.data(), pg.size(), &err) == RT_BUSY);
        CHECK(rt_snapshot_read(e, p.b.snap_out, sn.data(), sn.size(), &err) == RT_BUSY);
        CHECK(rt_snapshot_write(e, p.b.snap_out, sn.data(), sn.size(), &err) == RT_BUSY);
        rt_state_lease* lease = nullptr;
        uint32_t parts = 0;
        CHECK(rt_snapshot_lease(e, p.b.snap_out, &lease, &parts, &err) == RT_BUSY);
        CHECK(rt_snapshot_update_lease(e, p.b.snap_out, &lease, &parts, &err) == RT_BUSY);
        CHECK(lease == nullptr);
    }
    // t1's pages were unpinned before its callback ran.
    CHECK(rt_page_copy(e, p.a.pages[0], spare[0], &err) == RT_OK);

    // The callback is parked, yet collect works: it is not called under the lock.
    out.prepare(1, 8, 256);
    CHECK(rt_collect(e, t1, &out.r, &err) == RT_OK);

    open_gate(w);
    CHECK(wait_done(w, t2));
    out.prepare(1, 8, 256);
    CHECK(rt_collect(e, t2, &out.r, &err) == RT_OK);
    CHECK(rt_page_free(e, p.b.pages.data(), 1, &err) == RT_OK);
    CHECK(rt_snapshot_free(e, &p.b.snap_out, 1, &err) == RT_OK);
    rt_engine_destroy(e);
}

RT_TEST(not_ready_polling_converges) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    PlanBuf b;
    build(b, {p.a, p.b}, 1);
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, nullptr) == RT_OK);
    ResultBuf out;
    int32_t st = RT_NOT_READY;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (st == RT_NOT_READY && std::chrono::steady_clock::now() < deadline) {
        out.prepare(2, 8, 512);
        st = rt_collect(e, t, &out.r, nullptr);
    }
    CHECK(st == RT_OK);
    CHECK(out.r.status == RT_OK);
    rt_engine_destroy(e);
}

RT_TEST(unknown_ticket) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    ResultBuf out;
    out.prepare(1, 8, 256);
    rt_error err{};
    CHECK(rt_collect(e, 12345, &out.r, &err) == RT_UNKNOWN_TICKET);
    CHECK(err.status == RT_UNKNOWN_TICKET);
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    build(b, {p.a}, 1);
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(w, t));
    CHECK(rt_collect(e, t, &out.r, &err) == RT_OK);
    CHECK(rt_collect(e, t, &out.r, &err) == RT_UNKNOWN_TICKET);  // consumed
    rt_engine_destroy(e);
}

RT_TEST(collect_small_buffers_does_not_consume) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    PlanBuf b;
    build(b, {p.a, p.b}, 1);
    uint64_t t = 0;
    rt_error err{};
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(w, t));
    ResultBuf out;
    out.prepare(1, 8, 256);  // seq capacity 1 < 2
    CHECK(rt_collect(e, t, &out.r, &err) == RT_INVALID_ARGUMENT);
    CHECK(err.status == RT_INVALID_ARGUMENT && err.message[0] != '\0');
    out.prepare(2, 1, 256);  // token capacity 1 < 2
    CHECK(rt_collect(e, t, &out.r, &err) == RT_INVALID_ARGUMENT);
    out.prepare(2, 8, 0);  // logits NULL while A emits logits
    CHECK(rt_collect(e, t, &out.r, &err) == RT_INVALID_ARGUMENT);
    out.prepare(2, 8, 255);  // one float short
    CHECK(rt_collect(e, t, &out.r, &err) == RT_INVALID_ARGUMENT);
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.in_flight == 1);
    out.prepare(2, 2, 256);  // exact sizes
    CHECK(rt_collect(e, t, &out.r, &err) == RT_OK);
    CHECK(err.status == RT_OK);
    CHECK(out.r.token_count == 2 && out.r.logits_count == 256);
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.in_flight == 0);
    rt_engine_destroy(e);
}

RT_TEST(stale_refs_rejected_at_submit) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e, false);
    rt_error err{};
    rt_page_ref old = p.a.pages[1];
    CHECK(rt_page_free(e, &old, 1, &err) == RT_OK);
    PlanBuf b;
    build(b, {p.a}, 1);
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_STALE_REF);
    CHECK(err.status == RT_STALE_REF);

    // Stale snapshot ref.
    p.a.pages[1] = alloc_pages(e, 1)[0];
    rt_snapshot_ref snap = p.a.snap_out;
    CHECK(rt_snapshot_free(e, &snap, 1, &err) == RT_OK);
    build(b, {p.a}, 2);
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_STALE_REF);

    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.submitted == 0 && s.in_flight == 0 && s.pages_pinned == 0);
    rt_engine_destroy(e);
}

RT_TEST(invalid_plan_rejected_at_submit) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    build(b, {p.a}, 1);
    rt_error err{};
    uint64_t t = 0;
    b.seqs[0].first_position = 1;  // must equal context_len
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_INVALID_ARGUMENT);
    build(b, {p.a}, 1);
    b.plan.mode = RT_MODE_DETERMINISTIC | RT_MODE_FAST;  // exactly one mode
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_INVALID_ARGUMENT);
    build(b, {p.a}, 1);
    b.plan.abi_version = 9;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_INVALID_ARGUMENT);
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.submitted == 0 && s.pages_pinned == 0);
    rt_engine_destroy(e);
}

RT_TEST(draft_plan_completes_unsupported) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e, false);
    p.a.drafts = {42};
    PlanBuf b;
    build(b, {p.a}, 9);
    ResultBuf out;
    CHECK(run(e, w, b, out) == RT_OK);  // collect succeeds...
    CHECK(out.r.status == RT_UNSUPPORTED);  // ...and the plan status carries the failure
    CHECK(out.r.plan_id == 9);
    CHECK(out.r.seq_count == 1);
    CHECK(out.seqs[0].status == RT_UNSUPPORTED);
    CHECK(out.r.token_count == 0);
    CHECK(receipt_nonzero(out.r));
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(e, &s, nullptr) == RT_OK);
    CHECK(s.pages_pinned == 0 && s.in_flight == 0);
    rt_error err{};
    CHECK(rt_page_free(e, p.a.pages.data(), 2, &err) == RT_OK);
    rt_engine_destroy(e);
}

RT_TEST(destroy_with_uncollected_tickets) {
    {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e, false);
        PlanBuf b;
        build(b, {p.a}, 1);
        uint64_t t = 0;
        CHECK(rt_submit(e, &b.plan, &t, nullptr) == RT_OK);
        CHECK(wait_done(w, t));
        rt_engine_destroy(e);  // completed, never collected
    }
    {
        // Submit and destroy immediately: queued work drains and every
        // callback fires before destroy returns.
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e);
        PlanBuf ba, bb;
        build(ba, {p.a}, 1);
        build(bb, {p.b}, 2);
        uint64_t t1 = 0, t2 = 0;
        CHECK(rt_submit(e, &ba.plan, &t1, nullptr) == RT_OK);
        CHECK(rt_submit(e, &bb.plan, &t2, nullptr) == RT_OK);
        rt_engine_destroy(e);
        std::lock_guard<std::mutex> lk(w.m);
        CHECK(w.calls == 2);
        CHECK(w.done.count(t1) == 1 && w.done.count(t2) == 1);
    }
}

// ---------------------------------------------------------------- packet ASYNC-1

// Collects a done ticket into `out` (callback already seen).
int32_t collect_into(rt_engine* e, uint64_t t, uint32_t nseq, ResultBuf& out) {
    out.prepare(nseq, 64, 256u * nseq);
    rt_error err{};
    const int32_t st = rt_collect(e, t, &out.r, &err);
    if (st != RT_OK) std::fprintf(stderr, "  collect failed: %d %s\n", err.status, err.message);
    return st;
}

// The depth-2 loop: prefill and a relayed decode in flight together give the
// tokens and receipts of the same two steps run one at a time with the token
// in hand (packet ASYNC-1, RT_SEQ_RELAY).
RT_TEST(relayed_decode_equals_the_planned_decode) {
    std::vector<uint32_t> tokens[2];
    uint8_t receipts[2][2][32];
    for (int arm = 0; arm < 2; ++arm) {
        Waiter w;
        rt_engine* e = create(&w);
        CHECK(e != nullptr);
        if (!e) return;
        Prefill p = make_prefill(e, false);
        PlanBuf b1, b2;
        build(b1, {p.a}, 1);
        SeqIn d;
        d.id = p.a.id;
        d.context_len = 6;
        d.pages = p.a.pages;
        d.snap_in = p.a.snap_out;
        d.snap_out = alloc_snap(e);
        ResultBuf r1, r2;
        if (arm == 0) {
            // Depth 1: the decode is planned once the prefill's token is known.
            CHECK(run(e, w, b1, r1) == RT_OK);
            d.query = r1.seq_tokens(0);
            build(b2, {d}, 2);
            CHECK(run(e, w, b2, r2) == RT_OK);
        } else {
            // Depth 2: the decode is submitted before the prefill has run.
            d.query = {0};
            build(b2, {d}, 2);
            b2.seqs[0].flags = RT_SEQ_RELAY;
            uint64_t t1 = 0, t2 = 0;
            rt_error err{};
            CHECK(rt_submit(e, &b1.plan, &t1, &err) == RT_OK);
            CHECK(rt_submit(e, &b2.plan, &t2, &err) == RT_OK);
            CHECK(wait_done(w, t1) && wait_done(w, t2));
            CHECK(collect_into(e, t1, 1, r1) == RT_OK);
            CHECK(collect_into(e, t2, 1, r2) == RT_OK);
        }
        CHECK(r1.r.status == RT_OK && r2.r.status == RT_OK);
        tokens[arm] = {r1.tokens[0], r2.tokens[0]};
        std::memcpy(receipts[arm][0], r1.r.receipt_sha256, 32);
        std::memcpy(receipts[arm][1], r2.r.receipt_sha256, 32);
        rt_engine_destroy(e);
    }
    CHECK(tokens[0] == tokens[1]);
    CHECK(std::memcmp(receipts[0][0], receipts[1][0], 32) == 0);
    CHECK(std::memcmp(receipts[0][1], receipts[1][1], 32) == 0);
}

// After accepted drafts the relay is the step's last token, at the position behind them. Only the paged read of a GPU
// verifies drafts, so the rule is checked by itself.
RT_TEST(a_relay_goes_on_behind_the_accepted_drafts) {
    rt_seq_plan p{};
    p.context_len = 10;
    p.query_len = 1;
    p.draft_count = 3;
    rt::SeqOutput o;
    o.tokens = {7, 8, 9};
    o.accepted_drafts = 2;
    const rt::RelaySource r = rt::relay_source(4, p, o);
    CHECK(r.plan_id == 4 && r.has_token && r.token == 9 && r.next_pos == 13);
    o.tokens.clear();
    CHECK(!rt::relay_source(4, p, o).has_token);
}

// A relay whose source failed, or that names another position, fails that
// sequence alone with the reason; the other sequence of the step is served.
RT_TEST(an_unresolvable_relay_fails_its_sequence_alone) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e);
    PlanBuf b1, b2;
    build(b1, {p.a, p.b}, 1);
    ResultBuf r1;
    CHECK(run(e, w, b1, r1) == RT_OK);
    // A at the wrong position (5, the prefill ended it at 6); B correct.
    SeqIn a;
    a.id = p.a.id;
    a.query = {0};
    a.context_len = 5;
    a.pages = {p.a.pages[0], p.a.pages[1]};
    a.snap_in = r1.seqs[0].snapshot_out;
    a.snap_out = alloc_snap(e);
    SeqIn bq;
    bq.id = p.b.id;
    bq.query = {0};
    bq.context_len = 3;
    bq.pages = p.b.pages;
    bq.snap_in = r1.seqs[1].snapshot_out;
    bq.snap_out = alloc_snap(e);
    build(b2, {a, bq}, 2);
    b2.seqs[0].flags = RT_SEQ_RELAY;
    b2.seqs[1].flags = RT_SEQ_RELAY;
    uint64_t t2 = 0;
    rt_error err{};
    CHECK(rt_submit(e, &b2.plan, &t2, &err) == RT_OK);
    CHECK(wait_done(w, t2));
    ResultBuf r2;
    r2.prepare(2, 64, 512);
    rt_step_detail det{};
    CHECK(rt_collect_detail(e, t2, &r2.r, &det, &err) == RT_OK);
    CHECK(r2.r.status == RT_INVALID_ARGUMENT);
    CHECK(r2.seqs[0].status == RT_INVALID_ARGUMENT && r2.seqs[0].token_count == 0);
    CHECK(r2.seqs[1].status == RT_OK && r2.seqs[1].token_count == 1);
    CHECK(std::string(det.failure.message).find("relay: the step run before this one ended the sequence at another position") !=
          std::string::npos);
    CHECK(std::string(det.failure.message).find("context_len=5") != std::string::npos);

    // A relay with no source at all (the step before had no such sequence).
    SeqIn c = bq;
    c.context_len = 4;
    c.snap_in = r2.seqs[1].snapshot_out;
    c.snap_out = alloc_snap(e);
    c.pages = {p.b.pages[0], alloc_pages(e, 1)[0]};
    PlanBuf b3;
    build(b3, {c}, 3);
    b3.seqs[0].flags = RT_SEQ_RELAY;
    b3.seqs[0].seq_id = 999;
    uint64_t t3 = 0;
    CHECK(rt_submit(e, &b3.plan, &t3, &err) == RT_OK);
    CHECK(wait_done(w, t3));
    ResultBuf r3;
    r3.prepare(1, 64, 256);
    rt_step_detail det3{};
    CHECK(rt_collect_detail(e, t3, &r3.r, &det3, &err) == RT_OK);
    CHECK(r3.seqs[0].status == RT_INVALID_ARGUMENT);
    CHECK(std::string(det3.failure.message).find("has no output for the sequence") != std::string::npos);
    rt_engine_destroy(e);
}

RT_TEST(a_malformed_relay_is_refused_at_submit) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    SeqIn d;
    d.id = p.a.id;
    d.context_len = 6;
    d.pages = p.a.pages;
    d.snap_in = p.a.snap_out;
    d.snap_out = alloc_snap(e);
    struct Case {
        const char* name;
        std::vector<uint32_t> query;
        uint32_t flags;
        const char* says;
    };
    const Case cases[] = {
        {"placeholder not 0", {5}, RT_SEQ_RELAY, "placeholder token 0"},
        {"two rows", {0, 0}, RT_SEQ_RELAY, "RT_SEQ_RELAY needs query_len 1"},
        {"unknown flag", {0}, 2u, "must be 0 or RT_SEQ_RELAY"},
    };
    for (const Case& k : cases) {
        SeqIn q = d;
        q.query = k.query;
        if (k.query.size() == 2) q.context_len = 5;
        build(b, {q}, 7);
        b.seqs[0].flags = k.flags;
        uint64_t t = 0;
        rt_error err{};
        const int32_t st = rt_submit(e, &b.plan, &t, &err);
        if (st != RT_INVALID_ARGUMENT || std::string(err.message).find(k.says) == std::string::npos) {
            std::fprintf(stderr, "  case %s: status=%d message=%s\n", k.name, st, err.message);
            CHECK(false);
        }
    }
    rt_engine_destroy(e);
}

// Step capture holds what the step left in the pages it wrote and its
// snapshot_out: the same bytes a live read gives once nothing else runs.
RT_TEST(step_capture_holds_what_a_live_read_gives) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    CHECK(rt_engine_set_capture(e, 2, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_set_capture(e, 1, &err) == RT_OK);
    rt_engine_caps c{};
    CHECK(rt_engine_describe(e, &c, &err) == RT_OK);
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    build(b, {p.a}, 1);
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(rt_engine_set_capture(e, 0, &err) == RT_BUSY);
    CHECK(wait_done(w, t));
    std::vector<uint8_t> cap(c.page_bytes), live(c.page_bytes);
    CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, p.a.pages[0].index, p.a.pages[0].generation, cap.data(),
                          cap.size(), &err) == RT_UNKNOWN_TICKET);  // not collected yet
    ResultBuf r;
    CHECK(collect_into(e, t, 1, r) == RT_OK);
    for (const rt_page_ref& pg : p.a.pages) {
        CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, pg.index, pg.generation, cap.data(), cap.size(), &err) == RT_OK);
        CHECK(rt_page_read_raw(e, pg, live.data(), live.size(), &err) == RT_OK);
        CHECK(cap == live);
    }
    std::vector<uint8_t> scap(c.snapshot_bytes), slive(c.snapshot_bytes);
    CHECK(rt_capture_read(e, t, RT_CAPTURE_SNAPSHOT, p.a.snap_out.index, p.a.snap_out.generation, scap.data(),
                          scap.size(), &err) == RT_OK);
    CHECK(rt_snapshot_read_raw(e, p.a.snap_out, slive.data(), slive.size(), &err) == RT_OK);
    CHECK(scap == slive);
    // A page the step did not write was not captured, and a wrong size is refused.
    const std::vector<rt_page_ref> other = alloc_pages(e, 1);
    CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, other[0].index, other[0].generation, cap.data(), cap.size(),
                          &err) == RT_INVALID_ARGUMENT);
    CHECK(std::string(err.message).find("did not capture this ref") != std::string::npos);
    CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, p.a.pages[0].index, p.a.pages[0].generation, cap.data(),
                          cap.size() - 4, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_capture_release(e, t, &err) == RT_OK);
    CHECK(rt_capture_release(e, t, &err) == RT_UNKNOWN_TICKET);
    CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, p.a.pages[0].index, p.a.pages[0].generation, cap.data(),
                          cap.size(), &err) == RT_UNKNOWN_TICKET);
    rt_engine_destroy(e);
}

// Packet STATE-ADD. A page's rows are its bytes and no others: every row, each slot's K and V at the floats the page
// layout states, out of the live page and out of a copy of it.
RT_TEST(a_page_s_rows_are_the_page) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    rt_engine_caps c{};
    CHECK(rt_engine_describe(e, &c, &err) == RT_OK);
    const uint64_t esz = 4;
    std::vector<uint8_t> page(c.page_bytes);
    for (size_t i = 0; i < page.size(); ++i) page[i] = uint8_t(i * 7 + i / 251);
    const rt_page_ref pg = alloc_pages(e, 1)[0];
    CHECK(rt_page_write_raw(e, pg, page.data(), page.size(), &err) == RT_OK);
    const uint64_t bytes = rt_page_row_bytes(e);
    CHECK(bytes * c.page_tokens == c.page_bytes);
    std::vector<uint8_t> again(page.size()), live(bytes), copied(bytes);
    for (uint32_t row = 0; row < c.page_tokens; ++row) {
        CHECK(rt_page_row(e, pg, nullptr, row, live.data(), bytes, &err) == RT_OK);
        CHECK(rt_page_row(e, rt_page_ref{}, page.data(), row, copied.data(), bytes, &err) == RT_OK);
        CHECK(live == copied);
        uint64_t at = 0;
        for (uint32_t i = 0; i < rt_kv_slot_count(e); ++i) {
            rt_kv_slot_desc s{};
            CHECK(rt_kv_slot_get(e, i, &s, &err) == RT_OK);
            const uint64_t width = uint64_t(s.kv_heads) * s.head_dim;
            for (uint64_t kv = 0; kv < 2; ++kv, at += width * esz)
                std::copy_n(live.data() + at, width * esz,
                            again.data() + (s.base_float + (kv * c.page_tokens + row) * width) * esz);
        }
        CHECK(at == bytes);
    }
    CHECK(again == page);
    CHECK(rt_page_row_bytes(nullptr) == 0);
    CHECK(rt_page_row(e, pg, nullptr, c.page_tokens, live.data(), bytes, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_row(e, pg, nullptr, 0, live.data(), bytes - 4, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_row(e, pg, nullptr, 0, nullptr, bytes, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_free(e, &pg, 1, &err) == RT_OK);
    CHECK(rt_page_row(e, pg, nullptr, 0, live.data(), bytes, &err) == RT_STALE_REF);
    rt_engine_destroy(e);
}

// Packet STATE-ADD. A step of one token says what it added to the state, live and captured alike; a prompt's does not,
// nor does a state that something else wrote since.
RT_TEST(a_step_says_what_it_added_until_its_state_is_replaced) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    CHECK(rt_engine_set_capture(e, 1, &err) == RT_OK);
    rt_engine_caps c{};
    CHECK(rt_engine_describe(e, &c, &err) == RT_OK);
    const auto bytes_of = [&](int32_t status, rt_state_lease* lease, uint32_t parts) {
        std::vector<uint8_t> out;
        CHECK(status == RT_OK);
        if (!lease) return out;
        CHECK(parts == 1);
        const void* data = nullptr;
        uint64_t n = 0;
        CHECK(rt_state_lease_read(lease, &data, &n, 1, &err) == RT_OK);
        out.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + n);
        rt_state_lease_free(lease);
        return out;
    };
    const auto live = [&](rt_snapshot_ref s) {
        rt_state_lease* lease = nullptr;
        uint32_t parts = 0;
        const int32_t status = rt_snapshot_update_lease(e, s, &lease, &parts, &err);
        return bytes_of(status, lease, parts);
    };
    const auto captured = [&](uint64_t t, rt_snapshot_ref s) {
        rt_state_lease* lease = nullptr;
        uint32_t parts = 0;
        const int32_t status = rt_capture_update_lease(e, t, s, &lease, &parts, &err);
        return bytes_of(status, lease, parts);
    };
    const auto step = [&](SeqIn& s, uint64_t id) {
        PlanBuf b;
        build(b, {s}, id);
        uint64_t t = 0;
        CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
        CHECK(wait_done(w, t));
        ResultBuf r;
        CHECK(collect_into(e, t, 1, r) == RT_OK);
        return t;
    };
    Prefill p = make_prefill(e, false);
    const uint64_t t1 = step(p.a, 1);
    CHECK(live(p.a.snap_out).empty());
    CHECK(captured(t1, p.a.snap_out).empty());

    SeqIn one = p.a;
    one.context_len = uint32_t(p.a.query.size());
    one.query = {7};
    one.snap_in = p.a.snap_out;
    one.snap_out = alloc_snap(e);
    const uint64_t t2 = step(one, 2);
    const std::vector<uint8_t> added = live(one.snap_out);
    CHECK(added.size() == c.snapshot_bytes);  // the reference model's state is a sum over all its floats
    CHECK(captured(t2, one.snap_out) == added);
    std::vector<uint8_t> state(c.snapshot_bytes);
    CHECK(rt_snapshot_read_raw(e, one.snap_out, state.data(), state.size(), &err) == RT_OK);
    CHECK(state != added);
    CHECK(live(one.snap_out) == added);  // a read changes nothing

    rt_state_lease* held = nullptr;
    uint32_t parts = 0;
    CHECK(rt_snapshot_update_lease(e, one.snap_out, &held, &parts, &err) == RT_OK);
    CHECK(held != nullptr);
    CHECK(rt_snapshot_write_raw(e, one.snap_out, state.data(), state.size(), &err) == RT_OK);
    CHECK(live(one.snap_out).empty());
    CHECK(captured(t2, one.snap_out) == added);  // as the step left it
    CHECK(bytes_of(RT_OK, held, parts) == added);
    rt_state_lease* none = nullptr;
    CHECK(rt_capture_update_lease(e, t2, p.a.snap_out, &none, &parts, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_capture_release(e, t2, &err) == RT_OK);
    CHECK(rt_capture_update_lease(e, t2, one.snap_out, &none, &parts, &err) == RT_UNKNOWN_TICKET);
    CHECK(none == nullptr);

    // A slot taken again starts without one.
    SeqIn two = one;
    two.snap_out = alloc_snap(e);
    step(two, 3);
    CHECK(!live(two.snap_out).empty());
    CHECK(rt_snapshot_free(e, &two.snap_out, 1, &err) == RT_OK);
    const rt_snapshot_ref again = alloc_snap(e);
    CHECK(again.index != two.snap_out.index || live(again).empty());
    rt_engine_destroy(e);
}

// A step that ran and failed is captured all the same: the driver at depth 2
// records a failed step from its capture, and a missing one is a broken
// engine contract there (review finding 3, async-depth2-R15).
RT_TEST(a_failed_step_is_captured_too) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    CHECK(rt_engine_set_capture(e, 1, &err) == RT_OK);
    rt_engine_caps c{};
    CHECK(rt_engine_describe(e, &c, &err) == RT_OK);
    Prefill p = make_prefill(e, false);
    p.a.drafts = {42, 43, 44};  // positions 6 to 8: the last is alone on a third page
    p.a.pages.push_back(alloc_pages(e, 1)[0]);
    PlanBuf b;
    build(b, {p.a}, 9);
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(w, t));
    ResultBuf r;
    CHECK(collect_into(e, t, 1, r) == RT_OK);
    CHECK(r.r.status == RT_UNSUPPORTED);
    std::vector<uint8_t> cap(c.page_bytes), live(c.page_bytes);
    for (const rt_page_ref& pg : p.a.pages) {
        CHECK(rt_capture_read(e, t, RT_CAPTURE_PAGE, pg.index, pg.generation, cap.data(), cap.size(), &err) == RT_OK);
        CHECK(rt_page_read_raw(e, pg, live.data(), live.size(), &err) == RT_OK);
        CHECK(cap == live);
    }
    CHECK(rt_capture_release(e, t, &err) == RT_OK);
    CHECK(rt_page_free(e, p.a.pages.data(), 3, &err) == RT_OK);
    rt_engine_destroy(e);
}

// Captures are bounded: past RT_CAPTURE_MAX_HELD unreleased ones, submit
// refuses until one is released.
RT_TEST(unreleased_captures_bound_submit) {
    Waiter w;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    rt_error err{};
    CHECK(rt_engine_set_capture(e, 1, &err) == RT_OK);
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    build(b, {p.a}, 1);
    std::vector<uint64_t> held;
    for (uint32_t i = 0; i < RT_CAPTURE_MAX_HELD; ++i) {
        ResultBuf r;
        uint64_t t = 0;
        CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
        CHECK(wait_done(w, t));
        CHECK(collect_into(e, t, 1, r) == RT_OK);
        held.push_back(t);
    }
    uint64_t t = 0;
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_BUSY);
    CHECK(std::string(err.message).find("release them first") != std::string::npos);
    CHECK(rt_capture_release(e, held[0], &err) == RT_OK);
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(w, t));
    rt_engine_destroy(e);
}

// end_sequence refuses only while a step that names the sequence is in flight.
RT_TEST(end_sequence_refuses_only_for_its_own_step) {
    Waiter w;
    w.gate_enabled = true;
    rt_engine* e = create(&w);
    CHECK(e != nullptr);
    if (!e) return;
    Prefill p = make_prefill(e, false);
    PlanBuf b;
    build(b, {p.a}, 1);
    uint64_t t = 0;
    rt_error err{};
    CHECK(rt_submit(e, &b.plan, &t, &err) == RT_OK);
    CHECK(wait_parked(w, 1));
    CHECK(rt_engine_idle(e, &err) == RT_NOT_READY);
    CHECK(std::strstr(err.message, "a completion callback has not returned") != nullptr);
    CHECK(rt_engine_set_overlap(e, 1, &err) == RT_BUSY);
    // The ticket is done (its callback is parked): no step names 101 now.
    CHECK(rt_engine_end_sequence(e, p.a.id, &err) == RT_OK);
    PlanBuf b2;
    SeqIn q = p.a;
    q.id = 303;
    q.pages = alloc_pages(e, 2);
    q.snap_out = alloc_snap(e);
    build(b2, {q}, 2);
    uint64_t t2 = 0;
    CHECK(rt_submit(e, &b2.plan, &t2, &err) == RT_OK);  // queued behind the parked worker
    CHECK(rt_engine_end_sequence(e, 303, &err) == RT_BUSY);
    CHECK(std::string(err.message).find("a step that names this sequence is in flight") != std::string::npos);
    CHECK(rt_engine_end_sequence(e, p.a.id, &err) == RT_OK);
    open_gate(w);
    CHECK(wait_done(w, t2));
    rt_engine_destroy(e);
}

// Outside audit 2026-12-19 (ONE_MIND.md 8.4.21). The engine tells its executor that a pool is about to change
// before it changes one; the MLX executor answers by dropping the step it holds ahead.
// A call that is refused changes nothing, so it must not send that signal: before the fix a stale ref passed to
// rt_page_free stalled the executor and threw away its overlap for nothing. The count is the engine's own
// (rt_testing.h); each refusal below leaves it where it was, and each accepted call moves it by one.
RT_TEST(a_refused_pool_call_does_not_tell_the_executor_the_pools_changed) {
#ifdef RT_TESTING
    rt_engine* e = create(nullptr);
    CHECK(e != nullptr);
    if (!e) return;
    rt_engine_caps c{};
    CHECK(rt_engine_describe(e, &c, nullptr) == RT_OK);
    std::vector<rt_page_ref> pages = alloc_pages(e, 3);
    rt_snapshot_ref snap = alloc_snap(e);
    const rt_page_ref stale{pages[0].index, pages[0].generation + 1};
    const rt_snapshot_ref stale_snap{snap.index, snap.generation + 1};
    std::vector<uint8_t> raw(c.page_bytes, 0);
    std::vector<uint8_t> sraw(c.snapshot_bytes, 0);
    std::vector<float> floats(c.page_bytes / 4, 0.0f);
    rt_error err{};
    const uint64_t before = rt_testing_pool_changes(e);

    // Refusals: stale ref, duplicate in the list, a page copied onto itself, a wrong byte count.
    CHECK(rt_page_free(e, &stale, 1, &err) == RT_STALE_REF);
    const rt_page_ref dup[] = {pages[0], pages[1], pages[0]};
    CHECK(rt_page_free(e, dup, 3, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_copy(e, stale, pages[1], &err) == RT_STALE_REF);
    CHECK(rt_page_copy(e, pages[1], stale, &err) == RT_STALE_REF);
    CHECK(rt_page_copy(e, pages[1], pages[1], &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_free(e, &stale_snap, 1, &err) == RT_STALE_REF);
    CHECK(rt_page_write(e, stale, floats.data(), floats.size(), &err) == RT_STALE_REF);
    CHECK(rt_page_write(e, pages[0], floats.data(), floats.size() - 1, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_page_write_raw(e, stale, raw.data(), raw.size(), &err) == RT_STALE_REF);
    CHECK(rt_page_write_raw(e, pages[0], raw.data(), raw.size() - 2, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_snapshot_write_raw(e, stale_snap, sraw.data(), sraw.size(), &err) == RT_STALE_REF);
    CHECK(rt_snapshot_write_raw(e, snap, sraw.data(), sraw.size() + 4, &err) == RT_INVALID_ARGUMENT);
    rt_host_ref host{};
    CHECK(rt_page_spill(e, stale, &host, &err) == RT_STALE_REF);
    CHECK(rt_testing_pool_changes(e) == before);
    if (rt_testing_pool_changes(e) != before) {
        std::fprintf(stderr, "  refused calls moved the count by %llu\n",
                     static_cast<unsigned long long>(rt_testing_pool_changes(e) - before));
    }

    // Each accepted call sends the signal once.
    CHECK(rt_page_copy(e, pages[0], pages[1], &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 1);
    CHECK(rt_page_write_raw(e, pages[0], raw.data(), raw.size(), &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 2);
    CHECK(rt_snapshot_write_raw(e, snap, sraw.data(), sraw.size(), &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 3);
    CHECK(rt_page_spill(e, pages[2], &host, &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 4);
    CHECK(rt_page_free(e, pages.data(), 2, &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 5);
    CHECK(rt_snapshot_free(e, &snap, 1, &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 6);
    CHECK(rt_page_write(e, pages[2], floats.data(), floats.size(), &err) == RT_STALE_REF);  // spilled: its slot is free
    CHECK(rt_testing_pool_changes(e) == before + 6);
    pages = alloc_pages(e, 1);
    snap = alloc_snap(e);
    std::vector<float> sfloats(c.snapshot_bytes / 4, 0.0f);
    CHECK(rt_page_write(e, pages[0], floats.data(), floats.size(), &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 7);
    CHECK(rt_snapshot_write(e, snap, sfloats.data(), sfloats.size(), &err) == RT_OK);
    CHECK(rt_testing_pool_changes(e) == before + 8);
    CHECK(rt_testing_pool_changes(nullptr) == 0);
    rt_engine_destroy(e);
#endif
}

RT_TEST_MAIN()

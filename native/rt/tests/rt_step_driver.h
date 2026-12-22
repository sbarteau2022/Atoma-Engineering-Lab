// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// A small driver over the plain C ABI v3: builds models from the layer kinds
// the ABI defines, runs batched prefill and a greedy or seeded decode loop,
// and hands every step result to a visitor. It uses only v3 calls so the same
// file compiles against the sandboxed source and against the refactored
// engine (tests/run_parity.sh builds it both ways).
#pragma once
#include "rt_abi.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace rt_drive {

inline rt_layer_desc attn(uint32_t q, uint32_t kv, uint32_t hd, uint32_t window = 0,
                          uint32_t mlp = RT_MLP_DENSE, int32_t kv_source = -1) {
    rt_layer_desc l{};
    l.kind = window ? RT_LAYER_SLIDING_ATTENTION : RT_LAYER_FULL_ATTENTION;
    l.mlp_kind = mlp;
    l.window = window;
    l.q_heads = q;
    l.kv_heads = kv;
    l.head_dim = hd;
    l.attn_scale = 1.0f / std::sqrt(float(hd));
    l.kv_source = kv_source;
    return l;
}
inline rt_layer_desc with_rope_interleaved(rt_layer_desc l, uint32_t dims) {
    l.position_scheme = RT_POS_ROPE;
    l.rope_dims = dims;
    l.rope_freq_dims = dims;
    l.rope_layout = RT_ROPE_INTERLEAVED;
    l.rope_theta = 10000.0f;
    return l;
}
inline rt_layer_desc with_half_split(rt_layer_desc l, bool tppe) {
    l.position_scheme = tppe ? RT_POS_TPPE : RT_POS_ROPE;
    l.rope_dims = l.head_dim;
    l.rope_split = l.head_dim / 2;
    l.rope_freq_dims = l.head_dim;
    l.rope_layout = RT_ROPE_HALF_SPLIT;
    l.rope_theta = tppe ? 0.0f : 10000.0f;
    return l;
}
inline rt_layer_desc state(uint64_t bytes, uint32_t kind) {
    rt_layer_desc l{};
    l.kind = kind;
    l.mlp_kind = RT_MLP_DENSE;
    l.kv_source = -1;
    l.state_bytes = bytes;
    return l;
}
inline rt_layer_desc mlp_only(uint32_t mlp) {
    rt_layer_desc l{};
    l.kind = RT_LAYER_MLP_ONLY;
    l.mlp_kind = mlp;
    l.kv_source = -1;
    return l;
}

// The TPPE parameters the source froze for its RoPE/TPPE A/B (test_rope_tppe_ab.cpp).
inline rt_tppe_desc frozen_tppe() {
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

struct Model {
    std::string name;
    std::vector<rt_layer_desc> layers;
    rt_tppe_desc tppe{};
    bool has_tppe = false;
    uint32_t vocab = 256;
    uint32_t hidden = 32;

    rt_model_desc desc() const {
        rt_model_desc m{};
        m.abi_version = RT_ABI_VERSION;
        m.layer_count = uint32_t(layers.size());
        m.layers = layers.data();
        m.hidden_size = hidden;
        m.vocab_size = vocab;
        uint64_t st = 0;
        for (const rt_layer_desc& l : layers) st += l.state_bytes;
        m.recurrent_state_bytes = st;
        m.dtype = RT_DTYPE_F32;
        m.tppe = has_tppe ? &tppe : nullptr;
        for (int i = 0; i < 32; ++i) m.weights_sha256[i] = uint8_t(i * 7 + 3);
        return m;
    }
    bool recurrent() const {
        for (const rt_layer_desc& l : layers)
            if (l.state_bytes) return true;
        return false;
    }
};

// One model per family the ABI can describe today (ONE_MIND.md 3.4 item 2):
// dense attention with a gated-delta recurrence (the HGDN shape), sliding
// window plus KV sharing plus MoE feed-forward, Mamba2 state layers with an
// MLP-only block, and TPPE positions.
inline std::vector<Model> model_set() {
    std::vector<Model> v;
    {
        Model m;
        m.name = "hgdn_dense";
        m.layers = {with_rope_interleaved(attn(4, 2, 8), 8), with_rope_interleaved(attn(4, 2, 8), 8),
                    state(256, RT_LAYER_GATED_DELTA), with_rope_interleaved(attn(4, 2, 8), 8)};
        v.push_back(m);
    }
    {
        Model m;
        m.name = "sliding_shared_moe";
        m.layers = {with_half_split(attn(4, 2, 16, 0, RT_MLP_MOE), false),
                    with_half_split(attn(4, 2, 16, 6, RT_MLP_MOE), false),
                    with_half_split(attn(4, 2, 16, 0, RT_MLP_MOE, 0), false), mlp_only(RT_MLP_MOE)};
        v.push_back(m);
    }
    {
        Model m;
        m.name = "mamba2_mix";
        m.layers = {state(128, RT_LAYER_MAMBA2), attn(2, 1, 8), state(64, RT_LAYER_MAMBA2),
                    mlp_only(RT_MLP_DENSE), state(64, RT_LAYER_GATED_DELTA)};
        v.push_back(m);
    }
    {
        Model m;
        m.name = "tppe_positions";
        m.tppe = frozen_tppe();
        m.has_tppe = true;
        m.layers = {with_half_split(attn(4, 2, 16), true), state(64, RT_LAYER_GATED_DELTA),
                    with_half_split(attn(4, 2, 16), true)};
        v.push_back(m);
    }
    return v;
}

struct Waiter {
    std::mutex m;
    std::condition_variable cv;
    std::set<uint64_t> done;
};
inline void on_complete(void* ctx, uint64_t ticket) {
    auto* w = static_cast<Waiter*>(ctx);
    std::lock_guard<std::mutex> lk(w->m);
    w->done.insert(ticket);
    w->cv.notify_all();
}
inline bool wait_done(Waiter& w, uint64_t ticket) {
    std::unique_lock<std::mutex> lk(w.m);
    return w.cv.wait_for(lk, std::chrono::seconds(60), [&] { return w.done.count(ticket) != 0; });
}

[[noreturn]] inline void die(const char* what, const rt_error& err) {
    std::fprintf(stderr, "rt_step_driver: %s: status %d: %s\n", what, err.status, err.message);
    std::exit(2);
}

struct Seq {
    uint64_t id = 0;
    uint32_t context_len = 0;
    std::vector<rt_page_ref> pages;
    rt_snapshot_ref snap{};       // state after context_len tokens; none at 0
    std::vector<uint32_t> next;   // query tokens for the next step
    rt_sample_spec sample{};
    std::vector<uint32_t> emitted;
};

struct StepBuf {
    std::vector<rt_seq_plan> seqs;
    std::vector<uint32_t> tokens, cu;
    std::vector<rt_page_ref> bt;
    std::vector<rt_snapshot_ref> snap_out;
    rt_step_plan plan{};
    std::vector<rt_seq_result> rseqs;
    std::vector<uint32_t> rtokens;
    std::vector<float> rlogits;
    rt_step_result result{};
};

// Called after each successful collect, before the driver advances the
// sequences. `collect` is how the caller collects (rt_collect or, in the
// refactored engine, rt_collect_detail); it must fill b.result.
using CollectFn = std::function<int32_t(rt_engine*, uint64_t, rt_step_result*, rt_error*)>;

// The failure text of the last step collected through rt_collect on this thread, when the step failed but the
// collect itself succeeded (a sequence refused by the executor): rt_step_result carries only the status, so the
// driver collects with rt_collect_detail and keeps the step's own message for the report in `advance`.
inline std::string& last_step_failure() {
    static thread_local std::string text;
    return text;
}

inline int32_t rt_collect_keeping_failure(rt_engine* e, uint64_t ticket, rt_step_result* out, rt_error* err) {
    rt_step_detail d{};
    const int32_t st = rt_collect_detail(e, ticket, out, &d, err);
    last_step_failure() = (st == RT_OK && out->status != RT_OK) ? std::string(d.failure.message) : std::string();
    return st;
}

class Driver {
public:
    // `cb` and `cb_ctx` replace the driver's own completion callback (a test
    // that parks or breaks the callback passes its own); the default signals
    // waiter().
    Driver(const Model& model, uint32_t page_tokens, uint32_t page_count, uint32_t snapshot_count,
           uint32_t max_in_flight = 1, rt_complete_fn cb = nullptr, void* cb_ctx = nullptr)
        : model_(model), page_tokens_(page_tokens) {
        const rt_model_desc m = model_.desc();
        rt_pool_desc p{};
        p.page_tokens = page_tokens;
        p.page_count = page_count;
        p.host_page_count = 0;
        p.snapshot_count = snapshot_count;
        p.max_in_flight = max_in_flight;
        p.executor = RT_EXECUTOR_REFERENCE;
        rt_error err{};
        engine_ = cb ? rt_engine_create(&m, &p, cb, cb_ctx, &err)
                     : rt_engine_create(&m, &p, on_complete, &waiter_, &err);
        if (!engine_) die("rt_engine_create", err);
    }
    // The engine comes from `make`, which is handed the driver's completion
    // callback and its context (a test that opens real weights through
    // rt_engine_create_mlx_conv builds the engine itself).
    using EngineFactory = std::function<rt_engine*(rt_complete_fn, void*, rt_error*)>;
    Driver(const Model& model, uint32_t page_tokens, const EngineFactory& make)
        : model_(model), page_tokens_(page_tokens) {
        rt_error err{};
        engine_ = make(on_complete, &waiter_, &err);
        if (!engine_) die("engine factory", err);
    }
    ~Driver() { rt_engine_destroy(engine_); }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    rt_engine* engine() { return engine_; }
    uint32_t vocab() const { return model_.vocab; }

    // Builds the plan for one step over `seqs` (each runs its `next` tokens).
    void build(StepBuf& b, std::vector<Seq>& seqs, uint64_t plan_id, uint32_t emit_logits) {
        b = StepBuf{};
        b.cu.push_back(0);
        for (Seq& s : seqs) {
            const uint32_t total = s.context_len + uint32_t(s.next.size());
            const uint32_t need = (total + page_tokens_ - 1) / page_tokens_;
            while (s.pages.size() < need) {
                rt_page_ref r{};
                rt_error err{};
                if (rt_page_alloc(engine_, 1, &r, &err) != RT_OK) die("rt_page_alloc", err);
                s.pages.push_back(r);
            }
            rt_seq_plan p{};
            p.seq_id = s.id;
            p.query_len = uint32_t(s.next.size());
            p.context_len = s.context_len;
            p.first_position = s.context_len;
            p.block_offset = uint32_t(b.bt.size());
            p.block_count = need;
            rt_snapshot_ref out{};
            if (model_.recurrent()) {
                rt_error err{};
                if (rt_snapshot_alloc(engine_, 1, &out, &err) != RT_OK) die("rt_snapshot_alloc", err);
                p.snapshot_in = s.snap;
                p.snapshot_out = out;
            }
            b.snap_out.push_back(out);
            p.sample = s.sample;
            p.emit_logits = emit_logits;
            b.seqs.push_back(p);
            b.tokens.insert(b.tokens.end(), s.next.begin(), s.next.end());
            b.cu.push_back(uint32_t(b.tokens.size()));
            b.bt.insert(b.bt.end(), s.pages.begin(), s.pages.begin() + need);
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
        b.rseqs.assign(b.seqs.size(), rt_seq_result{});
        b.rtokens.assign(b.seqs.size() * 4, 0);
        b.rlogits.assign(emit_logits ? uint64_t(model_.vocab) * b.seqs.size() : 0, 0.0f);
        b.result = rt_step_result{};
        b.result.seqs = b.rseqs.data();
        b.result.seq_capacity = uint32_t(b.rseqs.size());
        b.result.tokens = b.rtokens.data();
        b.result.token_capacity = uint32_t(b.rtokens.size());
        b.result.logits = b.rlogits.empty() ? nullptr : b.rlogits.data();
        b.result.logits_capacity = b.rlogits.size();
    }

    // Submit, wait, collect. Returns the ticket.
    uint64_t run(StepBuf& b, const CollectFn& collect) {
        uint64_t ticket = 0;
        rt_error err{};
        if (rt_submit(engine_, &b.plan, &ticket, &err) != RT_OK) die("rt_submit", err);
        if (!wait_done(waiter_, ticket)) {
            std::fprintf(stderr, "rt_step_driver: timed out waiting for ticket %llu\n",
                         (unsigned long long)ticket);
            std::exit(2);
        }
        auto plain = collect.target<int32_t (*)(rt_engine*, uint64_t, rt_step_result*, rt_error*)>();
        const bool keep = plain != nullptr && *plain == &rt_collect;
        last_step_failure().clear();
        if ((keep ? rt_collect_keeping_failure(engine_, ticket, &b.result, &err)
                  : collect(engine_, ticket, &b.result, &err)) != RT_OK)
            die("collect", err);
        return ticket;
    }

    // After a successful step: the context grows by the query, the old
    // snapshot is freed, and each sequence's next query is its sampled token.
    void advance(StepBuf& b, std::vector<Seq>& seqs) {
        for (size_t i = 0; i < seqs.size(); ++i) {
            Seq& s = seqs[i];
            const rt_seq_result& r = b.rseqs[i];
            if (r.status != RT_OK || r.token_count != 1) {
                std::fprintf(stderr, "rt_step_driver: seq %llu status %d token_count %u: %s\n",
                             (unsigned long long)s.id, r.status, r.token_count,
                             last_step_failure().empty() ? "(no step message: collected by a callback)"
                                                         : last_step_failure().c_str());
                std::exit(2);
            }
            s.context_len += uint32_t(s.next.size());
            if (model_.recurrent()) {
                if (s.snap.generation != 0) {
                    rt_error err{};
                    if (rt_snapshot_free(engine_, &s.snap, 1, &err) != RT_OK) die("rt_snapshot_free", err);
                }
                s.snap = b.snap_out[i];
            }
            const uint32_t tok = b.rtokens[r.token_offset];
            s.emitted.push_back(tok);
            s.next.assign(1, tok);
        }
    }

    Waiter& waiter() { return waiter_; }

private:
    Model model_;
    uint32_t page_tokens_;
    Waiter waiter_;
    rt_engine* engine_ = nullptr;
};

// Deterministic prompt tokens (splitmix64), so no file or model is needed to
// drive the CPU oracle. These are inputs to the oracle, not results.
inline std::vector<uint32_t> prompt(uint64_t seed, uint32_t len, uint32_t vocab) {
    std::vector<uint32_t> v(len);
    uint64_t x = seed;
    for (uint32_t i = 0; i < len; ++i) {
        x += 0x9E3779B97F4A7C15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        v[i] = uint32_t(z % vocab);
    }
    return v;
}

}  // namespace rt_drive

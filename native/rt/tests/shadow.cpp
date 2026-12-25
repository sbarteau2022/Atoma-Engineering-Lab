// Provenance: written in this repository, 2026-12-24, for check S1 of the om-engine-sys crate audit
// (evidence/crate-audit/om-engine-sys/PREREG.txt). Idea: arXiv 2611.06138. No code from there.
//
// Drives an engine through rt_abi.h with random calls and keeps a second set of books: which page, host slot and
// snapshot is live, under which generation, pinned by which step, and every byte it must hold. The books follow
// rt_abi.h, not the pool's source. Contents come from a second engine that runs each sequence alone (the Oracle).
// A call that answers otherwise than the books, or a byte that differs, ends the round with the seed and last calls.
//
//   shadow --calls N [--seed S] [--model K] [--rounds-of N] [--mlx --no-drafts] [--stop-at N] [--one] [--trace]     (K: 0..3, all in turn when left out)
#include "rt_abi.h"
#include "rt_step_driver.h"
#ifdef SHADOW_MLX
#include "shadow_mlx.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <set>

namespace {
using namespace rt_drive;
using Bytes = std::vector<uint8_t>;

struct Found {};  // thrown after a disagreement has been printed
std::deque<std::string> g_log;
uint64_t g_seed = 0, g_calls = 0, g_steps = 0, g_seq_steps = 0, g_bytes = 0, g_wrong = 0;
std::map<std::string, uint64_t> g_kinds;

bool g_trace = false;
void note(std::string s) {
    if (g_trace) std::printf("%s\n", s.c_str());
    g_log.push_back(std::move(s));
    if (g_log.size() > 40) g_log.pop_front();
}
[[noreturn]] void found(const std::string& what) {
    std::printf("DISAGREE seed=%llu call=%llu: %s\n", (unsigned long long)g_seed, (unsigned long long)g_calls, what.c_str());
    for (const std::string& s : g_log) std::printf("    %s\n", s.c_str());
    std::fflush(stdout);
    throw Found{};
}
std::string S(uint64_t v) { return std::to_string(v); }
std::string R(rt_page_ref r) { return "p" + S(r.index) + "." + S(r.generation); }
std::string R(rt_snapshot_ref r) { return "s" + S(r.index) + "." + S(r.generation); }

// A call and the statuses the books allow for it. Returns the status.
int32_t expect(const char* call, int32_t got, std::initializer_list<int32_t> allowed, const rt_error& err, const std::string& args) {
    ++g_calls;
    ++g_kinds[call];
    note(std::string(call) + "(" + args + ") = " + std::to_string(got));
    if (got != RT_OK) ++g_wrong;
    for (int32_t a : allowed)
        if (a == got) {
            if (got != RT_OK && (err.status != got || err.message[0] == 0))
                found(std::string(call) + ": refused without a matching reason in rt_error");
            return got;
        }
    std::string want;
    for (int32_t a : allowed) want += " " + std::to_string(a);
    found(std::string(call) + "(" + args + ") answered " + std::to_string(got) + ", the books allow" + want + ": " + err.message);
}

struct Setup {
    Model model;
    bool mlx = false;
    std::function<rt_engine*(const rt_pool_desc&, rt_complete_fn, void*, rt_error*)> make;
};

struct Layout {
    rt_engine_caps caps{};
    std::vector<rt_kv_slot_desc> slots;
    uint32_t es = 4;  // bytes of one page element
    void read(rt_engine* e) {
        rt_error err{};
        if (rt_engine_describe(e, &caps, &err) != RT_OK) die("describe", err);
        slots.resize(rt_kv_slot_count(e));
        for (uint32_t i = 0; i < slots.size(); ++i)
            if (rt_kv_slot_get(e, i, &slots[i], &err) != RT_OK) die("kv_slot_get", err);
        es = caps.page_dtype == RT_DTYPE_F32 ? 4 : 2;
    }
    // Calls fn(offset in page, bytes) for each piece of token slot t, in a fixed order.
    template <class F>
    void pieces(uint32_t t, F fn) const {
        for (const rt_kv_slot_desc& s : slots)
            for (uint64_t kv = 0; kv < 2; ++kv) {
                const uint64_t at = s.base_float + (kv * caps.page_tokens + t) * s.kv_heads * s.head_dim;
                fn(at * es, uint64_t(s.kv_heads) * s.head_dim * es);
            }
    }
    Bytes row(const Bytes& page, uint32_t t) const {
        Bytes out;
        pieces(t, [&](uint64_t at, uint64_t n) { out.insert(out.end(), page.begin() + at, page.begin() + at + n); });
        return out;
    }
    void put(Bytes& page, uint32_t t, const Bytes& row) const {
        uint64_t from = 0;
        pieces(t, [&](uint64_t at, uint64_t n) { std::memcpy(page.data() + at, row.data() + from, n); from += n; });
    }
};

// What a sequence holds after a history, computed alone. A node is a history; its parent is the history before the
// step that made it. On the reference executor every step is one token. MLX computes a prompt chunk with other kernels
// than single tokens, so there a node is one step of the same chunk ("the same request alone", not "token by token").
struct Node {
    Node* parent = nullptr;
    uint32_t len = 0;
    std::vector<uint32_t> toks;     // of this step
    std::vector<Bytes> rows;        // K/V of each of them
    Bytes snap;
    std::vector<float> logits;      // of the last row
    uint32_t greedy = 0;
    std::map<std::vector<uint32_t>, std::unique_ptr<Node>> next;
};

class Oracle {
public:
    Oracle(const Setup& s, uint32_t page_tokens, uint32_t max_len) : s_(s) {
        rt_pool_desc p{};
        p.page_tokens = page_tokens;
        p.page_count = max_len / page_tokens + 2;
        p.snapshot_count = 2;
        p.max_in_flight = 1;
        rt_error err{};
        e_ = s.make(p, on_complete, &w_, &err);
        if (!e_) die("oracle engine", err);
        lay_.read(e_);
        pages_.resize(p.page_count);
        if (rt_page_alloc(e_, p.page_count, pages_.data(), &err) != RT_OK) die("oracle alloc", err);
        if (s.model.recurrent() && rt_snapshot_alloc(e_, 2, snaps_, &err) != RT_OK) die("oracle snapshots", err);
    }
    ~Oracle() { rt_engine_destroy(e_); }
    Node* root() { return &root_; }
    const Layout& layout() const { return lay_; }
    void forget() { root_.next.clear(); last_ = nullptr; }

    Node* step(Node* at, const std::vector<uint32_t>& toks) {
        if (s_.mlx || toks.size() == 1) return one(at, toks);
        for (uint32_t t : toks) at = one(at, {t});
        return at;
    }
    // The token drawn after `n` under `spec` for sequence `seq`.
    uint32_t drawn(Node* n, const rt_sample_spec& spec, uint64_t seq) {
        if (spec.kind == RT_SAMPLE_GREEDY) return n->greedy;
        Node scratch;
        return compute(n->parent, n->toks, spec, seq, scratch);
    }

private:
    Node* one(Node* at, const std::vector<uint32_t>& toks) {
        auto& slot = at->next[toks];
        if (!slot) {
            slot = std::make_unique<Node>();
            slot->greedy = compute(at, toks, rt_sample_spec{}, 1, *slot);
        }
        return slot.get();
    }
    uint32_t compute(Node* at, const std::vector<uint32_t>& toks, const rt_sample_spec& spec, uint64_t seq, Node& out) {
        rt_error err{};
        const uint32_t P = lay_.caps.page_tokens;
        // Load the history: every page is written whole, so nothing of the last computation can leak in.
        std::vector<Bytes> img((at->len + P - 1) / P, Bytes(lay_.caps.page_bytes, 0));
        for (Node* n = at; n && n->len; n = n->parent)
            for (size_t i = 0; i < n->toks.size(); ++i) {
                const uint32_t pos = n->len - uint32_t(n->toks.size()) + uint32_t(i);
                lay_.put(img[pos / P], pos % P, n->rows[i]);
            }
        if (lay_.caps.page_bytes)
            for (size_t i = 0; i < img.size(); ++i)
                if (rt_page_write_raw(e_, pages_[i], img[i].data(), img[i].size(), &err) != RT_OK) die("oracle page", err);
        const bool rec = s_.model.recurrent();
        if (rec && at->len && rt_snapshot_write_raw(e_, snaps_[0], at->snap.data(), at->snap.size(), &err) != RT_OK)
            die("oracle snapshot", err);
        rt_seq_plan p{};
        p.seq_id = seq;
        p.query_len = uint32_t(toks.size());
        p.context_len = p.first_position = at->len;
        p.block_count = (at->len + p.query_len + P - 1) / P;
        if (rec) {
            if (at->len) p.snapshot_in = snaps_[0];
            p.snapshot_out = snaps_[1];
        }
        p.sample = spec;
        p.emit_logits = 1;
        const uint32_t cu[2] = {0, p.query_len};
        rt_step_plan plan{};
        plan.abi_version = RT_ABI_VERSION;
        plan.mode = RT_MODE_DETERMINISTIC;
        plan.plan_id = ++plan_;
        plan.seqs = &p;
        plan.seq_count = 1;
        plan.token_count = p.query_len;
        plan.tokens = toks.data();
        plan.cu_seqlens = cu;
        plan.block_table = pages_.data();
        plan.block_table_len = p.block_count;
        uint64_t t = 0;
        if (rt_submit(e_, &plan, &t, &err) != RT_OK) die("oracle submit", err);
        if (!wait_done(w_, t)) { std::fprintf(stderr, "oracle hung\n"); std::exit(2); }
        rt_seq_result sr{};
        uint32_t tok = 0;
        out.logits.assign(s_.model.vocab, 0);
        rt_step_result r{};
        r.seqs = &sr;
        r.seq_capacity = 1;
        r.tokens = &tok;
        r.token_capacity = 1;
        r.logits = out.logits.data();
        r.logits_capacity = out.logits.size();
        rt_step_detail d{};
        if (rt_collect_detail(e_, t, &r, &d, &err) != RT_OK) die("oracle collect", err);
        if (r.status != RT_OK) die("oracle step", d.failure);
        out.parent = at;
        out.toks = toks;
        out.len = at->len + p.query_len;
        std::map<uint32_t, Bytes> page;
        for (uint32_t i = 0; i < p.query_len; ++i) {
            const uint32_t pos = at->len + i;
            Bytes& b = page[pos / P];
            if (b.empty() && lay_.caps.page_bytes) {
                b.resize(lay_.caps.page_bytes);
                if (rt_page_read_raw(e_, pages_[pos / P], b.data(), b.size(), &err) != RT_OK) die("oracle read", err);
            }
            out.rows.push_back(lay_.row(b, pos % P));
        }
        if (rec) {
            out.snap.resize(lay_.caps.snapshot_bytes);
            if (rt_snapshot_read_raw(e_, snaps_[1], out.snap.data(), out.snap.size(), &err) != RT_OK) die("oracle state", err);
        }
        return tok;
    }

    const Setup& s_;
    Waiter w_;
    rt_engine* e_ = nullptr;
    Layout lay_;
    std::vector<rt_page_ref> pages_;
    rt_snapshot_ref snaps_[2]{};
    Node root_;
    Node* last_ = nullptr;
    uint64_t plan_ = 0;
};

// The completion callback. Gated: it holds the engine's thread after each step until released, so which steps are done
// and which still pin their pages is known exactly. Not gated: the engine runs freely.
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    std::set<uint64_t> done;
    bool gated = false;
    uint64_t held = 0;
    static void fire(void* ctx, uint64_t ticket) {
        auto* g = static_cast<Gate*>(ctx);
        std::unique_lock<std::mutex> lk(g->m);
        g->done.insert(ticket);
        if (g->gated) {
            g->held = ticket;
            g->cv.notify_all();
            g->cv.wait(lk, [&] { return g->held != ticket || !g->gated; });
        }
        g->cv.notify_all();
    }
    bool is_done(uint64_t t) { std::lock_guard<std::mutex> lk(m); return done.count(t) != 0; }
    void wait(uint64_t t) {
        std::unique_lock<std::mutex> lk(m);
        if (!cv.wait_for(lk, std::chrono::seconds(60), [&] { return done.count(t) != 0; })) { lk.unlock(); found("step " + S(t) + " never finished"); }
    }
    void release() { { std::lock_guard<std::mutex> lk(m); held = 0; } cv.notify_all(); }
    void open() { { std::lock_guard<std::mutex> lk(m); gated = false; held = 0; } cv.notify_all(); }
};

struct Page {
    rt_page_ref ref{};
    rt_host_ref host{};
    bool on_host = false;
    Bytes bytes;
    std::set<uint64_t> pins;  // tickets that name it and may not be done
};
struct Snap {
    rt_snapshot_ref ref{};
    Bytes bytes;
    std::set<uint64_t> pins;
};
using PageP = std::shared_ptr<Page>;
using SnapP = std::shared_ptr<Snap>;

struct Held {  // a sequence
    uint64_t id = 0;
    Node* at = nullptr;            // after every step submitted so far
    std::vector<PageP> pages;
    SnapP snap;
    std::deque<uint32_t> prompt;   // not submitted yet
    uint32_t next = 0;             // the drawn token, once the prompt is in
    rt_sample_spec spec{};
    uint64_t last_ticket = 0;
    bool imported = false;         // its last token is not the engine's
    bool broken = false;           // a relay was made to fail: it takes no more steps
};
using HeldP = std::shared_ptr<Held>;

struct Want {
    uint64_t seq = 0;
    int32_t status = RT_OK;
    std::vector<uint32_t> tokens;
    uint32_t accepted = 0, logit_rows = 0;
    std::vector<float> logits;
    rt_snapshot_ref out{};
};
struct Cap { uint32_t kind, index, gen; Bytes bytes; bool known; };
struct Flight {
    uint64_t ticket = 0, plan = 0;
    std::vector<Want> want;
    std::vector<PageP> pages;
    std::vector<SnapP> snaps;
    std::vector<Cap> caps;
};

class Round {
public:
    Round(const Setup& s, Oracle& o, uint32_t page_tokens, uint64_t seed) : s_(s), o_(o), rng_(seed) {
        pool_.page_tokens = page_tokens;
        pool_.page_count = 12 + pick(60);
        pool_.host_page_count = pick(10);
        pool_.snapshot_count = 8 + pick(24);
        pool_.max_in_flight = 1 + pick(3);
        steady_ = chance(60);
        gate_.gated = chance(60);
        rt_error err{};
        e_ = s.make(pool_, Gate::fire, &gate_, &err);
        if (!e_) die("engine", err);
        lay_.read(e_);
        rec_ = s.model.recurrent();
        slot_gen_.assign(pool_.page_count, 0);
        slot_.assign(pool_.page_count, nullptr);
        sslot_gen_.assign(pool_.snapshot_count, 0);
        sslot_.assign(pool_.snapshot_count, nullptr);
        host_live_ = 0;
        const bool detached = !gate_.gated && chance(50);
        if (detached) set("completion_set", rt_engine_completion_set(e_, RT_COMPLETION_DETACHED, &err), err);
        check_ = !s.mlx ? chance(40) : false;
        bool overlap = false;
        if (s.mlx) {
            overlap = chance(70);
            if (!overlap) check_ = chance(40);
            set("set_overlap", rt_engine_set_overlap(e_, overlap, &err), err);
            set("set_state_residency", rt_engine_set_state_residency(e_, chance(70), &err), err);
        }
        if (check_) set("set_content_check", rt_engine_set_content_check(e_, 1, &err), err);
        capture_ = chance(40);
        if (capture_) set("set_capture", rt_engine_set_capture(e_, 1, &err), err);
        note("round: pages " + S(pool_.page_count) + "x" + S(page_tokens) + " host " + S(pool_.host_page_count) + " snapshots " +
             S(pool_.snapshot_count) + " in flight " + S(pool_.max_in_flight) + (gate_.gated ? " gated" : " free-running") +
             (detached ? " detached" : "") + (check_ ? " content-check" : "") + (capture_ ? " capture" : "") + (overlap ? " overlap" : ""));
    }
    ~Round() { gate_.open(); rt_engine_destroy(e_); }

    void run(uint64_t calls) {
        const uint64_t end = g_calls + calls;
        while (g_calls < end) {
            one();
            stats();
        }
        while (!fl_.empty()) { settle_ticket(fl_[0].ticket); collect(0); }
        for (HeldP& h : live_) read_all(*h);
        stats();
        if (s_.mlx) {
            rt_overlap_stats o{};
            rt_error err{};
            if (rt_engine_overlap_get(e_, &o, &err) != RT_OK) die("overlap", err);
            if (o.enqueued != o.used + o.dropped + o.held) found("the overlap counts do not add up");
            g_kinds["(overlap steps used)"] += o.used;
            g_kinds["(overlap steps dropped)"] += o.dropped;
        }
        rt_error f{};
        rt_engine_fault_get(e_, &f);
        if (f.status != RT_OK) found(std::string("the engine is faulted: ") + f.message);
    }

private:
    uint32_t pick(uint32_t n) { return n ? uint32_t(rng_() % n) : 0; }
    bool chance(uint32_t pct) { return pick(100) < pct; }
    void set(const char* n, int32_t st, const rt_error& err) { expect(n, st, {RT_OK}, err, ""); }

    // 0 not pinned, 1 pinned, 2 cannot be known (free-running)
    template <class T>
    int pinned(T& x) {
        for (auto it = x.pins.begin(); it != x.pins.end();) it = gate_.is_done(*it) ? x.pins.erase(it) : std::next(it);
        return x.pins.empty() ? 0 : gate_.gated ? 1 : 2;
    }
    template <class T>
    void settle(T& x) {
        while (pinned(x)) {
            if (gate_.gated) advance(); else gate_.wait(*x.pins.begin());
        }
    }
    void settle_ticket(uint64_t t) {
        if (gate_.gated) while (!gate_.is_done(t)) advance(); else gate_.wait(t);
    }
    // Gated: lets the engine start its next step and waits for it to finish.
    void advance() {
        uint64_t next = 0;
        for (Flight& f : fl_) if (!gate_.is_done(f.ticket)) { next = f.ticket; break; }
        gate_.release();
        if (next) gate_.wait(next);
    }

    void stats() {
        auto eq = [&](const char* n, uint64_t got, uint64_t want) {
            if (got != want) found(std::string("stats.") + n + " is " + S(got) + ", the books say " + S(want));
        };
        uint32_t used = 0, sused = 0, pins = 0;
        bool sure = true;
        for (auto& p : slot_) if (p) { ++used; const int k = pinned(*p); pins += k == 1; sure &= k != 2; }
        for (auto& p : sslot_) if (p) ++sused;
        // The books are read first: a free-running step that ends between the two readings leaves them unsure, not wrong.
        rt_engine_stats s{};
        rt_error err{};
        if (rt_engine_stats_get(e_, &s, &err) != RT_OK) die("stats", err);
        eq("in_flight", s.in_flight, fl_.size());
        eq("pages_used", s.pages_used, used);
        eq("pages_free", s.pages_free, pool_.page_count - used);
        eq("host_slots_free", s.host_slots_free, pool_.host_page_count - host_live_);
        eq("snapshots_free", s.snapshots_free, pool_.snapshot_count - sused);
        eq("submitted", s.submitted, submitted_);
        if (sure) eq("pages_pinned", s.pages_pinned, pins);
    }

    Bytes pattern(uint64_t bytes, uint32_t dtype) {  // finite, never zero, unlike any real row
        Bytes b(bytes);
        const float base = 1000.0f + float(pick(50000));
        for (uint64_t i = 0; i < bytes / (dtype == RT_DTYPE_F32 ? 4 : 2); ++i) {
            const float f = (i & 1 ? -1.0f : 1.0f) * (base + float(i % 977));
            if (dtype == RT_DTYPE_F32) std::memcpy(b.data() + 4 * i, &f, 4);
            else { uint32_t u; std::memcpy(&u, &f, 4); const uint16_t h = uint16_t(u >> 16); std::memcpy(b.data() + 2 * i, &h, 2); }
        }
        return b;
    }

    void take_slot(const PageP& p, rt_page_ref r) {
        if (r.index >= pool_.page_count) found("a page ref outside the pool: " + R(r));
        if (slot_[r.index]) found("a page handed out twice: " + R(r) + " while " + R(slot_[r.index]->ref) + " is live");
        if (r.generation <= slot_gen_[r.index]) found("a page generation that did not grow: " + R(r));
        slot_gen_[r.index] = r.generation;
        slot_[r.index] = p;
        p->ref = r;
        p->on_host = false;
    }
    std::vector<PageP> alloc(uint32_t n) {
        std::vector<rt_page_ref> r(n);
        rt_error err{};
        uint32_t used = 0;
        for (auto& p : slot_) used += p != nullptr;
        const bool fits = n <= pool_.page_count - used;
        if (expect("page_alloc", rt_page_alloc(e_, n, r.data(), &err), {fits ? RT_OK : RT_OUT_OF_PAGES}, err, S(n)) != RT_OK) { short_ = true; return {}; }
        std::vector<PageP> out;
        for (rt_page_ref x : r) {
            auto p = std::make_shared<Page>();
            take_slot(p, x);
            if (lay_.caps.page_bytes) {
                p->bytes = pattern(lay_.caps.page_bytes, lay_.caps.page_dtype);
                expect("page_write_raw", rt_page_write_raw(e_, x, p->bytes.data(), p->bytes.size(), &err), {RT_OK}, err, R(x));
            }
            out.push_back(p);
        }
        return out;
    }
    SnapP snap_alloc(bool fill) {
        rt_snapshot_ref r{};
        rt_error err{};
        uint32_t used = 0;
        for (auto& p : sslot_) used += p != nullptr;
        if (expect("snapshot_alloc", rt_snapshot_alloc(e_, 1, &r, &err), {used < pool_.snapshot_count ? RT_OK : RT_OUT_OF_PAGES}, err, "1") != RT_OK) { short_ = true; return nullptr; }
        if (r.index >= pool_.snapshot_count || sslot_[r.index]) found("a snapshot handed out twice or outside the store: " + R(r));
        if (r.generation <= sslot_gen_[r.index]) found("a snapshot generation that did not grow: " + R(r));
        auto p = std::make_shared<Snap>();
        p->ref = r;
        sslot_gen_[r.index] = r.generation;
        sslot_[r.index] = p;
        p->bytes = pattern(lay_.caps.snapshot_bytes, lay_.caps.snapshot_dtype);
        // A write drops the steps enqueued ahead; the step this slot is for overwrites it whole anyway.
        if (fill) expect("snapshot_write_raw", rt_snapshot_write_raw(e_, r, p->bytes.data(), p->bytes.size(), &err), {RT_OK}, err, R(r));
        return p;
    }

    // Frees whatever nobody but the books holds.
    void sweep(bool force) {
        std::vector<PageP> ps;
        std::vector<rt_page_ref> refs;
        rt_error err{};
        for (auto& p : slot_) {
            if (!p || p.use_count() != 1) continue;
            int k = pinned(*p);
            if (k == 1 && chance(20)) {
                expect("page_free", rt_page_free(e_, &p->ref, 1, &err), {RT_BUSY}, err, "pinned " + R(p->ref));
                continue;
            }
            if (k && force) { settle(*p); k = 0; }
            if (k == 0) { ps.push_back(p); refs.push_back(p->ref); }
        }
        if (!refs.empty()) {
            for (size_t i = refs.size(); i > 1; --i) std::swap(refs[i - 1], refs[pick(uint32_t(i))]);
            if (chance(15)) {  // all or nothing
                std::vector<rt_page_ref> bad = refs;
                const bool dup = chance(50);
                bad.push_back(dup ? refs[0] : rt_page_ref{refs[0].index, refs[0].generation - 1});
                expect("page_free", rt_page_free(e_, bad.data(), uint32_t(bad.size()), &err), {dup ? RT_INVALID_ARGUMENT : RT_STALE_REF}, err, "a bad list");
                stats();
            }
            expect("page_free", rt_page_free(e_, refs.data(), uint32_t(refs.size()), &err), {RT_OK}, err, S(refs.size()) + " pages");
            for (PageP& p : ps) { slot_[p->ref.index] = nullptr; stale_.push_back(p->ref); }
        }
        for (auto& p : sslot_) {
            if (!p || p.use_count() != 1) continue;
            const int k = pinned(*p);
            if (k == 1 && chance(20)) expect("snapshot_free", rt_snapshot_free(e_, &p->ref, 1, &err), {RT_BUSY}, err, "pinned " + R(p->ref));
            if (k && force) settle(*p);
            if (pinned(*p)) continue;
            expect("snapshot_free", rt_snapshot_free(e_, &p->ref, 1, &err), {RT_OK}, err, R(p->ref));
            sstale_.push_back(p->ref);
            p = nullptr;
        }
        while (stale_.size() > 50) stale_.pop_front();
        while (sstale_.size() > 50) sstale_.pop_front();
        std::vector<PageP> keep;
        for (PageP& p : hosted_) if (p.use_count() > 1) keep.push_back(p); else if (!restore(p)) keep.push_back(p);
        hosted_ = keep;
    }

    void compare(const std::string& what, const Bytes& got, const Bytes& want) {
        g_bytes += got.size();
        if (got == want) return;
        size_t at = 0, n = 0;
        for (size_t i = got.size(); i-- > 0;) if (got[i] != want[i]) { at = i; ++n; }
        found(what + ": " + S(n) + " of " + S(got.size()) + " bytes differ, first at " + S(at));
    }
    void read_page(Page& p) {
        if (p.on_host || !lay_.caps.page_bytes) return;
        Bytes b(p.bytes.size());
        rt_error err{};
        const int k = pinned(p);
        const int32_t st = k == 2 ? expect("page_read_raw", rt_page_read_raw(e_, p.ref, b.data(), b.size(), &err), {RT_OK, RT_BUSY}, err, R(p.ref))
                                  : expect("page_read_raw", rt_page_read_raw(e_, p.ref, b.data(), b.size(), &err), {k ? RT_BUSY : RT_OK}, err, R(p.ref));
        if (st == RT_OK && has_unknown(p)) learn();
        if (st == RT_OK) compare("page " + R(p.ref), b, p.bytes);
    }
    void read_snap(Snap& p) {
        Bytes b(p.bytes.size());
        rt_error err{};
        const int k = pinned(p);
        const int32_t st = k == 2 ? expect("snapshot_read_raw", rt_snapshot_read_raw(e_, p.ref, b.data(), b.size(), &err), {RT_OK, RT_BUSY}, err, R(p.ref))
                                  : expect("snapshot_read_raw", rt_snapshot_read_raw(e_, p.ref, b.data(), b.size(), &err), {k ? RT_BUSY : RT_OK}, err, R(p.ref));
        if (st == RT_OK) compare("snapshot " + R(p.ref), b, p.bytes);
    }
    void read_all(Held& h) {
        for (PageP& p : h.pages) read_page(*p);
        if (h.snap) read_snap(*h.snap);
    }

    void spill(const PageP& p) {
        rt_error err{};
        const int k = pinned(*p);
        if (k == 2) return;
        rt_host_ref h{};
        const int32_t want = k ? RT_BUSY : host_live_ < pool_.host_page_count ? RT_OK : RT_OUT_OF_PAGES;
        if (expect("page_spill", rt_page_spill(e_, p->ref, &h, &err), {want}, err, R(p->ref)) != RT_OK) return;
        ++host_live_;
        stale_.push_back(p->ref);
        slot_[p->ref.index] = nullptr;
        p->host = h;
        p->on_host = true;
        hosted_.push_back(p);
    }
    void set_aside(const PageP& p) { if (!p->on_host && !has_unknown(*p)) spill(p); }
    bool restore(const PageP& p) {
        rt_error err{};
        rt_page_ref r{};
        uint32_t used = 0;
        for (auto& q : slot_) used += q != nullptr;
        const rt_host_ref old = p->host;
        if (expect("page_restore", rt_page_restore(e_, old, &r, &err), {used < pool_.page_count ? RT_OK : RT_OUT_OF_PAGES}, err, "h" + S(old.slot)) != RT_OK) { short_ = true; return false; }
        --host_live_;
        take_slot(p, r);
        if (chance(20)) expect("page_restore", rt_page_restore(e_, old, &r, &err), {RT_STALE_REF}, err, "a used host ref");
        return true;
    }
    bool bring_back(Held& h) {
        for (PageP& p : h.pages)
            if (p->on_host) {
                if (!restore(p)) return false;
                for (size_t i = 0; i < hosted_.size(); ++i) if (hosted_[i] == p) { hosted_.erase(hosted_.begin() + i); break; }
            }
        return true;
    }

    void start() {
        auto h = std::make_shared<Held>();
        h->id = ++ids_;
        h->at = o_.root();
        const uint32_t n = 1 + pick(kMaxLen / 2);
        // Few distinct tokens and few distinct openings, so histories repeat and the oracle's answers are reused.
        const uint32_t open = pick(4);
        for (uint32_t i = 0; i < n; ++i) h->prompt.push_back(i < n - n / 4 ? (open * 31 + i * 7) % s_.model.vocab : pick(s_.model.vocab));
        if (!s_.mlx && chance(25)) {
            h->spec.kind = RT_SAMPLE_SEEDED;
            h->spec.temperature = 0.5f + 0.1f * float(pick(10));
            h->spec.top_p = chance(50) ? 1.0f : 0.8f;
            h->spec.top_k = chance(50) ? 0 : 20;
            h->spec.seed = rng_();
        }
        live_.push_back(h);
        note("start q" + S(h->id) + " prompt " + S(n));
    }
    void fork(HeldP from) {
        if (from->at->len == 0 || from->broken) return;
        auto h = std::make_shared<Held>(*from);
        h->id = ++ids_;
        h->last_ticket = 0;
        h->prompt.clear();
        const uint32_t n = 1 + pick(6);
        for (uint32_t i = 0; i < n; ++i) h->prompt.push_back(pick(s_.model.vocab));
        live_.push_back(h);
        note("fork q" + S(h->id) + " of q" + S(from->id) + " at " + S(h->at->len));
    }
    void end(size_t i) {
        HeldP h = live_[i];
        if (chance(80)) {
            rt_error err{};
            bool busy = false, maybe = false;
            for (Flight& f : fl_)
                for (Want& w : f.want)
                    if (w.seq == h->id && !gate_.is_done(f.ticket)) (gate_.gated ? busy : maybe) = true;
            const int32_t st = maybe ? expect("end_sequence", rt_engine_end_sequence(e_, h->id, &err), {RT_OK, RT_BUSY}, err, "q" + S(h->id))
                                     : expect("end_sequence", rt_engine_end_sequence(e_, h->id, &err), {busy ? RT_BUSY : RT_OK}, err, "q" + S(h->id));
            if (st != RT_OK) return;
        }
        live_.erase(live_.begin() + i);
        note("end q" + S(h->id));
        h = nullptr;
        if (chance(70)) sweep(false);
    }

    static constexpr uint32_t kMaxLen = 60;

    struct Buf {
        std::vector<rt_seq_plan> seqs;
        std::vector<uint32_t> tokens, cu{0}, drafts;
        std::vector<rt_page_ref> bt;
        rt_step_plan plan{};
        void bind() {
            plan.seqs = seqs.data();
            plan.seq_count = uint32_t(seqs.size());
            plan.tokens = tokens.data();
            plan.token_count = uint32_t(tokens.size());
            plan.cu_seqlens = cu.data();
            plan.block_table = bt.data();
            plan.block_table_len = uint32_t(bt.size());
            plan.draft_tokens = drafts.empty() ? nullptr : drafts.data();
            plan.draft_token_count = uint32_t(drafts.size());
        }
    };

    void submit() {
        rt_error err{};
        Buf b;
        Flight f;
        std::vector<HeldP> in;
        std::set<Page*> written, read;
        const uint32_t width = 1 + pick(4);
        if (fl_.size() >= pool_.max_in_flight && !chance(8)) return collect(pick(uint32_t(fl_.size())));
        const uint64_t prev = submitted_ ? last_id_ : 0;
        struct After { HeldP h; Node* at; SnapP snap; uint32_t next, take; bool broken; std::vector<std::pair<uint32_t, Bytes>> rows; std::vector<uint32_t> unknown; };
        std::vector<After> after;
        // Steady: the same sequences as last time, one token each, as a server decodes. Overlap needs that.
        const bool again = steady_ && chance(85);
        std::vector<HeldP> same;
        if (again)
            for (HeldP& h : live_) if (h->prompt.empty() && std::count(last_in_.begin(), last_in_.end(), h->id)) same.push_back(h);
        const uint32_t goes = same.empty() ? 12 : uint32_t(same.size());
        for (uint32_t tries = 0; tries < goes && !short_ && (!same.empty() || in.size() < width) && !live_.empty(); ++tries) {
            HeldP h = same.empty() ? live_[pick(uint32_t(live_.size()))] : same[tries];
            bool dup = h->broken;
            for (HeldP& x : in) dup |= x == h;
            if (dup || h->at->len >= kMaxLen) continue;
            // The query: part of the prompt, or the token drawn last (known to the books; the engine may not have
            // drawn it yet), given as itself or relayed.
            std::vector<uint32_t> q;
            const bool decode = h->prompt.empty();
            // At times the caller goes on with a token of its own: a step the engine ran ahead assumed the drawn one.
            if (decode && chance(6)) { h->next = pick(s_.model.vocab); h->imported = true; }
            if (decode) q = {h->next};
            else { const uint32_t n = 1 + pick(std::min<uint32_t>(uint32_t(h->prompt.size()), 11)); q.assign(h->prompt.begin(), h->prompt.begin() + n); }
            bool relay = decode && !h->imported && h->last_ticket == prev && prev != 0 && chance(60);
            bool bad_relay = false;
            if (decode && !h->imported && !relay && h->last_ticket != prev && chance(4)) relay = bad_relay = true;
            std::vector<uint32_t> drafts;
            Node* n0 = o_.step(h->at, q);
            if (decode && !relay && kDrafts && same.empty() && chance(30)) {
                Node* n = n0;
                const uint32_t d = 1 + pick(5), good = pick(d + 1);
                for (uint32_t i = 0; i < d; ++i) {
                    uint32_t t = i < good ? o_.drawn(n, h->spec, h->id) : pick(s_.model.vocab);
                    drafts.push_back(t);
                    n = o_.step(n, {t});
                }
            }
            const uint32_t P = pool_.page_tokens, ctx = h->at->len, end = ctx + uint32_t(q.size() + drafts.size());
            if (!bring_back(*h)) continue;
            const uint32_t need = (end + P - 1) / P;
            // Or a relay that skips a position: the step before ended the sequence one row earlier than this one says.
            const uint32_t late = relay && !bad_relay && end < kMaxLen && end / P + 1 == need && chance(4);
            bad_relay |= late != 0;
            bool ok = true;
            // A page this step writes must be the sequence's own: copy it when shared.
            for (uint32_t i = ctx / P; i < h->pages.size() && ok; ++i) {
                if (h->pages[i].use_count() <= 2 + flights_holding(h->pages[i])) continue;
                settle(*h->pages[i]);
                learn();
                std::vector<PageP> c = alloc(1);
                if (c.empty()) { ok = false; break; }
                expect("page_copy", rt_page_copy(e_, h->pages[i]->ref, c[0]->ref, &err), {RT_OK}, err, R(h->pages[i]->ref) + " to " + R(c[0]->ref));
                c[0]->bytes = h->pages[i]->bytes;
                h->pages[i] = c[0];
            }
            if (ok && h->pages.size() < need) {
                std::vector<PageP> more = alloc(need - uint32_t(h->pages.size()));
                if (more.empty()) ok = false;
                for (PageP& p : more) h->pages.push_back(p);
            }
            SnapP out;
            if (ok && rec_) ok = (out = snap_alloc(same.empty())) != nullptr;
            if (!ok) continue;
            for (uint32_t i = 0; i < need; ++i) {
                Page* p = h->pages[i].get();
                if (written.count(p) || (i >= ctx / P && read.count(p))) ok = false;
            }
            if (!ok) continue;  // another row of this plan writes a page this one reads; not a legal plan
            for (uint32_t i = 0; i < need; ++i) (i >= ctx / P ? written : read).insert(h->pages[i].get());

            rt_seq_plan p{};
            p.seq_id = h->id;
            p.query_len = uint32_t(q.size());
            p.context_len = p.first_position = ctx + late;
            p.block_offset = uint32_t(b.bt.size());
            p.block_count = need;
            p.flags = relay ? RT_SEQ_RELAY : 0;
            if (rec_) { if (ctx) p.snapshot_in = h->snap->ref; p.snapshot_out = out->ref; }
            p.sample = h->spec;
            p.draft_offset = uint32_t(b.drafts.size());
            p.draft_count = uint32_t(drafts.size());
            p.emit_logits = same.empty() || chance(3) ? chance(35) : 0;
            b.seqs.push_back(p);
            if (relay) b.tokens.push_back(0); else b.tokens.insert(b.tokens.end(), q.begin(), q.end());
            b.cu.push_back(uint32_t(b.tokens.size()));
            b.drafts.insert(b.drafts.end(), drafts.begin(), drafts.end());
            for (uint32_t i = 0; i < need; ++i) { b.bt.push_back(h->pages[i]->ref); f.pages.push_back(h->pages[i]); }
            if (rec_) { f.snaps.push_back(out); if (ctx) f.snaps.push_back(h->snap); }
            in.push_back(h);

            // What must come of it.
            Want w;
            w.seq = h->id;
            w.out = p.snapshot_out;
            After a;
            a.h = h;
            a.snap = out;
            a.broken = bad_relay;
            a.take = decode ? 0 : uint32_t(q.size());
            Node* n = n0;
            if (bad_relay) {
                w.status = RT_INVALID_ARGUMENT;
                a.at = h->at;
                a.next = 0;
                a.unknown = {ctx + late};
            } else {
                for (Node* x = n0; x != h->at; x = x->parent)
                    for (size_t i = 0; i < x->toks.size(); ++i) a.rows.push_back({x->len - uint32_t(x->toks.size() - i), x->rows[i]});
                uint32_t y = o_.drawn(n, h->spec, h->id);
                std::vector<float> lg = n->logits;
                bool taking = true;
                w.tokens.push_back(y);
                Node* last = n;
                for (uint32_t t : drafts) {
                    n = o_.step(n, {t});
                    lg.insert(lg.end(), n->logits.begin(), n->logits.end());
                    if (taking && t == y) {
                        last = n;
                        a.rows.push_back({n->len - 1, n->rows[0]});
                        y = o_.drawn(n, h->spec, h->id);
                        w.tokens.push_back(y);
                        ++w.accepted;
                    } else {
                        taking = false;
                        a.unknown.push_back(n->len - 1);  // may be written (the write rule), by nothing we predict
                    }
                }
                if (p.emit_logits) w.logits = lg;
                a.at = last;
                a.next = y;
            }
            f.want.push_back(w);
            after.push_back(a);
        }
        if (!in.empty()) { last_in_.clear(); for (HeldP& h : in) last_in_.push_back(h->id); }
        b.plan.abi_version = RT_ABI_VERSION;
        b.plan.mode = RT_MODE_DETERMINISTIC;
        b.plan.plan_id = f.plan = ++plans_;
        b.bind();
        const bool full = fl_.size() >= pool_.max_in_flight || (capture_ && caps_held_.size() >= RT_CAPTURE_MAX_HELD);
        if (!in.empty() && chance(25)) malformed(b, full);
        uint64_t id = 0;
        std::string args = "plan " + S(f.plan) + ":";
        for (rt_seq_plan& p : b.seqs)
            args += " q" + S(p.seq_id) + "@" + S(p.context_len) + "+" + S(p.query_len) + (p.draft_count ? "d" + S(p.draft_count) : "") + (p.flags ? "r" : "");
        if (expect("submit", rt_submit(e_, &b.plan, &id, &err), {full ? RT_BUSY : RT_OK}, err, args) != RT_OK) return;
        // The plan was copied: what the caller does with its buffers now must not matter.
        for (uint32_t& t : b.tokens) t = ~0u;
        for (rt_page_ref& r : b.bt) r = {~0u, ~0u};
        ++submitted_;
        ++g_steps;
        g_seq_steps += in.size();
        if (id <= last_id_) found("ticket ids do not grow");
        last_id_ = f.ticket = id;
        for (PageP& p : f.pages) p->pins.insert(id);
        for (SnapP& p : f.snaps) p->pins.insert(id);
        for (After& a : after) {
            const uint32_t P = pool_.page_tokens, first = a.h->at->len / P;
            for (auto& r : a.rows) lay_.put(a.h->pages[r.first / P]->bytes, r.first % P, r.second);
            for (uint32_t pos : a.unknown) unknown_.push_back({id, a.h->pages[pos / P], pos % P});
            if (a.snap && !a.broken) a.snap->bytes = a.at->snap;
            uint32_t top = 0;
            for (auto& r : a.rows) top = std::max(top, r.first / P);
            if (capture_) {
                for (uint32_t i = first; !a.broken && i <= top; ++i)
                    f.caps.push_back({RT_CAPTURE_PAGE, a.h->pages[i]->ref.index, a.h->pages[i]->ref.generation, a.h->pages[i]->bytes, a.unknown.empty()});
                if (a.snap && !a.broken) f.caps.push_back({RT_CAPTURE_SNAPSHOT, a.snap->ref.index, a.snap->ref.generation, a.snap->bytes, true});
            }
            for (uint32_t i = 0; i < a.take; ++i) a.h->prompt.pop_front();
            a.h->last_ticket = id;
            a.h->imported = false;
            a.h->broken = a.broken;
            if (a.broken) { if (a.snap) junk_.push_back(a.snap); continue; }
            a.h->at = a.at;
            a.h->next = a.next;
            if (a.snap) a.h->snap = a.snap;
        }
        fl_.push_back(std::move(f));
        if (gate_.gated && fl_.size() - done_count() == 1 && !gate_held()) gate_.wait(id);
    }
    bool gate_held() { std::lock_guard<std::mutex> lk(gate_.m); return gate_.held != 0; }
    size_t done_count() { size_t n = 0; for (Flight& f : fl_) n += gate_.is_done(f.ticket); return n; }
    long flights_holding(const PageP& p) {
        long n = 0;
        for (Flight& f : fl_) for (PageP& x : f.pages) n += x == p;
        for (auto& u : unknown_) n += u.page == p;
        return n;
    }

    // The same plan with one thing wrong. It must be refused, and leave nothing behind (stats() follows).
    void malformed(const Buf& good, bool full) {
        Buf b = good;
        const uint32_t i = pick(uint32_t(b.seqs.size()));
        rt_seq_plan& p = b.seqs[i];
        std::set<int32_t> want{RT_INVALID_ARGUMENT};
        std::string what;
        switch (pick(21)) {
            case 0: b.plan.abi_version = 3; what = "abi"; break;
            case 1: b.plan.mode = 3; what = "two modes"; break;
            case 2: p.first_position ^= 1; what = "first_position"; break;
            case 3: ++p.query_len; what = "query_len"; break;
            case 4: if (p.flags) return; b.tokens[b.cu[i]] = s_.model.vocab; what = "token over the vocabulary"; break;
            case 5: --p.block_count; what = "a block short"; break;
            case 6: p.block_offset = ~0u - 1; what = "block_offset"; break;
            case 7: b.bt[p.block_offset].generation = 0; what = "page generation 0"; break;
            case 8: if (b.bt[p.block_offset].generation < 2) return; b.bt[p.block_offset].generation -= 1; want = {RT_STALE_REF}; what = "a stale page"; break;
            case 9: b.bt[p.block_offset].index = pool_.page_count; what = "a page outside the pool"; break;
            case 10: if (!rec_) return; p.snapshot_out = {}; what = "no snapshot_out"; break;
            case 11: if (!rec_ || !p.context_len) return; p.snapshot_in = {}; what = "no snapshot_in"; break;
            case 12: if (!rec_ || !p.context_len) return; p.snapshot_out = p.snapshot_in; what = "snapshot_out is snapshot_in"; break;
            case 13: if (!rec_) return; p.snapshot_out.generation += 7; want = {RT_STALE_REF}; what = "a snapshot not yet handed out"; break;
            case 14: p.reserved = 1; what = "reserved"; break;
            case 15: p.flags |= 2; what = "an unknown flag"; break;
            case 16: p.draft_count = 17; what = "17 drafts"; break;
            case 17: b.cu.back() = ~0u; what = "cu_seqlens past the tokens"; break;
            case 18: if (b.seqs.size() < 2) return; b.seqs[0].seq_id = b.seqs[1].seq_id; what = "one sequence twice"; break;
            case 19: {  // two rows writing one page
                if (b.seqs.size() < 2) return;
                rt_seq_plan &x = b.seqs[0], &y = b.seqs[1];
                b.bt[x.block_offset + x.block_count - 1] = b.bt[y.block_offset + y.block_count - 1];
                what = "one page written by two rows";
                break;
            }
            case 20: {  // a row reads a page another one writes
                if (b.seqs.size() < 2) return;
                rt_seq_plan &x = b.seqs[0], &y = b.seqs[1];
                if (x.context_len < pool_.page_tokens) return;
                b.bt[x.block_offset] = b.bt[y.block_offset + y.block_count - 1];
                what = "one page written by one row and read by another";
                break;
            }
        }
        b.bind();
        if (full) want.insert(RT_BUSY);
        rt_error err{};
        uint64_t id = 777;
        const int32_t st = rt_submit(e_, &b.plan, &id, &err);
        ++g_calls; ++g_wrong; ++g_kinds["submit, malformed"];
        note("submit(malformed: " + what + ") = " + std::to_string(st));
        if (!want.count(st)) found("a malformed plan (" + what + ") answered " + std::to_string(st) + ": " + err.message);
        if (id != 777) found("a refused plan wrote a ticket");
        stats();
    }

    void collect(size_t i) {
        Flight& f = fl_[i];
        rt_error err{};
        uint32_t ntok = 0;
        size_t nlog = 0;
        for (Want& w : f.want) { ntok += uint32_t(w.tokens.size()); nlog += w.logits.size(); }
        std::vector<rt_seq_result> sr(f.want.size() + 1);
        std::vector<uint32_t> tk(ntok + 8);
        std::vector<float> lg(nlog + 8, 0);
        rt_step_result r{};
        r.seqs = sr.data(); r.seq_capacity = uint32_t(sr.size());
        r.tokens = tk.data(); r.token_capacity = uint32_t(tk.size());
        r.logits = lg.data(); r.logits_capacity = lg.size();
        if (gate_.gated && !gate_.is_done(f.ticket)) {
            if (chance(60)) return advance();
            expect("collect", rt_collect(e_, f.ticket, &r, &err), {RT_NOT_READY}, err, S(f.ticket) + " early");
            return;
        }
        gate_.wait(f.ticket);
        if (ntok && chance(10)) {
            r.token_capacity = ntok - 1;
            expect("collect", rt_collect(e_, f.ticket, &r, &err), {RT_INVALID_ARGUMENT}, err, S(f.ticket) + " a token short");
            r.token_capacity = uint32_t(tk.size());
        }
        rt_step_detail d{};
        expect("collect", rt_collect_detail(e_, f.ticket, &r, &d, &err), {RT_OK}, err, S(f.ticket));
        int32_t plan_status = RT_OK;
        for (Want& w : f.want) if (plan_status == RT_OK) plan_status = w.status;
        if (r.status != plan_status) found("step " + S(f.ticket) + " ended " + S(uint32_t(r.status)) + ", expected " + S(uint32_t(plan_status)) + ": " + d.failure.message);
        if (r.plan_id != f.plan || r.seq_count != f.want.size() || r.token_count != ntok) found("step " + S(f.ticket) + ": wrong plan, sequence or token count");
        if (r.logits_count != nlog) found("step " + S(f.ticket) + ": " + S(r.logits_count) + " logits, expected " + S(nlog));
        size_t lat = 0;
        for (size_t k = 0; k < f.want.size(); ++k) {
            const Want& w = f.want[k];
            const std::string who = "step " + S(f.ticket) + " q" + S(w.seq);
            if (sr[k].seq_id != w.seq || sr[k].status != w.status || sr[k].token_count != w.tokens.size() || sr[k].accepted_drafts != w.accepted)
                found(who + ": status " + S(uint32_t(sr[k].status)) + ", " + S(sr[k].token_count) + " tokens, " + S(sr[k].accepted_drafts) + " accepted; expected " +
                      S(uint32_t(w.status)) + ", " + S(w.tokens.size()) + ", " + S(w.accepted));
            for (size_t t = 0; t < w.tokens.size(); ++t)
                if (tk[sr[k].token_offset + t] != w.tokens[t]) found(who + ": token " + S(tk[sr[k].token_offset + t]) + ", alone it is " + S(w.tokens[t]));
            if (std::memcmp(&sr[k].snapshot_out, &w.out, sizeof w.out) != 0) found(who + ": another snapshot_out");
            if (!w.logits.empty() && std::memcmp(lg.data() + lat, w.logits.data(), w.logits.size() * 4) != 0) found(who + ": logits differ from the ones it gets alone");
            lat += w.logits.size();
        }
        if (capture_) {
            for (Cap& c : f.caps) {
                Bytes b(c.bytes.size());
                expect("capture_read", rt_capture_read(e_, f.ticket, c.kind, c.index, c.gen, b.data(), b.size(), &err), {RT_OK}, err, S(f.ticket));
                if (c.known) compare("capture of step " + S(f.ticket) + (c.kind == RT_CAPTURE_PAGE ? " page " : " snapshot ") + S(c.index), b, c.bytes);
            }
            caps_held_.insert(f.ticket);
        }
        // Rows the step was free to write: take them as they are, now that it is over.
        expect("collect", rt_collect(e_, f.ticket, &r, &err), {RT_UNKNOWN_TICKET}, err, S(f.ticket) + " again");
        fl_.erase(fl_.begin() + i);
        learn();
    }
    // Rows of rejected drafts and of a failed relay may hold anything the write rule allows. They are read once the
    // page is free, and only that row is learnt.
    void learn() {
        std::vector<Unknown> keep;
        for (Unknown& u : unknown_) {
            bool gone = !gate_.is_done(u.ticket) || pinned(*u.page) || u.page->on_host || !lay_.caps.page_bytes;
            if (gone) { keep.push_back(u); continue; }
            Bytes b(u.page->bytes.size());
            rt_error err{};
            if (rt_page_read_raw(e_, u.page->ref, b.data(), b.size(), &err) != RT_OK) { keep.push_back(u); continue; }
            if (!rewritten(u)) lay_.put(u.page->bytes, u.t, lay_.row(b, u.t));
        }
        unknown_ = keep;
    }
    struct Unknown { uint64_t ticket; PageP page; uint32_t t; };
    // A later step of the owner wrote this row, so the books already know it.
    bool rewritten(const Unknown& u) {
        for (HeldP& h : live_)
            for (size_t i = 0; i < h->pages.size(); ++i)
                if (h->pages[i] == u.page && i * pool_.page_tokens + u.t < h->at->len) return true;
        return false;
    }

    // Another history of the same length is written into a sequence's own pages and snapshot, as a restore from disk
    // does. The refs stay the same, so anything the engine still holds for the old contents must go.
    void import(const HeldP& h) {
        if (!h->at->len || h->broken || !h->prompt.empty() || !bring_back(*h)) return;
        for (PageP& p : h->pages) if (p.use_count() > 2 + flights_holding(p) || has_unknown(*p)) return;
        if (h->snap && h->snap.use_count() > 2 + snaps_flying(h->snap)) return;
        for (PageP& p : h->pages) settle(*p);
        if (h->snap) settle(*h->snap);
        std::vector<uint32_t> t;
        const uint32_t open = pick(4);
        for (uint32_t i = 0; i < h->at->len; ++i) t.push_back((open * 17 + i * 5) % s_.model.vocab);
        h->at = o_.step(o_.root(), t);
        // Half the time the same token is fed next, so that only the bytes differ from what a step run ahead assumed.
        if (chance(50)) h->next = o_.drawn(h->at, h->spec, h->id);
        h->imported = true;  // a relay would still find the token of the old history: neither right nor refused
        for (Node* n = h->at; n->len; n = n->parent)
            for (size_t i = 0; i < n->toks.size(); ++i) {
                const uint32_t pos = n->len - uint32_t(n->toks.size() - i);
                lay_.put(h->pages[pos / pool_.page_tokens]->bytes, pos % pool_.page_tokens, n->rows[i]);
            }
        rt_error err{};
        if (lay_.caps.page_bytes)
            for (PageP& p : h->pages) expect("page_write_raw", rt_page_write_raw(e_, p->ref, p->bytes.data(), p->bytes.size(), &err), {RT_OK}, err, "import " + R(p->ref));
        if (h->snap) {
            h->snap->bytes = h->at->snap;
            expect("snapshot_write_raw", rt_snapshot_write_raw(e_, h->snap->ref, h->snap->bytes.data(), h->snap->bytes.size(), &err), {RT_OK}, err, "import " + R(h->snap->ref));
        }
        ++g_kinds["(histories imported)"];
    }
    long snaps_flying(const SnapP& p) { long n = 0; for (Flight& f : fl_) for (SnapP& x : f.snaps) n += x == p; return n; }

    void wrong_calls() {
        rt_error err{};
        rt_page_ref out{};
        rt_host_ref h{};
        Bytes b(lay_.caps.page_bytes);
        if (!stale_.empty()) {
            const rt_page_ref r = stale_[pick(uint32_t(stale_.size()))];
            switch (pick(5)) {
                case 0: expect("page_free", rt_page_free(e_, &r, 1, &err), {RT_STALE_REF}, err, "stale " + R(r)); break;
                case 1: expect("page_read_raw", rt_page_read_raw(e_, r, b.data(), b.size(), &err), {RT_STALE_REF}, err, "stale " + R(r)); break;
                case 2: expect("page_write_raw", rt_page_write_raw(e_, r, b.data(), b.size(), &err), {RT_STALE_REF}, err, "stale " + R(r)); break;
                case 3: expect("page_spill", rt_page_spill(e_, r, &h, &err), {RT_STALE_REF}, err, "stale " + R(r)); break;
                default:
                    for (auto& p : slot_)
                        if (p && pinned(*p) == 0) { expect("page_copy", rt_page_copy(e_, r, p->ref, &err), {RT_STALE_REF}, err, "stale " + R(r)); break; }
            }
        }
        if (!sstale_.empty() && chance(50)) {
            const rt_snapshot_ref r = sstale_[pick(uint32_t(sstale_.size()))];
            expect("snapshot_free", rt_snapshot_free(e_, &r, 1, &err), {RT_STALE_REF}, err, "stale " + R(r));
        }
        for (auto& p : slot_)
            if (p && pinned(*p) == 1 && chance(20)) {
                switch (pick(3)) {
                    case 0: expect("page_write_raw", rt_page_write_raw(e_, p->ref, b.data(), b.size(), &err), {RT_BUSY}, err, "pinned " + R(p->ref)); break;
                    case 1: expect("page_spill", rt_page_spill(e_, p->ref, &h, &err), {RT_BUSY}, err, "pinned " + R(p->ref)); break;
                    default: expect("page_free", rt_page_free(e_, &p->ref, 1, &err), {RT_BUSY}, err, "pinned " + R(p->ref));
                }
                break;
            }
        expect("page_alloc", rt_page_alloc(e_, pool_.page_count + 1, std::vector<rt_page_ref>(pool_.page_count + 1).data(), &err), {RT_OUT_OF_PAGES}, err, "one over the pool");
        expect("collect", rt_collect(e_, last_id_ + 5, nullptr, &err), {RT_INVALID_ARGUMENT}, err, "no buffer");
        (void)out;
    }

    void one() {
        const uint32_t k = pick(100);
        // The pools ran out, or a capture is owed: make room, so the next plans have something to run on.
        if (short_ && chance(80)) {
            short_ = false;
            junk_.clear();
            sweep(chance(50));
            uint32_t used = 0, sused = 0;
            for (auto& p : slot_) used += p != nullptr;
            for (auto& p : sslot_) sused += p != nullptr;
            if (live_.size() > 1 && (used + 6 > pool_.page_count || sused + 4 > pool_.snapshot_count)) { end(pick(uint32_t(live_.size()))); sweep(chance(50)); }
            return;
        }
        if (caps_held_.size() >= RT_CAPTURE_MAX_HELD && chance(70)) return release_capture();
        for (size_t i = 0; i < live_.size(); ++i)
            if ((live_[i]->at->len >= kMaxLen || live_[i]->broken) && chance(20)) return end(i);
        if (live_.size() < 2 || (k < 8 && live_.size() < 7)) return start();
        if (k < (steady_ ? 58 : 45)) { submit(); return; }
        if (k < 68) { if (!fl_.empty()) collect(pick(uint32_t(fl_.size()))); return; }
        if (k < 76) { if (gate_.gated) advance(); return; }
        if (k < 80) { if (live_.size() < 8) fork(live_[pick(uint32_t(live_.size()))]); return; }
        if (k < 85) { end(pick(uint32_t(live_.size()))); return; }
        if (k < 90) { read_all(*live_[pick(uint32_t(live_.size()))]); return; }
        if (k < 93) { junk_.clear(); sweep(false); return; }
        if (k < 96) {
            HeldP h = live_[pick(uint32_t(live_.size()))];
            // One page, or all of the sequence's, as when it makes room for another: that is what fills the host slots.
            if (chance(70)) for (const PageP& p : std::vector<PageP>(h->pages)) set_aside(p);
            else if (!h->pages.empty()) set_aside(h->pages[pick(uint32_t(h->pages.size()))]);
            return;
        }
        if (k < 97) return import(live_[pick(uint32_t(live_.size()))]);
        if (k < 98) return wrong_calls();
        if (!caps_held_.empty()) release_capture();
    }
    void release_capture() {
        rt_error err{};
        const uint64_t t = *caps_held_.begin();
        expect("capture_release", rt_capture_release(e_, t, &err), {RT_OK}, err, S(t));
        expect("capture_release", rt_capture_release(e_, t, &err), {RT_UNKNOWN_TICKET}, err, S(t) + " again");
        caps_held_.erase(t);
    }
    bool has_unknown(const Page& p) { for (auto& u : unknown_) if (u.page.get() == &p) return true; return false; }

public:
    static bool kDrafts;

private:
    const Setup& s_;
    Oracle& o_;
    std::mt19937_64 rng_;
    rt_pool_desc pool_{};
    Gate gate_;
    rt_engine* e_ = nullptr;
    Layout lay_;
    bool rec_ = false, check_ = false, capture_ = false;
    std::vector<uint32_t> slot_gen_, sslot_gen_;
    std::vector<PageP> slot_;
    std::vector<SnapP> sslot_;
    uint32_t host_live_ = 0;
    std::deque<rt_page_ref> stale_;
    std::deque<rt_snapshot_ref> sstale_;
    std::vector<PageP> hosted_;
    std::vector<SnapP> junk_;
    std::vector<HeldP> live_;
    std::vector<Flight> fl_;
    std::vector<Unknown> unknown_;
    std::set<uint64_t> caps_held_;
    bool short_ = false, steady_ = false;
    std::vector<uint64_t> last_in_;
    uint64_t ids_ = 0, plans_ = 0, submitted_ = 0, last_id_ = 0;
};
bool Round::kDrafts = true;

}  // namespace

int main(int argc, char** argv) {
    uint64_t calls = 100000, seed = 1, per = 2000;
    int only = -1;
    bool mlx = false, one = false;
    uint64_t stop_at = 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return std::strtoull(i + 1 < argc ? argv[++i] : "0", nullptr, 10); };
        if (a == "--calls") calls = val();
        else if (a == "--seed") seed = val();
        else if (a == "--model") only = int(val());
        else if (a == "--rounds-of") per = val();
        else if (a == "--mlx") mlx = true;
        else if (a == "--stop-at") stop_at = val();
        else if (a == "--one") one = true;
        else if (a == "--trace") g_trace = true;
        else if (a == "--no-drafts") Round::kDrafts = false;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<Setup> setups;
    if (mlx) {
#ifdef SHADOW_MLX
        setups.push_back(shadow_mlx::setup<Setup>());
#else
        std::fprintf(stderr, "built without MLX\n");
        return 2;
#endif
    } else {
        for (const Model& m : model_set()) {
            Setup s;
            s.model = m;
            s.make = [m](const rt_pool_desc& p, rt_complete_fn cb, void* ctx, rt_error* err) {
                rt_pool_desc q = p;
                q.executor = RT_EXECUTOR_REFERENCE;
                const rt_model_desc d = m.desc();
                return rt_engine_create(&d, &q, cb, ctx, err);
            };
            setups.push_back(s);
        }
    }
    std::vector<std::unique_ptr<Oracle>> oracles;
    const uint32_t kPages[2] = {4, 8};
    for (Setup& s : setups)
        for (uint32_t pt : kPages) oracles.push_back(std::make_unique<Oracle>(s, mlx ? 16 : pt, 64));
    uint64_t rounds = 0, bad = 0;
    for (uint64_t r = 0; g_calls < calls; ++r) {
        g_seed = seed + r;
        const size_t k = only >= 0 ? size_t(only) : size_t(g_seed % setups.size());
        const size_t pt = size_t((g_seed / setups.size()) % 2);
        g_log.clear();
        ++rounds;
        try {
            Round round(setups[k], *oracles[2 * k + pt], mlx ? 16 : kPages[pt], g_seed * 0x9E3779B97F4A7C15ull);
            round.run(per);
        } catch (const Found&) {
            if (++bad >= stop_at) break;
        }
        if (rounds % 200 == 0) for (auto& o : oracles) o->forget();
        if (one) break;
    }
    std::printf("SHADOW rounds=%llu calls=%llu refused_as_predicted=%llu steps=%llu sequence_steps=%llu bytes_compared=%llu disagreements=%llu\n",
                (unsigned long long)rounds, (unsigned long long)g_calls, (unsigned long long)g_wrong, (unsigned long long)g_steps,
                (unsigned long long)g_seq_steps, (unsigned long long)g_bytes, (unsigned long long)bad);
    for (auto& kv : g_kinds) std::printf("  %-22s %llu\n", kv.first.c_str(), (unsigned long long)kv.second);
    return bad ? 1 : 0;
}

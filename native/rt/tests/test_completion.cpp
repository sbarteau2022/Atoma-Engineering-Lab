// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Tests of the completion mode (audit finding F17): which thread calls
// rt_complete_fn, what a slow callback costs in each mode, and what the
// engine reports about it.
//
// What is parked in each test is said at the test. In RT_COMPLETION_INLINE a
// parked callback parks the execution thread itself, so the next queued step
// cannot start: that is the ABI v3 behaviour the source's own suite relies on
// (test_engine.cpp, not_ready_and_pinned_pages_busy). In
// RT_COMPLETION_DETACHED a parked callback parks only the completion thread.
//
// None of these tests judges a duration against a wall-clock threshold. A
// parked callback stays parked until the test releases it, so "the next step
// finished while the callback was still parked" is an ordering fact.
#include "rt_abi.h"
#include "rt_step_driver.h"
#include "rt_test_callback.h"
#include "rt_testing.h"
#include "tests/rt_test.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef RT_TESTING
#error "test_completion.cpp needs -DRT_TESTING (run_tests.sh sets it)"
#endif

namespace {

using namespace rt_drive;
using namespace rt_cb;

const uint32_t kModes[2] = {RT_COMPLETION_INLINE, RT_COMPLETION_DETACHED};

}  // namespace

RT_TEST(the_default_is_inline_and_the_extension_is_announced) {
    const Model model = model_set()[0];
    Driver d(model, 4, 32, 8);
    CHECK((rt_abi_extensions() & RT_EXT_COMPLETION) != 0);
    const rt_completion_stats c = completion(d.engine());
    CHECK(c.mode == RT_COMPLETION_INLINE);
    CHECK(c.pending == 0 && c.pending_max == 0 && c.delivered == 0 && c.callback_ns == 0);
    CHECK(c.last_ticket == 0 && c.last_callback_ns == 0 && c.delivery_wait_ns == 0);
}

RT_TEST(mode_refusals_say_why) {
    const Model model = model_set()[0];
    rt_error err{};
    CHECK(rt_engine_completion_set(nullptr, RT_COMPLETION_DETACHED, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::string(err.message) == "rt_engine_completion_set: engine is NULL");
    rt_completion_stats c{};
    CHECK(rt_engine_completion_get(nullptr, &c, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::string(err.message) == "rt_engine_completion_get: engine is NULL");

    {
        Driver d(model, 4, 32, 8);
        CHECK(rt_engine_completion_get(d.engine(), nullptr, &err) == RT_INVALID_ARGUMENT);
        CHECK(std::string(err.message) == "rt_engine_completion_get: out is NULL");
        CHECK(rt_engine_completion_set(d.engine(), 7, &err) == RT_INVALID_ARGUMENT);
        CHECK(has(err.message, "rt_engine_completion_set: mode: unknown completion mode") &&
              has(err.message, "got=7"));
        // Before the first plan the mode may be set, and set back.
        CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
        CHECK(completion(d.engine()).mode == RT_COMPLETION_DETACHED);
        CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
        CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_INLINE, &err) == RT_OK);
        CHECK(completion(d.engine()).mode == RT_COMPLETION_INLINE);
        CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);

        // After it, the mode is fixed.
        std::vector<Seq> seqs = {greedy_seq(1, 6, model.vocab)};
        StepBuf b;
        d.build(b, seqs, 10, 0);
        d.run(b, [](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* er) {
            return rt_collect(e, t, out, er);
        });
        CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_INLINE, &err) == RT_BUSY);
        CHECK(has(err.message, "rt_engine_completion_set: the completion mode is fixed once a plan") &&
              has(err.message, "submitted=1") && has(err.message, "mode=1") && has(err.message, "asked=0"));
        CHECK(completion(d.engine()).mode == RT_COMPLETION_DETACHED);
    }

    // An engine with no callback has nothing to deliver on a second thread.
    rt_model_desc m = model.desc();
    rt_pool_desc p{};
    p.page_tokens = 4;
    p.page_count = 8;
    p.snapshot_count = 4;
    p.max_in_flight = 1;
    p.executor = RT_EXECUTOR_REFERENCE;
    rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
    CHECK(e != nullptr);
    if (e) {
        CHECK(rt_engine_completion_set(e, RT_COMPLETION_DETACHED, &err) == RT_INVALID_ARGUMENT);
        CHECK(has(err.message, "rt_engine_completion_set: mode: RT_COMPLETION_DETACHED needs an engine "
                               "created with rt_complete_fn"));
        CHECK(rt_engine_completion_set(e, RT_COMPLETION_INLINE, &err) == RT_OK);
        rt_engine_destroy(e);
    }
}

// INLINE. Parked: the execution thread, inside ticket 1's callback. Ticket 2
// is queued behind it and cannot start; when the callback returns, the time it
// took is reported on ticket 2 as the callback's share of its gap.
RT_TEST(inline_a_parked_callback_holds_the_next_step_and_is_measured) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK && t1 == 1);
    CHECK(hook.wait_parked());
    const uint64_t parked_at = timing(d.engine()).now_ns;
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK && t2 == 2);

    CHECK(rt_collect(d.engine(), t2, &bc.result, &err) == RT_NOT_READY);
    CHECK(has(err.message, "state=queued"));
    rt_completion_stats cs = completion(d.engine());
    CHECK(cs.mode == RT_COMPLETION_INLINE && cs.pending == 1 && cs.delivered == 0);
    rt_engine_stats st{};
    CHECK(rt_engine_stats_get(d.engine(), &st, &err) == RT_OK);
    CHECK(st.completed == 1 && st.in_flight == 2);

    const uint64_t release_at = timing(d.engine()).now_ns;
    hook.release();
    CHECK(wait_done(hook.w, t2));
    rt_step_detail d2{};
    CHECK(rt_collect_detail(d.engine(), t2, &bc.result, &d2, &err) == RT_OK);
    CHECK(bc.result.status == RT_OK);
    CHECK(d2.prev_ticket == t1);
    CHECK(d2.start_ns >= release_at);                       // it waited for the callback
    CHECK(d2.prev_callback_ns >= release_at - parked_at);   // and the wait is on the record
    CHECK(d2.prev_callback_ns <= d2.gap_ns);

    CHECK(eventually([&] { return completion(d.engine()).delivered == 2; }));
    cs = completion(d.engine());
    CHECK(cs.pending == 0 && cs.pending_max == 1 && cs.last_ticket == t2);
    CHECK(cs.callback_max_ns >= d2.prev_callback_ns);
    CHECK(cs.callback_ns == timing(d.engine()).callback_ns);
    CHECK(cs.callback_ns == d2.prev_callback_ns + cs.last_callback_ns);
    CHECK(hook.entered() == (std::vector<uint64_t>{1, 2}));
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK);
}

// DETACHED. Parked: the completion thread, inside ticket 1's callback. The
// execution thread is free: ticket 2 starts, runs and is collected while that
// callback is still parked. This is the test that fails if the callback is
// ever again run by the thread that runs the steps.
RT_TEST(detached_a_parked_callback_does_not_hold_the_next_step) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    rt_error err{};
    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0;
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK && t1 == 1);
    CHECK(hook.wait_parked());
    const uint64_t parked_at = timing(d.engine()).now_ns;
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK && t2 == 2);

    // No callback can announce ticket 2 (the completion thread is parked), so
    // the test polls collect, which the ABI allows from any thread.
    rt_step_detail d2{};
    int32_t got = RT_NOT_READY;
    CHECK(eventually([&] {
        got = rt_collect_detail(d.engine(), t2, &bc.result, &d2, &err);
        return got != RT_NOT_READY;
    }));
    CHECK(got == RT_OK && bc.result.status == RT_OK && bc.result.token_count == 1);
    const uint64_t still_parked_at = timing(d.engine()).now_ns;
    {
        std::lock_guard<std::mutex> lk(hook.m);
        CHECK(hook.parked && !hook.released);  // ticket 1's callback has not returned
    }
    CHECK(d2.prev_ticket == t1 && d2.done_ns <= still_parked_at);
    CHECK(d2.prev_callback_ns == 0);  // the execution thread ran no callback
    rt_completion_stats cs = completion(d.engine());
    CHECK(cs.mode == RT_COMPLETION_DETACHED);
    CHECK(cs.pending == 2 && cs.pending_max == 2 && cs.delivered == 0);  // one running, one owed
    CHECK(hook.entered() == (std::vector<uint64_t>{1}));
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK);

    hook.release();
    CHECK(eventually([&] { return completion(d.engine()).delivered == 2; }));
    cs = completion(d.engine());
    CHECK(cs.pending == 0 && cs.last_ticket == t2);
    CHECK(hook.entered() == (std::vector<uint64_t>{1, 2}));  // in step order, also for a collected ticket
    // The parked time is on the record, measured on the completion thread.
    CHECK(cs.callback_max_ns >= still_parked_at - parked_at);
    CHECK(cs.callback_ns == timing(d.engine()).callback_ns);
    CHECK(cs.callback_ns >= cs.callback_max_ns);
    // Ticket 2's callback waited behind ticket 1's from its done_ns on.
    CHECK(cs.delivery_wait_ns >= still_parked_at - d2.done_ns);
}

// The mode changes who calls back and when. It must not change one token or
// one receipt (G-DET), and in DETACHED no step may carry callback time.
RT_TEST(the_mode_does_not_touch_tokens_or_receipts) {
    const Model model = model_set()[2];
    std::vector<std::vector<uint8_t>> receipts[2];
    std::vector<uint32_t> tokens[2];
    const uint32_t kSteps = 16;
    for (int run = 0; run < 2; ++run) {
        Driver d(model, 4, 128, 16);
        rt_error err{};
        CHECK(rt_engine_completion_set(d.engine(), kModes[run], &err) == RT_OK);
        std::vector<Seq> seqs = {greedy_seq(5, 10, model.vocab)};
        StepBuf b;
        rt_step_detail detail{};
        uint64_t callback_share = 0;
        for (uint32_t i = 0; i < kSteps; ++i) {
            d.build(b, seqs, 200 + i, 0);
            d.run(b, [&](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* er) {
                return rt_collect_detail(e, t, out, &detail, er);
            });
            callback_share += detail.prev_callback_ns;
            if (kModes[run] == RT_COMPLETION_DETACHED) CHECK(detail.prev_callback_ns == 0);
            receipts[run].emplace_back(b.result.receipt_sha256, b.result.receipt_sha256 + 32);
            d.advance(b, seqs);
        }
        tokens[run] = seqs[0].emitted;
        CHECK(eventually([&] { return completion(d.engine()).delivered == kSteps; }));
        const rt_completion_stats cs = completion(d.engine());
        CHECK(cs.mode == kModes[run] && cs.pending == 0 && cs.last_ticket == kSteps);
        CHECK(cs.callback_ns == timing(d.engine()).callback_ns);
        // INLINE: every callback but the last is some later step's prev_callback_ns.
        if (kModes[run] == RT_COMPLETION_INLINE) CHECK(callback_share + cs.last_callback_ns == cs.callback_ns);
    }
    CHECK(receipts[0] == receipts[1]);
    CHECK(tokens[0] == tokens[1] && tokens[0].size() == kSteps);
}

// rt_engine_destroy delivers every owed callback before it returns, in both
// modes. Parked: ticket 1's callback (the execution thread in INLINE, the
// completion thread in DETACHED), released just before the engine is destroyed
// with tickets 2 and 3 still owed or queued and nothing collected.
RT_TEST(destroy_delivers_every_owed_callback) {
    const Model model = model_set()[0];
    for (const uint32_t mode : kModes) {
        Hook hook;
        hook.park_on = 1;
        {
            Driver d(model, 4, 64, 16, 3, hooked, &hook);
            ReleaseOnExit guard{hook};
            rt_error err{};
            CHECK(rt_engine_completion_set(d.engine(), mode, &err) == RT_OK);
            std::vector<Seq> s1 = {greedy_seq(1, 6, model.vocab)};
            std::vector<Seq> s2 = {greedy_seq(2, 6, model.vocab)};
            std::vector<Seq> s3 = {greedy_seq(3, 6, model.vocab)};
            StepBuf b1, b2, b3;
            d.build(b1, s1, 1, 0);
            d.build(b2, s2, 2, 0);
            d.build(b3, s3, 3, 0);
            uint64_t t = 0;
            CHECK(rt_submit(d.engine(), &b1.plan, &t, &err) == RT_OK);
            CHECK(hook.wait_parked());
            CHECK(rt_submit(d.engine(), &b2.plan, &t, &err) == RT_OK);
            CHECK(rt_submit(d.engine(), &b3.plan, &t, &err) == RT_OK);
            if (mode == RT_COMPLETION_DETACHED) {
                rt_engine_stats st{};
                CHECK(eventually([&] {
                    return rt_engine_stats_get(d.engine(), &st, &err) == RT_OK && st.completed == 3;
                }));
                CHECK(completion(d.engine()).pending == 3);
            }
            hook.release();
        }  // engine destroyed here
        CHECK(hook.entered() == (std::vector<uint64_t>{1, 2, 3}));
        std::lock_guard<std::mutex> lk(hook.w.m);
        CHECK(hook.w.done.size() == 3);
    }
}

// The callback is C and must not throw. One that does has broken the ABI
// contract; in both modes the engine keeps what was thrown, latches the sticky
// fault and refuses new plans. Nothing is injected: the test's callback really
// throws.
RT_TEST(a_throwing_callback_latches_the_fault_with_its_text) {
    const Model model = model_set()[0];
    for (const uint32_t mode : kModes) {
        Hook hook;
        hook.throw_on = 1;
        Driver d(model, 4, 64, 16, 2, hooked, &hook);
        rt_error err{};
        CHECK(rt_engine_completion_set(d.engine(), mode, &err) == RT_OK);
        std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
        std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
        StepBuf ba, bc;
        d.build(ba, a, 100, 0);
        d.build(bc, c, 101, 0);
        uint64_t t1 = 0, t2 = 0;
        CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK);
        CHECK(wait_done(hook.w, t1));
        rt_error fault{};
        CHECK(eventually([&] { return rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status != RT_OK; }));
        CHECK(fault.status == RT_INTERNAL);
        std::printf("  fault text: %s\n", fault.message);
        CHECK(has(fault.message, "completion: rt_complete_fn threw; the callback must not throw"));
        CHECK(has(fault.message, "ticket=1") &&
              has(fault.message, "cause=unexpected exception: test callback broke its contract"));
        CHECK(eventually([&] { return completion(d.engine()).delivered == 1; }));  // counted, not lost
        CHECK(completion(d.engine()).pending == 0);

        CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_INTERNAL);
        CHECK(has(err.message, "rt_submit: engine faulted, refusing new plans; first fault: completion: "));
        // The step itself was good, and can still be collected.
        CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK);
        CHECK(ba.result.status == RT_OK && ba.result.token_count == 1);
    }
}

// ---- review P2-32 (engine-core-P6-draft.txt) ----------------------------------

// Three sequences keep the engine at max_in_flight 3 for many rounds. Every
// callback must run exactly once, in ticket order, in both modes, and the mode
// must stay fixed while steps are in flight (RT_BUSY, from either direction).
RT_TEST(under_load_every_callback_runs_exactly_once_and_in_order) {
    const Model model = model_set()[0];
    const uint32_t kRounds = 60;
    for (const uint32_t mode : kModes) {
        Hook hook;
        const uint64_t total = 3ull * kRounds + 3;
        {
            Driver d(model, 4, 256, 64, 3, hooked, &hook);
            rt_error err{};
            CHECK(rt_engine_completion_set(d.engine(), mode, &err) == RT_OK);
            std::vector<Seq> seqs[3] = {{greedy_seq(1, 6, model.vocab)},
                                        {greedy_seq(2, 7, model.vocab)},
                                        {greedy_seq(3, 8, model.vocab)}};
            StepBuf bufs[3];
            for (uint32_t r = 0; r < kRounds; ++r) {
                uint64_t t[3] = {0, 0, 0};
                for (int i = 0; i < 3; ++i) {
                    d.build(bufs[i], seqs[i], 1000 + 3 * r + i, 0);
                    CHECK(rt_submit(d.engine(), &bufs[i].plan, &t[i], &err) == RT_OK);
                }
                if (r == kRounds / 2) {  // steps in flight: the mode is fixed, both ways
                    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_INLINE, &err) == RT_BUSY);
                    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_BUSY);
                    CHECK(completion(d.engine()).mode == mode);
                }
                for (int i = 0; i < 3; ++i) {
                    CHECK(wait_done(hook.w, t[i]));
                    CHECK(rt_collect(d.engine(), t[i], &bufs[i].result, &err) == RT_OK);
                    d.advance(bufs[i], seqs[i]);
                }
            }
            // Three more plans, never waited for: destroy has to deliver them.
            uint64_t last[3];
            for (int i = 0; i < 3; ++i) {
                d.build(bufs[i], seqs[i], 9000 + i, 0);
                CHECK(rt_submit(d.engine(), &bufs[i].plan, &last[i], &err) == RT_OK);
            }
        }  // destroyed here
        const std::vector<uint64_t> got = hook.entered();
        CHECK(got.size() == total);
        bool exact = got.size() == total;
        for (size_t i = 0; i < got.size() && exact; ++i) exact = got[i] == i + 1;
        CHECK(exact);  // each ticket once, ascending: none lost, none doubled, none out of order
        CHECK(hook.most_at_once() == 1);
    }
}

// Part 5 stated the limit: the backlog of owed callbacks is reported, not
// bounded. It is also lost by nothing: 40 finished steps (13 times
// max_in_flight) wait behind one parked callback and all of them arrive.
RT_TEST(detached_the_backlog_is_reported_and_none_of_it_is_lost) {
    const Model model = model_set()[0];
    const uint32_t kSteps = 40;
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 128, 16, 3, hooked, &hook);
    ReleaseOnExit guard{hook};
    rt_error err{};
    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
    std::vector<Seq> seqs = {greedy_seq(1, 6, model.vocab)};
    StepBuf b;
    for (uint32_t i = 0; i < kSteps; ++i) {
        d.build(b, seqs, 300 + i, 0);
        uint64_t t = 0;
        CHECK(rt_submit(d.engine(), &b.plan, &t, &err) == RT_OK && t == i + 1);
        int32_t got = RT_NOT_READY;
        CHECK(eventually([&] {  // no callback can announce it: the completion thread is parked
            got = rt_collect(d.engine(), t, &b.result, &err);
            return got != RT_NOT_READY;
        }));
        CHECK(got == RT_OK);
        d.advance(b, seqs);
    }
    rt_completion_stats cs = completion(d.engine());
    CHECK(cs.pending == kSteps && cs.pending_max == kSteps && cs.delivered == 0);
    CHECK(cs.pending_max > 3);  // more than max_in_flight: nothing bounds it
    hook.release();
    CHECK(eventually([&] { return completion(d.engine()).delivered == kSteps; }));
    cs = completion(d.engine());
    CHECK(cs.pending == 0 && cs.pending_max == kSteps && cs.last_ticket == kSteps);
    const std::vector<uint64_t> got = hook.entered();
    bool exact = got.size() == kSteps;
    for (size_t i = 0; i < got.size() && exact; ++i) exact = got[i] == i + 1;
    CHECK(exact);
}

// rt_engine_destroy while a callback is parked, released from another thread:
// destroy must not return before that callback, and the ones owed behind it,
// have been delivered (rt_abi.h: "delivers every owed callback before it
// returns, in both modes"). The wait below can only make a destroy that
// returned early visible; a correct one is never late.
RT_TEST(destroy_blocks_on_a_parked_callback_and_delivers_after_its_release) {
    const Model model = model_set()[0];
    for (const uint32_t mode : kModes) {
        Hook hook;
        hook.park_on = 1;
        auto d = std::make_unique<Driver>(model, 4, 64, 16, 3, hooked, &hook);
        ReleaseOnExit guard{hook};
        rt_error err{};
        CHECK(rt_engine_completion_set(d->engine(), mode, &err) == RT_OK);
        std::vector<Seq> s1 = {greedy_seq(1, 6, model.vocab)};
        std::vector<Seq> s2 = {greedy_seq(2, 6, model.vocab)};
        StepBuf b1, b2;
        d->build(b1, s1, 1, 0);
        d->build(b2, s2, 2, 0);
        uint64_t t = 0;
        CHECK(rt_submit(d->engine(), &b1.plan, &t, &err) == RT_OK);
        CHECK(hook.wait_parked());
        CHECK(rt_submit(d->engine(), &b2.plan, &t, &err) == RT_OK);

        std::atomic<bool> started{false}, finished{false};
        std::thread destroyer([&] {
            started = true;
            d.reset();  // rt_engine_destroy
            finished = true;
        });
        CHECK(eventually([&] { return started.load(); }));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(!finished.load());  // ticket 1's callback has not returned
        CHECK(hook.entered().size() <= 2);
        hook.release();
        destroyer.join();
        CHECK(finished.load());
        CHECK(hook.entered() == (std::vector<uint64_t>{1, 2}));
    }
}

namespace {

// A callback that does what rt_abi.h forbids, to see what the engine does with
// it: it calls the engine from inside the callback, in both modes.
struct Reentrant {
    rt_engine* engine = nullptr;
    StepBuf* buf = nullptr;
    rt_drive::Waiter w;
    std::mutex m;
    int32_t stats = -1, timing = -1, completion = -1, fault = -1, set_inline = -1, set_detached = -1,
            collect = -1;
    uint32_t pending_seen = 0;
};

void reenter(void* ctx, uint64_t ticket) {
    auto* r = static_cast<Reentrant*>(ctx);
    rt_error err{};
    rt_engine_stats st{};
    rt_engine_timing tm{};
    rt_completion_stats cs{};
    rt_error fault{};
    const int32_t a = rt_engine_stats_get(r->engine, &st, &err);
    const int32_t b = rt_engine_timing_get(r->engine, &tm, &err);
    const int32_t c = rt_engine_completion_get(r->engine, &cs, &err);
    const int32_t d = rt_engine_fault_get(r->engine, &fault);
    const int32_t e = rt_engine_completion_set(r->engine, RT_COMPLETION_INLINE, &err);
    const int32_t f = rt_engine_completion_set(r->engine, RT_COMPLETION_DETACHED, &err);
    const int32_t g = rt_collect(r->engine, ticket, &r->buf->result, &err);
    {
        std::lock_guard<std::mutex> lk(r->m);
        r->stats = a;
        r->timing = b;
        r->completion = c;
        r->fault = d;
        r->set_inline = e;
        r->set_detached = f;
        r->collect = g;
        r->pending_seen = cs.pending;
    }
    rt_drive::on_complete(&r->w, ticket);
}

}  // namespace

// rt_engine.cpp promises that a callback which re-enters the engine cannot
// deadlock against it because the callback never runs under the engine mutex.
// The header still forbids it. Re-entry is also where a mode change from a
// callback would have to join the thread it runs on: it is refused (RT_BUSY)
// instead, since a callback exists only once a plan was submitted.
RT_TEST(a_callback_that_reenters_the_engine_does_not_deadlock) {
    const Model model = model_set()[0];
    for (const uint32_t mode : kModes) {
        Reentrant r;
        Driver d(model, 4, 64, 16, 1, reenter, &r);
        r.engine = d.engine();
        rt_error err{};
        CHECK(rt_engine_completion_set(d.engine(), mode, &err) == RT_OK);
        std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
        StepBuf b;
        d.build(b, a, 7, 0);
        r.buf = &b;
        uint64_t t = 0;
        CHECK(rt_submit(d.engine(), &b.plan, &t, &err) == RT_OK);
        CHECK(wait_done(r.w, t));
        std::lock_guard<std::mutex> lk(r.m);
        CHECK(r.stats == RT_OK && r.timing == RT_OK && r.completion == RT_OK && r.fault == RT_OK);
        CHECK(r.set_inline == RT_BUSY && r.set_detached == RT_BUSY);
        CHECK(r.collect == RT_OK && b.result.status == RT_OK && b.result.token_count == 1);
        CHECK(r.pending_seen == 1);  // its own step, still counted while the callback runs
    }
}

// rt_abi.h: gap_ns is start_ns minus the previous done_ns for every ticket but
// the first, also for one that was queued before the previous step finished
// (it used to say 0 there, which no code ever did). Ticket 1's callback is
// parked so that tickets 2 and 3 are both queued before ticket 2 starts; when
// it is released, ticket 3 follows ticket 2 at once, and the gap it sees is the
// time ticket 2's callback took on the execution thread.
RT_TEST(inline_gap_of_a_ticket_queued_before_the_previous_finished) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 3, hooked, &hook);
    ReleaseOnExit guard{hook};
    std::vector<Seq> s1 = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> s2 = {greedy_seq(2, 6, model.vocab)};
    std::vector<Seq> s3 = {greedy_seq(3, 6, model.vocab)};
    StepBuf b1, b2, b3;
    d.build(b1, s1, 1, 0);
    d.build(b2, s2, 2, 0);
    d.build(b3, s3, 3, 0);
    uint64_t t1 = 0, t2 = 0, t3 = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &b1.plan, &t1, &err) == RT_OK);
    CHECK(hook.wait_parked());
    CHECK(rt_submit(d.engine(), &b2.plan, &t2, &err) == RT_OK);
    CHECK(rt_submit(d.engine(), &b3.plan, &t3, &err) == RT_OK);
    hook.release();
    CHECK(wait_done(hook.w, t3));
    rt_step_detail d2{}, d3{};
    CHECK(rt_collect_detail(d.engine(), t2, &b2.result, &d2, &err) == RT_OK);
    CHECK(rt_collect_detail(d.engine(), t3, &b3.result, &d3, &err) == RT_OK);
    CHECK(d3.prev_ticket == t2);
    CHECK(d3.submit_ns < d2.done_ns);                   // queued before the previous step finished
    CHECK(d3.gap_ns == d3.start_ns - d2.done_ns);       // and the gap is still measured, not 0
    CHECK(d3.prev_callback_ns > 0 && d3.prev_callback_ns <= d3.gap_ns);
}

// Part 5, limit 2: "If the hand-over cannot allocate, the callback is delivered
// on the execution thread and the engine is faulted. That path is not tested."
// rt_testing_fail_handover makes the real push fail with std::bad_alloc.
RT_TEST(detached_a_failed_hand_over_faults_the_engine_and_still_delivers_once) {
    const Model model = model_set()[0];
    Hook hook;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    rt_error err{};
    CHECK(rt_testing_fail_handover(d.engine(), &err) == RT_INVALID_ARGUMENT);  // INLINE has no hand-over
    CHECK(has(err.message, "rt_testing_fail_handover: mode: there is no hand-over unless RT_COMPLETION_DETACHED"));
    CHECK(rt_testing_fail_handover(nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
    CHECK(rt_testing_fail_handover(d.engine(), &err) == RT_OK);
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0;
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK);
    CHECK(wait_done(hook.w, t1));  // delivered, by the execution thread
    rt_error fault{};
    CHECK(eventually([&] { return rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status != RT_OK; }));
    std::printf("  fault text: %s\n", fault.message);
    CHECK(fault.status == RT_INTERNAL);
    CHECK(has(fault.message, "worker: could not queue the completion callback"));
    CHECK(has(fault.message, "delivered on the execution thread (cause=out of host memory)"));
    CHECK(eventually([&] { return completion(d.engine()).delivered == 1; }));
    const rt_completion_stats cs = completion(d.engine());
    CHECK(cs.pending == 0 && cs.last_ticket == t1 && cs.mode == RT_COMPLETION_DETACHED);
    CHECK(hook.entered() == (std::vector<uint64_t>{1}));  // once, not twice, not zero times
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK && ba.result.status == RT_OK);
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_INTERNAL);  // sticky, as for any fault
    CHECK(has(err.message, "first fault: worker: could not queue the completion callback"));
}

// The same failure while the completion thread is still inside an earlier
// callback: the execution thread must not run the new callback beside it
// (rt_abi.h: one at a time, in step order). Ticket 1's callback is parked on the
// completion thread, ticket 2's hand-over fails.
RT_TEST(detached_a_failed_hand_over_keeps_callbacks_one_at_a_time_and_in_order) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    rt_error err{};
    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0;
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK);
    CHECK(hook.wait_parked());
    CHECK(rt_testing_fail_handover(d.engine(), &err) == RT_OK);
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK);
    rt_error fault{};
    CHECK(eventually([&] { return rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status != RT_OK; }));
    CHECK(has(fault.message, "worker: could not queue the completion callback"));
    // Ticket 1's callback is still parked. If the execution thread ran ticket
    // 2's callback now, it would enter within microseconds. Give it 300 ms.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (std::chrono::steady_clock::now() < until && hook.entered().size() < 2)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(hook.entered() == (std::vector<uint64_t>{1}));
    hook.release();
    CHECK(eventually([&] { return completion(d.engine()).delivered == 2; }));
    CHECK(hook.entered() == (std::vector<uint64_t>{1, 2}));
    CHECK(hook.most_at_once() == 1);
    CHECK(completion(d.engine()).pending == 0);
}

// The wait of the failed-hand-over fallback has two halves: the completion
// thread must hold no callback AND must have no ticket left in the owed queue.
// The first half is the test above. The second needs the completion thread
// idle with tickets still owed, a state that lasts an instant unless it is held
// (rt_testing_hold_completer): tickets 1 and 2 finish and sit in the queue,
// ticket 3's hand-over fails, and ticket 3's callback must not run until the
// completion thread has delivered 1 and 2. A wait on "idle" alone would run it
// first, at once.
RT_TEST(detached_a_failed_hand_over_waits_for_the_tickets_still_owed_before_it) {
    const Model model = model_set()[0];
    Hook hook;
    Driver d(model, 4, 64, 16, 3, hooked, &hook);
    rt_error err{};
    CHECK(rt_testing_hold_completer(d.engine(), 1, &err) == RT_INVALID_ARGUMENT);  // INLINE has none
    CHECK(rt_engine_completion_set(d.engine(), RT_COMPLETION_DETACHED, &err) == RT_OK);
    CHECK(rt_testing_hold_completer(d.engine(), 1, &err) == RT_OK);
    std::vector<Seq> s1 = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> s2 = {greedy_seq(2, 6, model.vocab)};
    std::vector<Seq> s3 = {greedy_seq(3, 6, model.vocab)};
    StepBuf b1, b2, b3;
    d.build(b1, s1, 1, 0);
    d.build(b2, s2, 2, 0);
    d.build(b3, s3, 3, 0);
    uint64_t t = 0;
    CHECK(rt_submit(d.engine(), &b1.plan, &t, &err) == RT_OK);
    CHECK(rt_submit(d.engine(), &b2.plan, &t, &err) == RT_OK);
    rt_engine_stats st{};
    CHECK(eventually([&] { return rt_engine_stats_get(d.engine(), &st, &err) == RT_OK && st.completed == 2; }));
    CHECK(completion(d.engine()).pending == 2 && completion(d.engine()).delivered == 0);
    CHECK(rt_testing_fail_handover(d.engine(), &err) == RT_OK);
    CHECK(rt_submit(d.engine(), &b3.plan, &t, &err) == RT_OK);
    rt_error fault{};
    CHECK(eventually([&] { return rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status != RT_OK; }));
    CHECK(has(fault.message, "worker: could not queue the completion callback"));
    // Tickets 1 and 2 are owed and the completion thread is idle: if the
    // execution thread ran ticket 3's callback now, it would enter within
    // microseconds. Give it 300 ms.
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (std::chrono::steady_clock::now() < until && hook.entered().empty())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(hook.entered().empty());
    CHECK(rt_testing_hold_completer(d.engine(), 0, &err) == RT_OK);
    CHECK(eventually([&] { return completion(d.engine()).delivered == 3; }));
    CHECK(hook.entered() == (std::vector<uint64_t>{1, 2, 3}));  // step order, 3 last
    CHECK(hook.most_at_once() == 1);
    CHECK(completion(d.engine()).pending == 0);
}

// Review P2-32. Every refusal is "<site>: <what> (<k>=<v>, ...)" (ONE_MIND 3.4.3),
// the two new ones included: they carried prose and no values.
RT_TEST(the_completion_refusals_carry_their_values) {
    const Model model = model_set()[0];
    rt_model_desc m = model.desc();
    rt_pool_desc p{};
    p.page_tokens = 4;
    p.page_count = 8;
    p.snapshot_count = 4;
    p.max_in_flight = 1;
    p.executor = RT_EXECUTOR_REFERENCE;
    rt_error err{};
    rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
    CHECK(e != nullptr);
    if (!e) return;
    CHECK(rt_engine_completion_set(e, RT_COMPLETION_DETACHED, &err) == RT_INVALID_ARGUMENT);
    const std::string text(err.message);
    CHECK(text.rfind("rt_engine_completion_set: mode: RT_COMPLETION_DETACHED needs an engine", 0) == 0);
    CHECK(text.size() > 1 && text.back() == ')' && has(err.message, "(asked=1, on_complete=NULL)"));
    rt_engine_destroy(e);
}

int main() { return rt_test::run_all(); }

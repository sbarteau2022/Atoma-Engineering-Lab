// Origin: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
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
#include "tests/rt_test.h"

#include <string>
#include <vector>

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

int main() { return rt_test::run_all(); }

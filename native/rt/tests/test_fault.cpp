// Origin: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Tests of the sticky engine fault (audit findings F4 and F11). The fault is
// latched when an internal invariant breaks. A caller cannot break one, so
// these tests do it through rt_testing.h, which exists only in a build with
// -DRT_TESTING: each hook corrupts one piece of real bookkeeping, and the
// engine then has to notice it on its normal path. No hook writes the fault.
// (A third way to the fault needs no hook, a callback that throws; it is in
// test_completion.cpp.)
//
// Setup shared by the tests: completion mode INLINE, ticket 1's callback
// parked. That parks the execution thread itself, so ticket 2 is queued and
// provably not started when the hook breaks it.
#include "rt_abi.h"
#include "rt_step_driver.h"
#include "rt_test_callback.h"
#include "rt_testing.h"
#include "tests/rt_test.h"

#include <string>
#include <vector>

#ifndef RT_TESTING
#error "test_fault.cpp needs -DRT_TESTING (run_tests.sh sets it)"
#endif

namespace {

using namespace rt_drive;
using namespace rt_cb;

// "<site>: <what> (<k>=<v>, ...)", one line.
bool diag_shaped(const char* text) {
    const std::string s(text);
    const size_t colon = s.find(": ");
    return colon != std::string::npos && colon != 0 && s.find('\n') == std::string::npos;
}

}  // namespace

RT_TEST(break_refusals_say_why) {
    const Model model = model_set()[0];
    Driver d(model, 4, 32, 8);
    rt_error err{};
    uint64_t t = 0;
    CHECK(rt_testing_break(nullptr, RT_TESTING_BREAK_LOSE_PAGE_PIN, &t, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_testing_break(d.engine(), RT_TESTING_BREAK_LOSE_PAGE_PIN, nullptr, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_testing_break(d.engine(), 9, &t, &err) == RT_INVALID_ARGUMENT);
    CHECK(has(err.message, "rt_testing_break: what: unknown break") && has(err.message, "got=9"));
    CHECK(rt_testing_break(d.engine(), RT_TESTING_BREAK_DROP_QUEUED_TICKET, &t, &err) == RT_NOT_READY);
    CHECK(has(err.message, "no queued ticket to break") && has(err.message, "queued=0"));
    // A refused break broke nothing.
    rt_error fault{};
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status == RT_OK);
}

// A pin the plan holds is lost while the plan waits. The unpin after its step
// then fails. The engine must: fail that step with the reason, latch the
// reason as the engine fault, refuse every later plan with it, keep serving
// collect, and still report the fault from rt_engine_fault_get.
RT_TEST(a_lost_pin_latches_the_fault_and_every_later_submit_is_refused) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc, bd;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0, t3 = 0, broken = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK && t1 == 1);
    CHECK(hook.wait_parked());
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK && t2 == 2);

    rt_error fault{};
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status == RT_OK);  // healthy so far
    CHECK(rt_testing_break(d.engine(), RT_TESTING_BREAK_LOSE_PAGE_PIN, &broken, &err) == RT_OK);
    CHECK(broken == t2);
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status == RT_OK);  // the hook latched nothing

    hook.release();
    CHECK(wait_done(hook.w, t2));
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK);
    CHECK(fault.status == RT_INTERNAL);
    std::printf("  fault text: %s\n", fault.message);
    CHECK(has(fault.message, "worker: unpin failed after the step; pins may be leaked"));
    CHECK(has(fault.message, "ticket=2") && has(fault.message, "pool=pages"));
    CHECK(has(fault.message, "cause=RT_INVALID_ARGUMENT: unpin: page") && has(fault.message, "has 0 pins"));
    CHECK(diag_shaped(fault.message));

    // The step whose unpin failed says so itself.
    rt_step_detail d2{};
    CHECK(rt_collect_detail(d.engine(), t2, &bc.result, &d2, &err) == RT_OK);
    CHECK(bc.result.status == RT_INTERNAL && d2.failure.status == RT_INTERNAL);
    CHECK(std::string(d2.failure.message) == std::string(fault.message));
    // The step before it was good and stays collectable.
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK && ba.result.status == RT_OK);

    // Sticky: refused now, and refused again.
    std::vector<Seq> e = {greedy_seq(3, 6, model.vocab)};
    d.build(bd, e, 102, 0);
    for (int i = 0; i < 2; ++i) {
        CHECK(rt_submit(d.engine(), &bd.plan, &t3, &err) == RT_INTERNAL);
        CHECK(has(err.message, "rt_submit: engine faulted, refusing new plans; first fault: worker: unpin failed"));
    }
    rt_error again{};
    CHECK(rt_engine_fault_get(d.engine(), &again) == RT_OK);
    CHECK(std::string(again.message) == std::string(fault.message));
    rt_engine_stats st{};
    CHECK(rt_engine_stats_get(d.engine(), &st, &err) == RT_OK);
    CHECK(st.in_flight == 0 && st.submitted == 2 && st.completed == 2);
    CHECK(timing(d.engine()).steps_failed == 1);
}

// A queued ticket vanishes from the ticket map. The worker must not run
// anything for it, must latch the fault naming the ticket, and must go on to
// later work only to refuse it.
RT_TEST(a_vanished_ticket_latches_the_fault) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc, bd;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0, t3 = 0, broken = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK);
    CHECK(hook.wait_parked());
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK);
    CHECK(rt_testing_break(d.engine(), RT_TESTING_BREAK_DROP_QUEUED_TICKET, &broken, &err) == RT_OK);
    CHECK(broken == t2);
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK);

    hook.release();
    rt_error fault{};
    CHECK(eventually([&] { return rt_engine_fault_get(d.engine(), &fault) == RT_OK && fault.status != RT_OK; }));
    std::printf("  fault text: %s\n", fault.message);
    CHECK(fault.status == RT_INTERNAL);
    CHECK(has(fault.message, "worker: queued ticket is missing from the ticket map"));
    CHECK(has(fault.message, "ticket=2") && has(fault.message, "in_flight=1"));
    CHECK(diag_shaped(fault.message));

    CHECK(rt_collect(d.engine(), t2, &bc.result, &err) == RT_UNKNOWN_TICKET);
    std::vector<Seq> e = {greedy_seq(3, 6, model.vocab)};
    d.build(bd, e, 102, 0);
    CHECK(rt_submit(d.engine(), &bd.plan, &t3, &err) == RT_INTERNAL);
    CHECK(has(err.message, "first fault: worker: queued ticket is missing"));
    // What the fault text warns of is true: the slot and the pins are gone.
    rt_engine_stats st{};
    CHECK(rt_engine_stats_get(d.engine(), &st, &err) == RT_OK);
    CHECK(st.in_flight == 1 && st.completed == 1 && st.pages_pinned >= 1);
    // No step ran for the vanished ticket, so no callback fired for it.
    CHECK(hook.entered() == (std::vector<uint64_t>{1}));
}

int main() { return rt_test::run_all(); }

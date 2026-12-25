// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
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
#include "rt_page_pool.h"
#include "rt_step_driver.h"
#include "rt_test_callback.h"
#include "rt_testing.h"
#include "tests/rt_test.h"

#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#ifndef RT_TESTING
#error "test_fault.cpp needs -DRT_TESTING (run_tests.sh sets it)"
#endif

// Allocation failure on demand, for the one test that needs the real
// std::bad_alloc. Off unless a test arms it, and then only on the arming
// thread: the engine's own threads allocate as always.
namespace {
thread_local int g_fail_nth_alloc = 0;  // N > 0: the Nth allocation of this thread from now on throws
}
// (noinline: the compiler must not see free() meet a pointer it knows came from new.)
__attribute__((noinline)) static void release(void* p) noexcept { std::free(p); }
void* operator new(std::size_t n) {
    if (g_fail_nth_alloc > 0 && --g_fail_nth_alloc == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }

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

// Review P2-32. The first fault is the one the engine reports, and a step
// whose own unpin fails reports its own cause. Ticket 1's callback throws
// (fault A, "completion: ..."); ticket 2, queued behind it with a lost pin, then
// fails its unpin (cause B). B used to be replaced by A on the step and was
// written nowhere else: a message dropped. Now the step carries B, A stays the
// engine fault, and B is also written to stderr as a fault that was not latched.
RT_TEST(a_second_fault_is_not_dropped_and_a_step_reports_its_own_cause) {
    const Model model = model_set()[0];
    Hook hook;
    hook.park_on = 1;
    hook.throw_on = 1;
    Driver d(model, 4, 64, 16, 2, hooked, &hook);
    ReleaseOnExit guard{hook};
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> c = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bc;
    d.build(ba, a, 100, 0);
    d.build(bc, c, 101, 0);
    uint64_t t1 = 0, t2 = 0, broken = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &ba.plan, &t1, &err) == RT_OK);
    CHECK(hook.wait_parked());
    CHECK(rt_submit(d.engine(), &bc.plan, &t2, &err) == RT_OK);
    CHECK(rt_testing_break(d.engine(), RT_TESTING_BREAK_LOSE_PAGE_PIN, &broken, &err) == RT_OK);
    CHECK(broken == t2);

    StderrCapture capture;
    hook.release();  // callback 1 returns by throwing: fault A, then the worker takes ticket 2
    CHECK(wait_done(hook.w, t2));
    const std::string written = capture.finish();

    rt_error fault{};
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK);
    CHECK(has(fault.message, "completion: rt_complete_fn threw") && has(fault.message, "ticket=1"));  // A stands

    rt_step_detail d2{};
    CHECK(rt_collect_detail(d.engine(), t2, &bc.result, &d2, &err) == RT_OK);
    CHECK(bc.result.status == RT_INTERNAL && d2.failure.status == RT_INTERNAL);
    CHECK(has(d2.failure.message, "worker: unpin failed after the step; pins may be leaked"));  // its own cause
    CHECK(has(d2.failure.message, "ticket=2") && has(d2.failure.message, "has 0 pins"));
    CHECK(!has(d2.failure.message, "completion: rt_complete_fn threw"));
    // And B was written down, with the reason it is not the engine fault.
    CHECK(has(written.c_str(), "rt_engine: a later fault was not latched; the first fault stands: "));
    CHECK(has(written.c_str(), "worker: unpin failed after the step") && has(written.c_str(), "ticket=2"));
    CHECK(rt_collect(d.engine(), t1, &ba.result, &err) == RT_OK && ba.result.status == RT_OK);
}

// Review P2-32. pin() and unpin() keep their per-call count in the page slots.
// A refusal leaves nothing behind (test_diag.cpp), but a refusal is not the
// only way out of the loop that counts: building the text of a refusal can
// itself run out of memory, and std::bad_alloc is not a Failure. The first
// allocation of the call is made while the text of the third ref's refusal is
// built, after the first two refs were counted; they must be forgotten.
RT_TEST(pin_and_unpin_forget_their_counts_when_the_refusal_text_runs_out_of_memory) {
    rt::PagePool pool(4, 0, 16, false);
    const std::vector<rt_page_ref> pg = pool.alloc(2);
    const rt_page_ref a = pg[0], c = pg[1];
    rt_page_ref stale = c;
    stale.generation += 1;
    const std::vector<rt_page_ref> refs = {a, a, stale};
    const std::vector<rt_page_ref> one = {a};

    g_fail_nth_alloc = 1;
    bool oom = false;
    try {
        pool.pin(refs);
    } catch (const std::bad_alloc&) {
        oom = true;
    } catch (const rt::Failure&) {
    }
    g_fail_nth_alloc = 0;
    CHECK(oom);
    CHECK(pool.pinned_count() == 0);
    pool.pin(one);    // adds 3 if the two counts of the failed call were left in the slot
    pool.unpin(one);
    CHECK(pool.pinned_count() == 0);  // and then a page stays pinned for good
    pool.free(&a, 1);                 // RT_BUSY while it does

    const std::vector<rt_page_ref> pg2 = pool.alloc(1);
    const rt_page_ref e = pg2[0];
    rt_page_ref stale2 = c;
    stale2.generation += 1;
    const std::vector<rt_page_ref> refs2 = {e, e, stale2};
    const std::vector<rt_page_ref> one_e = {e};
    pool.pin(one_e);
    g_fail_nth_alloc = 1;
    oom = false;
    try {
        pool.unpin(refs2);
    } catch (const std::bad_alloc&) {
        oom = true;
    } catch (const rt::Failure&) {
    }
    g_fail_nth_alloc = 0;
    CHECK(oom);
    CHECK(pool.pinned_count() == 1);
    pool.unpin(one_e);  // "has 1 pins, unpinning 3" if the count had stayed
    CHECK(pool.pinned_count() == 0);
}

// Packet SV-7, ONE_MIND.md §8.4.9. The hook is rt_testing_corrupt_byte. The
// next deterministic read names the page, its generation and the block.
RT_TEST(corrupt_page_byte_is_refused_by_the_next_deterministic_read) {
    using namespace rt_drive;
    const Model model = model_set()[1];
    Driver d(model, 4, 16, 1);
    rt_error err{};
    CHECK(rt_engine_set_content_check(d.engine(), 2, &err) == RT_INVALID_ARGUMENT);
    CHECK(rt_engine_set_content_check(d.engine(), 1, &err) == RT_OK);
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].next = prompt(1, 4, model.vocab);
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    seqs[0].sample.temperature = 1.0f;
    seqs[0].sample.top_p = 1.0f;
    StepBuf b;
    rt_step_detail detail{};
    const CollectFn collect = [&](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
        return rt_collect_detail(e, t, out, &detail, err);
    };
    d.build(b, seqs, 1, 0);
    d.run(b, collect);
    CHECK(detail.failure.status == RT_OK);
    CHECK(rt_engine_set_content_check(d.engine(), 0, &err) == RT_BUSY);
    d.advance(b, seqs);
    const rt_page_ref page = seqs[0].pages.at(0);
    CHECK(rt_testing_corrupt_byte(d.engine(), RT_TESTING_CORRUPT_PAGE_BYTE, page.index, &err) == RT_OK);
    d.build(b, seqs, 2, 0);
    d.run(b, collect);
    CHECK(detail.failure.status == RT_INTERNAL);
    const std::string m = detail.failure.message;
    CHECK(m.find("page content tag mismatch") != std::string::npos);
    CHECK(m.find("index=" + std::to_string(page.index)) != std::string::npos);
    CHECK(m.find("generation=" + std::to_string(page.generation)) != std::string::npos);
    CHECK(m.find("block=0") != std::string::npos);
    // digest_check_ns is the field a deterministic step reports (SV-7).
    CHECK(detail.digest_check_ns <= detail.exec_end_ns - detail.start_ns);
}

// The same for the recurrent state a step wrote: the worker records its tag too, before the pins go.
RT_TEST(corrupt_snapshot_byte_is_refused_by_the_next_deterministic_read) {
    using namespace rt_drive;
    const Model model = model_set()[0];
    Driver d(model, 4, 16, 4);
    rt_error err{};
    CHECK(rt_engine_set_content_check(d.engine(), 1, &err) == RT_OK);
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].next = prompt(1, 4, model.vocab);
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    StepBuf b;
    d.build(b, seqs, 1, 0);
    d.run(b, rt_collect);
    CHECK(b.result.status == RT_OK);
    d.advance(b, seqs);
    CHECK(rt_testing_corrupt_byte(d.engine(), RT_TESTING_CORRUPT_SNAPSHOT_BYTE, seqs[0].snap.index, &err) == RT_OK);
    d.build(b, seqs, 2, 0);
    d.run(b, rt_collect);
    CHECK(b.result.status == RT_INTERNAL);
    CHECK(last_step_failure().find("snapshot content tag mismatch") != std::string::npos);
}

// Certifier, R15 (PR #48 audit). Content checking is off by default: the same
// corruption goes through a deterministic step unrefused and the step reports
// no check time. The served path pays nothing for SV-7 unless asked.
RT_TEST(content_check_is_off_by_default_and_a_deterministic_step_does_not_hash) {
    using namespace rt_drive;
    const Model model = model_set()[1];
    Driver d(model, 4, 16, 1);
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].next = prompt(1, 4, model.vocab);
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    seqs[0].sample.temperature = 1.0f;
    seqs[0].sample.top_p = 1.0f;
    StepBuf b;
    rt_step_detail detail{};
    const CollectFn collect = [&](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
        return rt_collect_detail(e, t, out, &detail, err);
    };
    d.build(b, seqs, 1, 0);
    d.run(b, collect);
    CHECK(detail.failure.status == RT_OK);
    d.advance(b, seqs);
    rt_error err{};
    CHECK(rt_testing_corrupt_byte(d.engine(), RT_TESTING_CORRUPT_PAGE_BYTE, seqs[0].pages.at(0).index, &err) ==
          RT_OK);
    d.build(b, seqs, 2, 0);
    d.run(b, collect);
    CHECK(detail.failure.status == RT_OK);
    CHECK(detail.digest_check_ns == 0);
}

int main() { return rt_test::run_all(); }

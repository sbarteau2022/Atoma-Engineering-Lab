// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Tests for what the intake refactor added to the engine core:
//  - failure text survives from the point of failure to the caller, and has
//    the one shape rt::Diag defines;
//  - rt_collect_detail reports a step timeline whose stamps are ordered and
//    whose totals match rt_engine_timing_get;
//  - none of it changes a receipt (G-DET).
// Every failure here is produced by the real engine on a real refused input.
// Nothing is injected.
#include "rt_abi.h"
#include "rt_internal.h"
#include "rt_page_pool.h"
#include "rt_snapshot_store.h"
#include "rt_step_driver.h"
#include "tests/rt_test.h"

#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace rt_drive;

bool has(const char* text, const char* needle) { return std::strstr(text, needle) != nullptr; }

// "<site>: <what> (<k>=<v>, ...)": a site before the first colon, no newline,
// and balanced parentheses when a value list is present.
bool diag_shaped(const char* text) {
    const std::string s(text);
    const size_t colon = s.find(": ");
    if (colon == std::string::npos || colon == 0) return false;
    if (s.find('\n') != std::string::npos) return false;
    const size_t open = s.rfind(" (");
    if (open != std::string::npos && s.find('=', open) != std::string::npos && s.back() != ')') return false;
    return true;
}

Seq greedy_seq(uint64_t id, uint32_t len, uint32_t vocab) {
    Seq s;
    s.id = id;
    s.next = prompt(0xD1A6 + id, len, vocab);
    s.sample.kind = RT_SAMPLE_GREEDY;
    s.sample.temperature = 1.0f;
    s.sample.top_p = 1.0f;
    return s;
}

struct DetailCollect {
    rt_step_detail detail{};
    CollectFn fn() {
        return [this](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
            return rt_collect_detail(e, t, out, &detail, err);
        };
    }
};

}  // namespace

RT_TEST(diag_builder_shape) {
    const std::string a = rt::Diag("site: thing is wrong").kv("got", 3).kv("max", 2);
    CHECK(a == "site: thing is wrong (got=3, max=2)");
    const std::string b = rt::Diag("site: no values");
    CHECK(b == "site: no values");
    const std::string c = rt::Diag("s: x").kv("name", "abc").kv("ptr", static_cast<const char*>(nullptr));
    CHECK(c == "s: x (name=abc, ptr=NULL)");
    CHECK(std::string(rt::status_name(RT_UNKNOWN_TICKET)) == "RT_UNKNOWN_TICKET");
    CHECK(std::string(rt::status_name(42)) == "RT_?");
}

RT_TEST(long_message_is_visibly_cut) {
    rt_error err{};
    const std::string longer(400, 'x');
    rt::write_error(&err, RT_INTERNAL, longer.c_str());
    CHECK(std::strlen(err.message) == sizeof(err.message) - 1);
    CHECK(has(err.message + sizeof(err.message) - 4, "..."));
    const std::string exact(sizeof(err.message) - 1, 'y');
    rt::write_error(&err, RT_INTERNAL, exact.c_str());
    CHECK(std::string(err.message) == exact);  // fits: not marked as cut
}

RT_TEST(refusals_name_site_field_and_values) {
    const Model model = model_set()[0];
    rt_error err{};
    rt_model_desc m = model.desc();
    rt_pool_desc p{};
    p.page_tokens = 3;
    p.page_count = 8;
    p.snapshot_count = 4;
    p.max_in_flight = 1;
    p.executor = RT_EXECUTOR_REFERENCE;
    CHECK(rt_engine_create(&m, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(err.status == RT_INVALID_ARGUMENT);
    CHECK(has(err.message, "rt_engine_create: pool.page_tokens") && has(err.message, "got=3"));
    CHECK(diag_shaped(err.message));

    p.page_tokens = 4;
    p.max_in_flight = 9;
    CHECK(rt_engine_create(&m, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(has(err.message, "pool.max_in_flight") && has(err.message, "got=9") && has(err.message, "max=3"));

    CHECK(rt_engine_create(nullptr, &p, nullptr, nullptr, &err) == nullptr);
    CHECK(std::string(err.message) == "rt_engine_create: model is NULL");

    Driver d(model, 4, 8, 4);
    rt_step_result r{};
    CHECK(rt_collect(d.engine(), 77, &r, &err) == RT_UNKNOWN_TICKET);
    CHECK(has(err.message, "rt_collect: ") && has(err.message, "ticket=77") && has(err.message, "next_ticket=1"));
    CHECK(diag_shaped(err.message));

    uint64_t t = 0;
    CHECK(rt_submit(d.engine(), nullptr, &t, &err) == RT_INVALID_ARGUMENT);
    CHECK(std::string(err.message) == "rt_submit: plan is NULL");

    float f = 0.0f;
    rt_page_ref pg{};
    CHECK(rt_page_alloc(d.engine(), 1, &pg, &err) == RT_OK);
    CHECK(rt_page_read(d.engine(), pg, &f, 1, &err) == RT_INVALID_ARGUMENT);
    CHECK(has(err.message, "rt_page_read: floats") && has(err.message, "got=1") && has(err.message, "expected=384"));
    rt_host_ref host{};
    CHECK(rt_page_spill(d.engine(), pg, &host, &err) == RT_OUT_OF_PAGES);
    CHECK(has(err.message, "rt_page_spill: spill") && has(err.message, "host_slots=0"));

    rt_engine_caps caps{};
    CHECK(rt_engine_describe(d.engine(), &caps, &err) == RT_OK);
    CHECK(err.status == RT_OK && err.message[0] == '\0');  // success clears the error
}

RT_TEST(in_flight_limit_says_how_many) {
    const Model model = model_set()[0];
    Driver d(model, 4, 32, 8, 1);
    std::vector<Seq> a = {greedy_seq(1, 6, model.vocab)};
    std::vector<Seq> b2 = {greedy_seq(2, 6, model.vocab)};
    StepBuf ba, bb;
    d.build(ba, a, 10, 0);
    d.build(bb, b2, 11, 0);
    uint64_t ta = 0, tb = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &ba.plan, &ta, &err) == RT_OK);
    // The first ticket holds the only slot until it is collected.
    CHECK(rt_submit(d.engine(), &bb.plan, &tb, &err) == RT_BUSY);
    CHECK(has(err.message, "rt_submit: in-flight limit reached") && has(err.message, "plan_id=11") &&
          has(err.message, "in_flight=1") && has(err.message, "max_in_flight=1"));
    CHECK(wait_done(d.waiter(), ta));
    CHECK(rt_collect(d.engine(), ta, &ba.result, &err) == RT_OK);
    CHECK(rt_submit(d.engine(), &bb.plan, &tb, &err) == RT_OK);
    CHECK(wait_done(d.waiter(), tb));
    CHECK(rt_collect(d.engine(), tb, &bb.result, &err) == RT_OK);
}

// The source reported a per-sequence refusal as a bare status code. The step
// now says which ticket, which sequence and why.
RT_TEST(per_sequence_refusal_keeps_its_reason) {
    const Model model = model_set()[0];
    Driver d(model, 4, 32, 8);
    std::vector<Seq> seqs = {greedy_seq(7, 6, model.vocab), greedy_seq(8, 6, model.vocab)};
    StepBuf b;
    d.build(b, seqs, 55, 0);
    std::vector<uint32_t> drafts = {1, 2};
    b.seqs[1].draft_count = 2;  // the CPU oracle does not run drafts
    b.plan.draft_tokens = drafts.data();
    b.plan.draft_token_count = 2;
    uint64_t t = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(d.waiter(), t));
    rt_step_detail detail{};
    CHECK(rt_collect_detail(d.engine(), t, &b.result, &detail, &err) == RT_OK);  // v3: collect succeeds
    CHECK(b.result.status == RT_UNSUPPORTED);
    CHECK(b.rseqs[0].status == RT_OK && b.rseqs[1].status == RT_UNSUPPORTED);
    CHECK(detail.failure.status == RT_UNSUPPORTED);
    std::printf("  step failure text: %s\n", detail.failure.message);
    CHECK(detail.failed_seqs == 1 && detail.seq_count == 2 && detail.tokens_out == 1);
    CHECK(has(detail.failure.message, "ticket 1 plan 55 seq[1] seq_id=8: "));
    CHECK(has(detail.failure.message, "drafts are not implemented") && has(detail.failure.message, "draft_count=2"));
}

// A failure thrown from inside the executor while a step runs. The TPPE
// spiral must keep expanding strictly; with radial_span = 40 the radius
// saturates in double precision (tanh(r / 2) stops growing) inside a 96-token
// prefill and the position table refuses the next point. The source kept only
// RT_INTERNAL for this.
RT_TEST(executor_failure_keeps_its_message) {
    Model model = model_set()[3];
    model.tppe.radial_span = 40.0;
    Driver d(model, 4, 64, 8);
    std::vector<Seq> seqs = {greedy_seq(3, 96, model.vocab)};
    StepBuf b;
    d.build(b, seqs, 9, 0);
    uint64_t t = 0;
    rt_error err{};
    CHECK(rt_submit(d.engine(), &b.plan, &t, &err) == RT_OK);
    CHECK(wait_done(d.waiter(), t));
    rt_step_detail detail{};
    CHECK(rt_collect_detail(d.engine(), t, &b.result, &detail, &err) == RT_OK);
    CHECK(b.result.status == RT_INTERNAL);
    CHECK(b.result.seq_count == 1 && b.rseqs[0].status == RT_INTERNAL && b.result.token_count == 0);
    CHECK(detail.failure.status == RT_INTERNAL && detail.failed_seqs == 1);
    std::printf("  step failure text: %s\n", detail.failure.message);
    CHECK(has(detail.failure.message, "ticket 1 plan 9: executor failed: RT_INTERNAL: tppe: radius"));
    CHECK(has(detail.failure.message, "at position "));
    // The engine is still healthy: a refused step is not a broken invariant.
    rt_error fault{};
    CHECK(rt_engine_fault_get(d.engine(), &fault) == RT_OK);
    CHECK(fault.status == RT_OK && fault.message[0] == '\0');
    rt_engine_stats s{};
    CHECK(rt_engine_stats_get(d.engine(), &s, &err) == RT_OK);
    CHECK(s.pages_pinned == 0 && s.in_flight == 0);
    rt_engine_timing tm{};
    CHECK(rt_engine_timing_get(d.engine(), &tm, &err) == RT_OK);
    CHECK(tm.steps == 1 && tm.steps_failed == 1 && tm.tokens_out == 0);
}

RT_TEST(step_timeline_is_ordered_and_sums_to_the_totals) {
    const Model model = model_set()[0];
    Driver d(model, 4, 128, 16);
    std::vector<Seq> seqs = {greedy_seq(1, 9, model.vocab), greedy_seq(2, 14, model.vocab)};
    DetailCollect dc;
    StepBuf b;
    uint64_t prev_ticket = 0, prev_done = 0;
    rt_engine_timing sum{};
    const uint32_t kSteps = 40;
    for (uint32_t i = 0; i <= kSteps; ++i) {
        d.build(b, seqs, 1000 + i, 0);
        const uint64_t ticket = d.run(b, dc.fn());
        const rt_step_detail& x = dc.detail;
        CHECK(x.ticket == ticket && x.prev_ticket == prev_ticket);
        CHECK(x.submit_ns <= x.start_ns && x.start_ns <= x.exec_end_ns);
        CHECK(x.exec_end_ns <= x.done_ns && x.done_ns <= x.collect_ns);
        CHECK(x.exec_end_ns - x.start_ns == b.result.encode_ns);  // v3 encode_ns is executor wall time
        CHECK(x.receipt_ns <= x.done_ns - x.exec_end_ns);
        // Packet SV-7, ONE_MIND.md §8.4.9. digest_check_ns is the content-digest
        // check cost of a deterministic step, and it is inside the executor window.
        CHECK(x.digest_check_ns <= x.exec_end_ns - x.start_ns);
        if (prev_ticket == 0) {
            CHECK(x.gap_ns == 0 && x.prev_callback_ns == 0);
        } else {
            CHECK(x.gap_ns == x.start_ns - prev_done);  // idle time of the execution thread
            CHECK(x.prev_callback_ns <= x.gap_ns);
        }
        CHECK(x.failure.status == RT_OK && x.failure.message[0] == '\0');
        CHECK(x.seq_count == 2 && x.failed_seqs == 0 && x.tokens_out == 2 && x.queue_depth == 0);
        sum.steps += 1;
        sum.tokens_out += x.tokens_out;
        sum.exec_ns += x.exec_end_ns - x.start_ns;
        sum.receipt_ns += x.receipt_ns;
        sum.gap_ns += x.gap_ns;
        sum.queue_wait_ns += x.start_ns - x.submit_ns;
        sum.submit_cost_ns += x.submit_cost_ns;
        sum.digest_check_ns += x.digest_check_ns;
        sum.collect_wait_ns += x.collect_ns - x.done_ns;
        prev_ticket = ticket;
        prev_done = x.done_ns;
        d.advance(b, seqs);
    }
    rt_engine_timing tm{};
    rt_error err{};
    CHECK(rt_engine_timing_get(d.engine(), &tm, &err) == RT_OK);
    CHECK(tm.steps == kSteps + 1 && tm.steps_failed == 0);
    CHECK(tm.tokens_out == sum.tokens_out && tm.tokens_out == 2 * (kSteps + 1));
    CHECK(tm.exec_ns == sum.exec_ns && tm.receipt_ns == sum.receipt_ns && tm.gap_ns == sum.gap_ns);
    CHECK(tm.queue_wait_ns == sum.queue_wait_ns && tm.submit_cost_ns == sum.submit_cost_ns);
    CHECK(tm.digest_check_ns == sum.digest_check_ns);
    CHECK(tm.collect_wait_ns == sum.collect_wait_ns);
    CHECK(tm.first_submit_ns > 0 && tm.now_ns >= prev_done);
    // Everything the execution thread did or waited for is accounted for:
    // from the first start to the last done there is only executing, gaps,
    // and the short locked sections around each step.
    CHECK(tm.exec_ns + tm.gap_ns <= tm.now_ns);
    CHECK((rt_abi_extensions() & (RT_EXT_STEP_DETAIL | RT_EXT_ENGINE_TIMING | RT_EXT_FAULT)) ==
          (RT_EXT_STEP_DETAIL | RT_EXT_ENGINE_TIMING | RT_EXT_FAULT));
}

// Timings differ run to run; receipts and tokens must not (G-DET), and
// collecting with or without the detail must give the same result.
RT_TEST(timeline_does_not_touch_receipts) {
    const Model model = model_set()[2];
    std::vector<std::vector<uint8_t>> receipts[2];
    std::vector<uint32_t> tokens[2];
    for (int run = 0; run < 2; ++run) {
        Driver d(model, 4, 128, 16);
        std::vector<Seq> seqs = {greedy_seq(5, 10, model.vocab)};
        DetailCollect dc;
        StepBuf b;
        for (uint32_t i = 0; i < 12; ++i) {
            d.build(b, seqs, 200 + i, 0);
            if (run == 0) {
                d.run(b, dc.fn());
            } else {
                d.run(b, [](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
                    return rt_collect(e, t, out, err);
                });
            }
            receipts[run].emplace_back(b.result.receipt_sha256, b.result.receipt_sha256 + 32);
            d.advance(b, seqs);
        }
        tokens[run] = seqs[0].emitted;
    }
    CHECK(receipts[0] == receipts[1]);
    CHECK(tokens[0] == tokens[1] && tokens[0].size() == 12);
}

#ifndef RT_HAVE_MLX_EXECUTOR
// The source silently stored float32 when bf16 was requested on a build with
// no bf16 backend.
RT_TEST(bf16_without_a_backend_is_refused_not_downgraded) {
    CHECK_FAILS(rt::PagePool(4, 0, 16, true), RT_UNSUPPORTED);
    CHECK_FAILS(rt::SnapshotStore(4, 16, true), RT_UNSUPPORTED);
    rt::PagePool ok(4, 0, 16, false);
    CHECK(!ok.is_bf16() && ok.dtype() == RT_DTYPE_F32);
}
#endif

// pin() and unpin() keep their per-call count in the page slots (audit F12),
// so a call that is refused part-way must leave neither a pin nor a count
// behind. Each refusal below is followed by calls that would come out wrong
// if it had.
RT_TEST(pin_and_unpin_are_all_or_nothing) {
    rt::PagePool pool(4, 0, 16, false);
    const std::vector<rt_page_ref> pg = pool.alloc(3);
    const rt_page_ref a = pg[0], b = pg[1], c = pg[2];
    rt_page_ref stale = c;
    stale.generation += 1;

    // A page named twice is pinned twice.
    pool.pin({a, a, b});
    CHECK(pool.pinned_count() == 2);
    CHECK_FAILS(pool.free(&b, 1), RT_BUSY);
    pool.unpin({b});
    pool.free(&b, 1);
    pool.unpin({a});
    CHECK_FAILS(pool.free(&a, 1), RT_BUSY);  // one of the two pins is left
    pool.unpin({a});
    CHECK(pool.pinned_count() == 0);

    // Refused at the third ref: the first two were counted and must be forgotten.
    CHECK_FAILS(pool.pin({a, a, stale}), RT_STALE_REF);
    CHECK(pool.pinned_count() == 0);
    pool.pin({a});  // would add 3 if the count of the refused call had stayed
    pool.unpin({a});
    try {
        pool.unpin({a});
        CHECK(false);
    } catch (const rt::Failure& f) {
        CHECK(f.status == RT_INVALID_ARGUMENT);
        CHECK(std::string(f.what()) == "unpin: page " + std::to_string(a.index) + " has 0 pins, unpinning 1");
    }

    // Unpinning more than is pinned changes nothing, on any page of the call.
    pool.pin({a, c});
    try {
        pool.unpin({c, a, a});
        CHECK(false);
    } catch (const rt::Failure& f) {
        CHECK(std::string(f.what()) == "unpin: page " + std::to_string(a.index) + " has 1 pins, unpinning 2");
    }
    CHECK(pool.pinned_count() == 2);
    CHECK_FAILS(pool.unpin({c, stale}), RT_STALE_REF);
    CHECK(pool.pinned_count() == 2);
    pool.unpin({a, c});
    CHECK(pool.pinned_count() == 0);
    const rt_page_ref both[2] = {a, c};
    pool.free(both, 2);
    CHECK(pool.free_count() == 4);
}

int main() { return rt_test::run_all(); }

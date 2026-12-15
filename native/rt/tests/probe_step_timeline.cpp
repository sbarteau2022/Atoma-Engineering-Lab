// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Step timeline probe (ONE_MIND.md 3.4.1, move S1, engine-shell half).
// Runs a depth-1 decode loop through the C ABI and prints, per step, where
// the wall time went according to the engine's own clock:
//
//   exec      executor wall time
//   finish    exec_end -> done: receipt hashing plus unpin (engine shell)
//   receipt   the receipt-hashing share of finish
//   submit    time inside rt_submit: copy, validate, pin (engine shell)
//   digest_check_ns
//             Packet SV-7, ONE_MIND.md §8.4.9. Nanoseconds this deterministic
//             step spent recomputing page and snapshot content digests.
//             Fast mode reports 0: it does not check. The field is
//             rt_step_detail.digest_check_ns (and the running total
//             rt_engine_timing.digest_check_ns).
//   gap       previous done -> this start: the execution thread idle while the
//             caller wakes, collects, plans and submits (host turnaround)
//
// What this is: a measurement of the ENGINE SHELL's fixed cost per step and of
// this driver's turnaround, with the CPU oracle as executor. What it is not:
// model throughput. The oracle is a correctness reference, so `exec` here says
// nothing about a real model. The same probe pointed at the MLX executor on
// the Mac is the S1 measurement that PR-SCHED-1 waits for.
//
// With context > 0 the context pages are allocated but never written (zeros):
// the point is the size of the block table the shell must copy, validate, pin
// and hash at that context, not the attention result.
//
// The optional fourth argument is the completion mode (rt_abi.h). `inline`
// (the default) has the execution thread call back between steps, so the
// callback is part of the gap (`callback`, per step). `detached` has a second
// thread call back: `callback` is then 0 by construction, and what the
// callbacks cost is printed from the completion record instead
// (callback_mean, deliver_wait_mean). Reading the gap in both modes on the
// same machine is how the mode is chosen.
//
// Usage: probe_step_timeline <context_tokens> <page_tokens> <steps> [inline|detached]
#include "rt_step_driver.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

using namespace rt_drive;

uint64_t median(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
uint64_t p99(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (v.size() * 99) / 100)];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: %s <context_tokens> <page_tokens> <steps> [inline|detached]\n", argv[0]);
        return 2;
    }
    uint32_t mode = RT_COMPLETION_INLINE;
    if (argc == 5) {
        if (std::strcmp(argv[4], "detached") == 0) {
            mode = RT_COMPLETION_DETACHED;
        } else if (std::strcmp(argv[4], "inline") != 0) {
            std::fprintf(stderr, "probe_step_timeline: completion mode must be inline or detached (got %s)\n", argv[4]);
            return 2;
        }
    }
    const uint32_t context = uint32_t(std::strtoul(argv[1], nullptr, 10));
    const uint32_t page_tokens = uint32_t(std::strtoul(argv[2], nullptr, 10));
    const uint32_t steps = uint32_t(std::strtoul(argv[3], nullptr, 10));
    if (page_tokens == 0 || steps < 8) {
        std::fprintf(stderr, "probe_step_timeline: need page_tokens >= 1 and steps >= 8 (got page_tokens=%u, steps=%u)\n",
                     page_tokens, steps);
        return 2;
    }
    const Model model = model_set()[1];  // attention only: no recurrent snapshot to carry
    const uint32_t pages = (context + steps + 8) / page_tokens + 4;
    Driver d(model, page_tokens, pages, 1);
    {
        rt_error merr{};
        if (rt_engine_completion_set(d.engine(), mode, &merr) != RT_OK) die("rt_engine_completion_set", merr);
    }
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].context_len = context;  // pages for it are allocated by build(), contents zero
    seqs[0].next = prompt(0xC0FFEE, 1, model.vocab);
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    seqs[0].sample.temperature = 1.0f;
    seqs[0].sample.top_p = 1.0f;

    rt_step_detail detail{};
    const CollectFn collect = [&](rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
        return rt_collect_detail(e, t, out, &detail, err);
    };
    std::vector<uint64_t> exec, finish, receipt, submit, gap, cb;
    StepBuf b;
    for (uint32_t i = 0; i < steps; ++i) {
        d.build(b, seqs, 1 + i, 0);
        d.run(b, collect);
        if (detail.failure.status != RT_OK) die("step failed", detail.failure);
        if (i > 0) {  // the first step has no previous step to measure a gap from
            exec.push_back(detail.exec_end_ns - detail.start_ns);
            finish.push_back(detail.done_ns - detail.exec_end_ns);
            receipt.push_back(detail.receipt_ns);
            submit.push_back(detail.submit_cost_ns);
            gap.push_back(detail.gap_ns);
            cb.push_back(detail.prev_callback_ns);
        }
        d.advance(b, seqs);
    }
    rt_engine_timing tm{};
    rt_error err{};
    if (rt_engine_timing_get(d.engine(), &tm, &err) != RT_OK) die("rt_engine_timing_get", err);
    // The last callback has signalled the driver but may not have returned yet.
    rt_completion_stats cs{};
    for (int tries = 0; tries < 100000; ++tries) {
        if (rt_engine_completion_get(d.engine(), &cs, &err) != RT_OK) die("rt_engine_completion_get", err);
        if (cs.delivered == steps) break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if (cs.delivered != steps) {
        std::fprintf(stderr, "probe_step_timeline: callbacks delivered=%" PRIu64 ", expected %u\n", cs.delivered, steps);
        return 2;
    }
    const uint64_t shell = median(finish) + median(submit);
    std::printf("completion=%s context=%u page_tokens=%u block_table=%u steps=%zu  median_ns: exec=%" PRIu64 " finish=%" PRIu64
                " receipt=%" PRIu64 " submit=%" PRIu64 " gap=%" PRIu64 " callback=%" PRIu64
                "  p99_ns: finish=%" PRIu64 " submit=%" PRIu64 " gap=%" PRIu64 "  shell_per_step_ns=%" PRIu64
                "  completion_ns: callback_mean=%" PRIu64 " callback_max=%" PRIu64 " deliver_wait_mean=%" PRIu64
                "  totals: tokens=%" PRIu64 " exec_ns=%" PRIu64 " gap_ns=%" PRIu64 " receipt_ns=%" PRIu64
                " digest_check_ns=%" PRIu64 "\n",
                mode == RT_COMPLETION_DETACHED ? "detached" : "inline", context, page_tokens, uint32_t(b.bt.size()), exec.size(), median(exec), median(finish),
                median(receipt), median(submit), median(gap), median(cb), p99(finish), p99(submit), p99(gap),
                shell, cs.callback_ns / cs.delivered, cs.callback_max_ns, cs.delivery_wait_ns / cs.delivered,
                tm.tokens_out, tm.exec_ns, tm.gap_ns, tm.receipt_ns, tm.digest_check_ns);
    return 0;
}

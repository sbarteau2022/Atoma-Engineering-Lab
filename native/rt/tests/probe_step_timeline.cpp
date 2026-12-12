// Origin: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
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
// Usage: probe_step_timeline <context_tokens> <page_tokens> <steps>
#include "rt_step_driver.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>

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
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <context_tokens> <page_tokens> <steps>\n", argv[0]);
        return 2;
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
    const uint64_t shell = median(finish) + median(submit);
    std::printf("context=%u page_tokens=%u block_table=%u steps=%zu  median_ns: exec=%" PRIu64 " finish=%" PRIu64
                " receipt=%" PRIu64 " submit=%" PRIu64 " gap=%" PRIu64 " callback=%" PRIu64
                "  p99_ns: finish=%" PRIu64 " submit=%" PRIu64 " gap=%" PRIu64 "  shell_per_step_ns=%" PRIu64
                "  totals: tokens=%" PRIu64 " exec_ns=%" PRIu64 " gap_ns=%" PRIu64 " receipt_ns=%" PRIu64 "\n",
                context, page_tokens, uint32_t(b.bt.size()), exec.size(), median(exec), median(finish),
                median(receipt), median(submit), median(gap), median(cb), p99(finish), p99(submit), p99(gap),
                shell, tm.tokens_out, tm.exec_ns, tm.gap_ns, tm.receipt_ns);
    return 0;
}

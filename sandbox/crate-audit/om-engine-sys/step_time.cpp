// Provenance: written in this repository, 2026-12-24, for fixes ESY-1 and ESY-9 of the om-engine-sys crate audit.
//
// The time of a 4-sequence step on the reference executor: four sequences of model_set()[0] (attention and gated
// delta), 16-token prompts, 64 greedy decode steps, a new engine each round. Prints the processor time (user and
// system, all threads) and the wall time of one decode step in microseconds, each the median over the rounds, and the
// drawn tokens' sum, which must not differ between two builds that are compared. Built with the release flags of crates/om-engine-sys:
//
//   g++ -std=c++20 -O3 -ffunction-sections -fdata-sections -fPIC -pthread -Inative/rt -Inative/rt/tests \
//       step_time.cpp <the files ENGINE names in build.rs> -o step_time
//   step_time [ROUNDS] [check]     check: content checking on
#include "rt_step_driver.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sys/resource.h>

static double cpu_us() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return 1e6 * double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + double(u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    using namespace rt_drive;
    const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 100;
    const Model model = model_set()[0];
    std::vector<double> cpu, wall;
    uint64_t sum = 0, plan = 0;
    for (int r = 0; r < rounds; ++r) {
        Driver d(model, 16, 64, 16);
        rt_error err{};
        if (argc > 2 && rt_engine_set_content_check(d.engine(), 1, &err) != RT_OK) die("content check", err);
        std::vector<Seq> seqs(4);
        for (uint32_t i = 0; i < 4; ++i) {
            seqs[i].id = i + 1;
            seqs[i].next = prompt(100 + i, 16, model.vocab);
        }
        StepBuf b;
        double c0 = 0;
        std::chrono::steady_clock::time_point w0;
        for (int s = 0; s <= 64; ++s) {
            if (s == 1) { c0 = cpu_us(); w0 = std::chrono::steady_clock::now(); }
            d.build(b, seqs, ++plan, 0);
            d.run(b, rt_collect);
            d.advance(b, seqs);
        }
        cpu.push_back((cpu_us() - c0) / 64);
        wall.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - w0).count() / 64);
        for (const Seq& s : seqs) for (uint32_t t : s.emitted) sum += t;
    }
    std::printf("cpu_us=%.2f wall_us=%.2f rounds=%d tokens_sum=%llu\n", median(cpu), median(wall), rounds, (unsigned long long)sum);
}

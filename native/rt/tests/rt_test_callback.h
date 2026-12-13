// Origin: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// A completion callback a test can park, and can make break the callback
// contract by throwing. Shared by test_completion.cpp and test_fault.cpp.
#pragma once
#include "rt_abi.h"
#include "rt_step_driver.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace rt_cb {

struct Hook {
    rt_drive::Waiter w;          // every callback signals this, as the driver's own does
    std::mutex m;
    std::condition_variable cv;
    uint64_t park_on = 0;        // the callback of this ticket blocks until release()
    uint64_t throw_on = 0;       // the callback of this ticket throws after signalling
    bool parked = false;
    bool released = false;
    std::vector<uint64_t> order; // tickets in the order their callbacks were entered

    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            released = true;
        }
        cv.notify_all();
    }
    bool wait_parked() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(60), [&] { return parked; });
    }
    std::vector<uint64_t> entered() {
        std::lock_guard<std::mutex> lk(m);
        return order;
    }
};

inline void hooked(void* ctx, uint64_t ticket) {
    auto* h = static_cast<Hook*>(ctx);
    {
        std::unique_lock<std::mutex> lk(h->m);
        h->order.push_back(ticket);
        if (ticket == h->park_on) {
            h->parked = true;
            h->cv.notify_all();
            h->cv.wait(lk, [&] { return h->released; });
        }
    }
    rt_drive::on_complete(&h->w, ticket);
    if (ticket == h->throw_on) throw std::runtime_error("test callback broke its contract");
}

// Releases a parked callback when the test leaves its scope, so a failed
// CHECK cannot leave rt_engine_destroy waiting for it. Declare after the Driver.
struct ReleaseOnExit {
    Hook& h;
    ~ReleaseOnExit() { h.release(); }
};

// Polls `pred` until it holds; false after 60 s. For state that no callback
// announces (the point of several tests is that the callback is parked).
template <typename Pred>
bool eventually(Pred&& pred) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > until) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

inline bool has(const char* text, const char* needle) { return std::strstr(text, needle) != nullptr; }

inline rt_drive::Seq greedy_seq(uint64_t id, uint32_t len, uint32_t vocab) {
    rt_drive::Seq s;
    s.id = id;
    s.next = rt_drive::prompt(0xC0117 + id, len, vocab);
    s.sample.kind = RT_SAMPLE_GREEDY;
    s.sample.temperature = 1.0f;
    s.sample.top_p = 1.0f;
    return s;
}

inline rt_completion_stats completion(rt_engine* e) {
    rt_completion_stats c{};
    rt_error err{};
    if (rt_engine_completion_get(e, &c, &err) != RT_OK) rt_drive::die("rt_engine_completion_get", err);
    return c;
}

inline rt_engine_timing timing(rt_engine* e) {
    rt_engine_timing t{};
    rt_error err{};
    if (rt_engine_timing_get(e, &t, &err) != RT_OK) rt_drive::die("rt_engine_timing_get", err);
    return t;
}

}  // namespace rt_cb

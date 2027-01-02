// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_engine.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6). Refactored at intake: failures keep
// their text end to end, broken invariants latch a sticky fault, and every
// step carries a timeline (rt_step_detail). The v3 ABI is unchanged.
//
// rt_engine.cpp — C ABI implementation of the v3 runtime engine.
//
// Threading model
//  - One engine mutex (`mu`) guards every piece of mutable engine state:
//    the page pool and snapshot store bookkeeping, the ticket map, the queue,
//    the counters, the timing totals, the fault and the shutting_down flag.
//  - One worker thread pops tickets in FIFO order and runs the executor
//    WITHOUT holding the mutex. That is safe because every page and snapshot
//    the plan names is pinned for the duration (pinned slots cannot be freed,
//    copied, spilled or restored over), and what the worker writes of the
//    Ticket object without the mutex, no other thread reads until `done` is
//    set under it. Outside the mutex the worker looks at no slot it has not
//    pinned (rt_page_pool.h names the fields of a pinned slot that are its
//    own).
//    One read goes on after the unpin: a pass the MLX executor enqueued ahead
//    reads the pages and snapshots of the step it follows. No pin protects
//    it. A call that changes or frees a slot calls pools_will_change, and the
//    executor then lets no step take the pass, so what it read goes nowhere.
//  - The completion callback is never invoked while the mutex is held, so a
//    callback that (illegally) re-entered the engine, or a caller collecting
//    from another thread, cannot deadlock against it. Which thread invokes it
//    is the completion mode (rt_engine_completion_set): the worker itself,
//    between two steps (RT_COMPLETION_INLINE, the ABI v3 behaviour and the
//    default), or a second thread that the worker hands finished tickets to
//    (RT_COMPLETION_DETACHED), so that no callback can delay a step. The
//    second thread exists only while that mode is set.
//
// Failure rules (ONE_MIND.md R-rule "fail loud")
//  - No catch block drops a message. A failure inside a step is stored on the
//    ticket and returned by rt_collect_detail; rt_collect still reports the
//    status code as ABI v3 specifies.
//  - Messages follow rt::Diag: "<site>: <what is wrong> (<key>=<value>, ...)".
//  - A broken internal invariant is not survivable. The first one is latched
//    as the engine fault, every later rt_submit fails with it, and
//    rt_engine_fault_get returns it.
#include "rt_abi.h"
#include "rt_executor.h"
#include "rt_internal.h"
#ifdef RT_HAVE_MLX_EXECUTOR
#include "rt_mlx_copy.h"
#include "rt_mlx_model_executor.h"
#endif
#include "rt_page_pool.h"
#include "rt_plan_validator.h"
#include "rt_sha256.h"
#include "rt_snapshot_store.h"
#ifdef RT_TESTING
#include "rt_testing.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using rt::Diag;

// Packet ASYNC-1: the bytes one step left in a page or snapshot it may have
// written, copied by the worker at the end of the step (rt_engine_set_capture).
struct Captured {
    uint32_t kind = 0;  // RT_CAPTURE_PAGE / RT_CAPTURE_SNAPSHOT
    uint32_t index = 0;
    uint32_t generation = 0;
    std::vector<uint8_t> bytes;
    std::shared_ptr<const rt::StateUpdate> update;  // a snapshot's, when the store has one (packet STATE-ADD)
};

struct Ticket {
    rt::OwnedPlan plan;
    bool capture = false;                       // rt_engine_set_capture was on at submit
    std::vector<Captured> captured;             // filled by the worker when `capture`
    uint32_t relayed = 0;                       // RT_SEQ_RELAY tokens resolved for this step
    std::vector<rt_page_ref> pinned_pages;      // deduplicated block-table refs
    std::vector<rt_snapshot_ref> pinned_snaps;  // deduplicated non-zero snapshot refs
    rt::ExecOutput out;                         // one SeqOutput per plan sequence once done
    int32_t status = RT_OK;
    std::string failure;                        // why status != RT_OK; empty when RT_OK
    uint32_t failed_seqs = 0;
    bool done = false;  // guarded by rt_engine::mu
    uint64_t encode_ns = 0;  // executor wall time (ABI v3 name; == exec_end_ns - start_ns)
    std::array<uint8_t, 32> receipt{};
    // Step timeline (rt_step_detail), engine clock.
    uint64_t prev_ticket = 0;
    uint64_t submit_ns = 0;
    uint64_t start_ns = 0;
    uint64_t exec_end_ns = 0;
    uint64_t done_ns = 0;
    uint64_t gap_ns = 0;
    uint64_t prev_callback_ns = 0;
    uint64_t submit_cost_ns = 0;
    uint64_t receipt_ns = 0;
    uint64_t digest_check_ns = 0;  // Packet SV-7, ONE_MIND.md §8.4.9
    uint32_t tokens_out = 0;
    uint32_t queue_depth = 0;
};

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// ABI v2: one validator shared with the executor (rt_executor.h).
void validate_model_desc(const rt_model_desc& m) { rt::validate_model(m); }

void validate_pool_desc(const rt_pool_desc& p) {
    using rt::fail;
    if (!is_pow2(p.page_tokens))
        fail(RT_INVALID_ARGUMENT, Diag("pool.page_tokens: must be a power of two").kv("got", p.page_tokens));
    if (p.page_count == 0) fail(RT_INVALID_ARGUMENT, "pool.page_count: must be > 0 (got=0)");
    if (p.max_in_flight == 0 || p.max_in_flight > rt::kMaxInFlight)
        fail(RT_INVALID_ARGUMENT, Diag("pool.max_in_flight: out of range")
                                      .kv("got", p.max_in_flight)
                                      .kv("min", 1)
                                      .kv("max", rt::kMaxInFlight));
#ifdef RT_HAVE_MLX_EXECUTOR
    if (p.executor != RT_EXECUTOR_REFERENCE && p.executor != RT_EXECUTOR_MLX)
        fail(RT_INVALID_ARGUMENT, Diag("pool.executor: unknown executor")
                                      .kv("got", p.executor)
                                      .kv("known", "1=REFERENCE,2=MLX"));
#else
    if (p.executor == RT_EXECUTOR_MLX)
        fail(RT_UNSUPPORTED, "pool.executor: MLX executor not compiled into this engine (build with rt-mlx)");
    if (p.executor != RT_EXECUTOR_REFERENCE)
        fail(RT_INVALID_ARGUMENT, Diag("pool.executor: unknown executor")
                                      .kv("got", p.executor)
                                      .kv("known", "1=REFERENCE"));
#endif
}

// Owned copy of the model descriptor. The rt_model_desc `desc` points into
// `layers` and `manifest`, which outlive every user of `desc`.
struct ModelCopy {
    std::vector<rt_layer_desc> layers;
    std::vector<rt_injection> injections;
    std::string manifest;
    bool has_manifest = false;
    rt_tppe_desc tppe{};
    bool has_tppe = false;
    rt_model_desc desc{};

    explicit ModelCopy(const rt_model_desc& m)
        : layers(m.layers, m.layers + m.layer_count),
          injections(m.injections ? m.injections : nullptr,
                     m.injections ? m.injections + m.injection_count : nullptr),
          manifest(m.weights_manifest ? m.weights_manifest : ""),
          has_manifest(m.weights_manifest != nullptr),
          tppe(m.tppe ? *m.tppe : rt_tppe_desc{}),
          has_tppe(m.tppe != nullptr),
          desc(m) {
        desc.layers = layers.data();
        desc.weights_manifest = has_manifest ? manifest.c_str() : nullptr;
        desc.tppe = has_tppe ? &tppe : nullptr;
        desc.injections = injections.empty() ? nullptr : injections.data();
    }
    ModelCopy(const ModelCopy&) = delete;
    ModelCopy& operator=(const ModelCopy&) = delete;
};

// Builds the executor from already-validated descriptors (rt_engine_create
// validates first); the executor may still reject the model (RT_UNSUPPORTED).
// `weights` non-NULL selects the real-weight MLX executor, whose conventions
// and settings must be stated (rt_engine_create_mlx_conv has already checked
// executor == MLX and the conventions).
std::unique_ptr<rt::Executor> build_executor(const rt_model_desc& model, const rt_pool_desc& pool,
                                             const rt_weights_desc* weights, const rt_weight_conventions* conventions,
                                             const rt_mlx_settings* settings) {
#ifdef RT_HAVE_MLX_EXECUTOR
    if (weights && (!settings || !conventions))
        rt::fail(RT_INTERNAL, Diag("real weights reached the executor factory without what must be stated with them")
                                  .kv("settings", settings ? "stated" : "NULL")
                                  .kv("conventions", conventions ? "stated" : "NULL"));
    if (!weights && pool.executor == RT_EXECUTOR_MLX)
        rt::fail(RT_UNSUPPORTED, "pool.executor: RT_EXECUTOR_MLX needs real weights (rt_engine_create_mlx_conv); "
                                 "the weightless MLX executor was removed (DEL-1)");
    auto exec = weights ? rt::make_mlx_model_executor(model, *weights, *conventions, *settings, pool.page_tokens)
                        : rt::make_reference_executor(model, pool.page_tokens);
#else
    (void)settings;
    (void)conventions;
    if (weights) rt::fail(RT_UNSUPPORTED, "real-weight executor not compiled into this engine (build with rt-mlx)");
    auto exec = rt::make_reference_executor(model, pool.page_tokens);
#endif
    if (!exec) rt::fail(RT_INTERNAL, Diag("executor factory returned NULL").kv("executor", pool.executor));
    return exec;
}

// Text of the exception being handled. Call only inside a catch block.
std::string current_exception_text() noexcept {
    try {
        throw;
    } catch (const rt::Failure& e) {
        try {
            return std::string(rt::status_name(e.status)) + ": " + e.what();
        } catch (...) {
            return "RT failure (message lost: out of host memory)";
        }
    } catch (const std::bad_alloc&) {
        return "out of host memory";
    } catch (const std::exception& e) {
        try {
            return std::string("unexpected exception: ") + e.what();
        } catch (...) {
            return "unexpected exception (message lost: out of host memory)";
        }
    } catch (...) {
        return "non-standard exception (no message available)";
    }
}

int32_t current_exception_status() noexcept {
    try {
        throw;
    } catch (const rt::Failure& e) {
        return e.status;
    } catch (...) {
        return RT_INTERNAL;
    }
}

}  // namespace

struct rt_engine {
    using Clock = std::chrono::steady_clock;

    // Declared first so `model.desc` stays valid for the executor's lifetime.
    ModelCopy model;
    rt_pool_desc pool_desc;
    rt::ModelShape shape;
    rt::KvLayout layout;
    std::unique_ptr<rt::Executor> executor;
    rt::PagePool pages;
    rt::SnapshotStore snapshots;
    rt_complete_fn on_complete;
    void* ctx;
    const Clock::time_point epoch = Clock::now();  // zero of every *_ns stamp

    mutable std::mutex mu;
#ifdef RT_TESTING
    uint64_t testing_pool_changes = 0;  // guarded by mu; rt_testing_pool_changes reads it
#endif
    std::condition_variable cv;
    std::deque<uint64_t> queue;
    std::unordered_map<uint64_t, Ticket> tickets;  // node-based: refs survive rehash
    uint64_t next_ticket = 1;
    // in_flight counts a ticket from a successful rt_submit until it is
    // collected. Completed-but-uncollected tickets keep their slot, so the
    // caller cannot outrun its own collection by more than max_in_flight.
    uint32_t in_flight = 0;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t rejected = 0;
    bool shutting_down = false;
    bool overlap = false;  // rt_engine_set_overlap
    uint32_t step_program = RT_STEP_PROGRAM_OFF;  // rt_engine_set_step_program
    uint32_t math = RT_MATH_LIBRARY;              // rt_engine_set_math
    uint32_t gdn_verify = RT_GDN_VERIFY_KEEP;     // rt_engine_set_gdn_verify (packet GDN-REPLAY)
    bool capture = false;  // rt_engine_set_capture (packet ASYNC-1)
    bool tops = false;                       // rt_engine_set_tops (packet DRAFT-M1)
    uint64_t tops_ticket = 0;                // the ticket collected last
    std::vector<rt::SeqOutput> tops_of;      // its sequences: ids and odds only
    // Collected tickets' captures, kept until rt_capture_release.
    std::unordered_map<uint64_t, std::vector<Captured>> captures;
    // Worker-only: the outputs of the step the worker ran last, by seq_id. A
    // relayed token comes from here and nowhere else (packet ASYNC-1).
    std::unordered_map<uint64_t, rt::RelaySource> relay_src;
    rt_engine_timing timing{};  // running totals; now_ns filled on read
    std::string fault;          // first broken invariant; empty on a healthy engine

    // Completion delivery. All guarded by `mu` except the two thread objects,
    // which rt_engine_completion_set serialises with `mode_mu`.
    struct Owed {
        uint64_t ticket;
        uint64_t done_ns;
    };
    uint32_t completion_mode = RT_COMPLETION_INLINE;
    std::condition_variable ccv;
    std::deque<Owed> owed;         // DETACHED: finished tickets awaiting their callback, in order
    bool completer_stop = false;
    bool completer_busy = false;   // the completer holds a popped ticket whose callback has not been booked
    std::condition_variable idle_cv;  // the completer became idle (see worker_loop, hand-over fallback)
    rt_completion_stats cstats{};  // mode filled on read
    std::mutex mode_mu;
#ifdef RT_TESTING
    bool testing_fail_handover = false;  // rt_testing_fail_handover: the next hand-over cannot allocate
    bool testing_hold_completer = false; // rt_testing_hold_completer: the completer takes nothing from `owed`
#endif

    std::thread worker;     // started last, joined by rt_engine_destroy
    std::thread completer;  // runs only in RT_COMPLETION_DETACHED

    rt_engine(const rt_model_desc& m, const rt_pool_desc& p, rt_complete_fn cb, void* c,
              const rt_weights_desc* weights = nullptr, const rt_weight_conventions* conventions = nullptr,
              const rt_mlx_settings* settings = nullptr)
        : model(m),
          pool_desc(p),
          shape(),
          layout(),
          executor(build_executor(model.desc, pool_desc, weights, conventions, settings)),
          pages(p.page_count, p.host_page_count, executor->page_floats(), weights != nullptr),
          // Snapshots are float32 for every executor: the recurrent state is computed in float32 and
          // rt_model_desc.recurrent_state_bytes counts four bytes an element. K/V pages are bfloat16
          // with real weights.
          snapshots(p.snapshot_count, executor->snapshot_floats(), false),
          on_complete(cb),
          ctx(c) {
        shape = rt::model_shape(model.desc);
        layout = rt::kv_layout(model.desc, p.page_tokens);
        // ABI v4: the math the engine is created with (rt_mlx_settings.math). Under RT_MATH_FIXED the pools are
        // opaque storage sized for FX words (packet FX-5a), and the layout check counts those.
        if (settings) math = settings->math;
        if (layout.page_elements(math) != executor->page_floats())
            rt::fail(RT_INTERNAL, Diag("engine: executor page size disagrees with the KV layout")
                                      .kv("math", math)
                                      .kv("executor_page_floats", executor->page_floats())
                                      .kv("layout_page_elements", layout.page_elements(math)));
        const auto key = rt::ContentKey::from_os();  // this engine's own, in memory only (packet SV-7b)
        pages.set_content_key(key);
        snapshots.set_content_key(key);
        worker = std::thread([this] { worker_loop(); });
    }

    ~rt_engine() {
        // rt_engine_destroy joins first; this is a backstop for any path that
        // deletes an engine whose threads are still running.
        stop_threads();
    }

    uint64_t now_ns() const noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - epoch).count());
    }

    // Latches the first broken invariant. Caller holds `mu`. A later fault does
    // not replace the first (the first one is the cause the caller must see),
    // but its text is not dropped either: it goes to stderr, as the failures
    // nobody collected do at rt_engine_destroy.
    static void note_later_fault(const char* what) noexcept {
        std::fprintf(stderr, "rt_engine: a later fault was not latched; the first fault stands: %s\n", what);
    }
    void set_fault_locked(const std::string& what) noexcept {
        if (!fault.empty()) {
            note_later_fault(what.c_str());
            return;
        }
        try {
            fault = what;
        } catch (...) {
            // The latch itself must not be lost to an allocation failure.
            try {
                fault.assign("engine fault (text lost: out of host memory)");
            } catch (...) {
            }
        }
    }
    // For a literal: building a std::string from it at the call site would
    // allocate outside this function's protection, in the very handlers that
    // run because an allocation failed.
    void set_fault_locked(const char* what) noexcept {
        if (!fault.empty()) {
            note_later_fault(what);
            return;
        }
        try {
            fault.assign(what);
        } catch (...) {
            try {
                fault.assign("engine fault (text lost: out of host memory)");
            } catch (...) {
            }
        }
    }

    // The worker drains the queue and exits; only then is the completer told
    // to stop, so it delivers every callback the worker handed it first.
    void stop_threads() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            shutting_down = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        stop_completer();
    }

    void stop_completer() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            completer_stop = true;
        }
        ccv.notify_all();
        if (completer.joinable()) completer.join();
    }

    // Calls rt_complete_fn for one finished ticket and returns the engine-clock
    // stamps around it. Never called with `mu` held. The callback is C and must
    // not throw; one that does has broken the ABI contract, and the engine
    // neither unwinds through its own threads nor drops what was thrown.
    struct CallbackTime {
        uint64_t entry_ns;
        uint64_t took_ns;
    };
    CallbackTime invoke_callback(uint64_t id) noexcept {
        const uint64_t entry = now_ns();
        try {
            on_complete(ctx, id);
        } catch (...) {
            std::string text;
            try {
                text = Diag("completion: rt_complete_fn threw; the callback must not throw")
                           .kv("ticket", id)
                           .kv("cause", current_exception_text())
                           .str();
            } catch (...) {
            }
            std::lock_guard<std::mutex> lk(mu);
            if (text.empty()) {
                set_fault_locked("completion: rt_complete_fn threw");
            } else {
                set_fault_locked(text);
            }
        }
        return CallbackTime{entry, now_ns() - entry};
    }

    // Books one returned callback. Caller holds `mu`.
    void record_callback_locked(uint64_t id, uint64_t done_ns, CallbackTime c) noexcept {
        timing.callback_ns += c.took_ns;
        cstats.callback_ns += c.took_ns;
        cstats.callback_max_ns = std::max(cstats.callback_max_ns, c.took_ns);
        cstats.last_ticket = id;
        cstats.last_callback_ns = c.took_ns;
        cstats.delivery_wait_ns += c.entry_ns - done_ns;
        ++cstats.delivered;
        --cstats.pending;
    }

    void completer_loop() noexcept {
        for (;;) {
            Owed o{};
            {
                std::unique_lock<std::mutex> lk(mu);
                ccv.wait(lk, [this] {
#ifdef RT_TESTING
                    if (testing_hold_completer && !completer_stop) return false;
#endif
                    return !owed.empty() || completer_stop;
                });
                if (owed.empty()) return;  // stopping and every owed callback delivered
                o = owed.front();
                owed.pop_front();
                completer_busy = true;
            }
            const CallbackTime c = invoke_callback(o.ticket);
            {
                std::lock_guard<std::mutex> lk(mu);
                record_callback_locked(o.ticket, o.done_ns, c);
                completer_busy = false;
            }
            idle_cv.notify_all();
        }
    }

    void worker_loop() noexcept {
        uint64_t prev_id = 0;       // last ticket this worker ran
        uint64_t prev_done_ns = 0;  // its done_ns
        uint64_t prev_cb_ns = 0;    // time this thread spent in its completion callback
        bool cb_ran = false;        // an inline callback returned and is not booked yet
        CallbackTime cb{};
        for (;;) {
            uint64_t id = 0;
            Ticket* t = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (cb_ran) {
                    record_callback_locked(prev_id, prev_done_ns, cb);
                    cb_ran = false;
                }
                cv.wait(lk, [this] { return !queue.empty() || shutting_down; });
                if (queue.empty()) return;  // shutting down and fully drained
                id = queue.front();
                queue.pop_front();
                auto it = tickets.find(id);
                if (it == tickets.end()) {
                    // Queued tickets are erased only by rt_collect after `done`.
                    // Reaching here means the ticket map was corrupted; its
                    // in-flight slot can no longer be released.
                    set_fault_locked(Diag("worker: queued ticket is missing from the ticket map")
                                         .kv("ticket", id)
                                         .kv("in_flight", in_flight)
                                         .str());
                    prev_cb_ns = 0;
                    continue;
                }
                t = &it->second;
                t->start_ns = now_ns();
                t->prev_ticket = prev_id;
                if (prev_id != 0) {
                    t->gap_ns = t->start_ns - prev_done_ns;
                    t->prev_callback_ns = prev_cb_ns;
                    timing.gap_ns += t->gap_ns;
                }
                timing.queue_wait_ns += t->start_ns - t->submit_ns;
            }

            // --- Unlocked: only this thread touches *t until done is set. ---
            run_ticket(id, *t);
            bool hand_over = false;  // the completion thread delivers this ticket's callback
            bool handover_failed = false;  // DETACHED, but the hand-over could not allocate

            {
                std::lock_guard<std::mutex> lk(mu);
                // Unpin pages and snapshots independently so a failure
                // in one never leaves the others pinned. An unpin can only fail
                // if a pin this plan holds was lost: that is a broken invariant.
                unpin_locked(id, *t, "pages", [&] { pages.unpin(t->pinned_pages); });
                unpin_locked(id, *t, "snapshots", [&] { snapshots.unpin(t->pinned_snaps); });
                t->pinned_pages.clear();
                t->pinned_snaps.clear();
                t->done_ns = now_ns();
                t->done = true;
                ++completed;
                ++timing.steps;
                if (t->status != RT_OK) ++timing.steps_failed;
                timing.tokens_out += t->tokens_out;
                timing.exec_ns += t->exec_end_ns - t->start_ns;
                timing.gpu_ns += t->out.gpu_ns;
                timing.receipt_ns += t->receipt_ns;
                timing.digest_check_ns += t->digest_check_ns;
                prev_id = id;
                prev_done_ns = t->done_ns;
                if (on_complete) {
                    ++cstats.pending;
                    cstats.pending_max = std::max(cstats.pending_max, cstats.pending);
                    if (completion_mode == RT_COMPLETION_DETACHED) {
                        try {
#ifdef RT_TESTING
                            if (testing_fail_handover) {
                                testing_fail_handover = false;
                                throw std::bad_alloc();
                            }
#endif
                            owed.push_back(Owed{id, prev_done_ns});
                            hand_over = true;
                        } catch (...) {
                            // Out of host memory for the hand-over. The callback is
                            // still owed, so this thread delivers it below, and the
                            // engine is faulted: the mode's promise no longer holds.
                            handover_failed = true;
                            set_fault_locked("worker: could not queue the completion callback for the "
                                             "completion thread; delivered on the execution thread "
                                             "(cause=out of host memory)");
                        }
                    }
                }
            }
            // `t` may be collected and erased from here on: do not touch it.
            // Never invoke the callback while holding the mutex.
            prev_cb_ns = 0;
            if (hand_over) {
                ccv.notify_one();
            } else if (on_complete) {
                if (handover_failed) {
                    // Callbacks stay one at a time and in step order: the
                    // completion thread delivers what it was already handed
                    // before this thread delivers this one.
                    std::unique_lock<std::mutex> lk(mu);
                    idle_cv.wait(lk, [this] { return owed.empty() && !completer_busy; });
                }
                cb = invoke_callback(id);
                prev_cb_ns = cb.took_ns;
                cb_ran = true;
            }
        }
    }

    // Caller holds `mu`.
    template <typename Fn>
    void unpin_locked(uint64_t id, Ticket& t, const char* what, Fn&& fn) noexcept {
        try {
            fn();
        } catch (...) {
            std::string text;
            try {
                text = Diag("worker: unpin failed after the step; pins may be leaked")
                           .kv("ticket", id)
                           .kv("pool", what)
                           .kv("cause", current_exception_text())
                           .str();
            } catch (...) {
            }
            if (text.empty()) {
                set_fault_locked("worker: unpin failed after the step");
            } else {
                set_fault_locked(text);
            }
            if (t.status == RT_OK) {
                // The step says what went wrong in it, not what went wrong first
                // in the engine: an earlier fault may already be latched.
                t.status = RT_INTERNAL;
                try {
                    // If even its own text could not be built, the step gets a fixed
                    // literal for its own cause, never an earlier fault's text.
                    if (text.empty()) {
                        t.failure.assign("worker: unpin failed after the step");
                    } else {
                        t.failure = text;
                    }
                } catch (...) {
                    t.failure.clear();  // collect reports a lost message, never success
                }
            }
        }
    }

    // "ticket 12 plan 99" — the identity every step failure starts with.
    static std::string step_name(uint64_t id, const Ticket& t) {
        return "ticket " + std::to_string(id) + " plan " + std::to_string(t.plan.plan_id);
    }

    // Packet ASYNC-1. Writes each relayed token into the step's own copy of
    // the plan and clears its flag; a relay that cannot be resolved is named
    // in `unresolved` (index -> reason) and its placeholder stays. Worker only.
    void resolve_relays(uint64_t id, Ticket& t, std::vector<std::pair<size_t, std::string>>& unresolved) {
        for (size_t i = 0; i < t.plan.seqs.size(); ++i) {
            rt_seq_plan& s = t.plan.seqs[i];
            if ((s.flags & RT_SEQ_RELAY) == 0) continue;
            s.flags &= ~RT_SEQ_RELAY;
            ++t.relayed;
            const auto it = relay_src.find(s.seq_id);
            std::string why;
            if (it == relay_src.end()) {
                why = Diag("relay: the step run before this one has no output for the sequence")
                          .kv("ticket", id)
                          .kv("seq_id", s.seq_id)
                          .str();
            } else if (it->second.status != RT_OK || !it->second.has_token) {
                why = Diag("relay: the sequence failed in the step run before this one")
                          .kv("ticket", id)
                          .kv("seq_id", s.seq_id)
                          .kv("source_plan_id", it->second.plan_id)
                          .kv("source_status", rt::status_name(it->second.status))
                          .str();
            } else if (it->second.next_pos != s.context_len) {
                why = Diag("relay: the step run before this one ended the sequence at another position")
                          .kv("ticket", id)
                          .kv("seq_id", s.seq_id)
                          .kv("source_plan_id", it->second.plan_id)
                          .kv("source_next_pos", it->second.next_pos)
                          .kv("context_len", s.context_len)
                          .str();
            } else {
                t.plan.tokens[t.plan.cu_seqlens[i]] = it->second.token;
                continue;
            }
            unresolved.emplace_back(i, std::move(why));
        }
    }

    // Packet ASYNC-1. The outputs of the step just run become the only relay
    // source. Worker only.
    void keep_relay_source(const Ticket& t) {
        relay_src.clear();
        for (size_t i = 0; i < t.plan.seqs.size() && i < t.out.seqs.size(); ++i) {
            relay_src[t.plan.seqs[i].seq_id] = rt::relay_source(t.plan.plan_id, t.plan.seqs[i], t.out.seqs[i]);
        }
    }

    // Packet ASYNC-1. Copies every page each sequence may have written and
    // every snapshot_out, under the mutex (the pools' bookkeeping is shared).
    // Worker only, before the step's pins are released.
    void capture_step(Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        const uint32_t pt = pool_desc.page_tokens;
        const uint64_t page_bytes = executor->page_floats() * (pages.is_bf16() ? 2u : 4u);
        const uint64_t snap_bytes = executor->snapshot_floats() * (snapshots.is_bf16() ? 2u : 4u);
        for (const rt_seq_plan& s : t.plan.seqs) {
            const uint64_t end = uint64_t(s.context_len) + s.query_len + s.draft_count;
            const uint64_t first = s.context_len / pt;
            const uint64_t last = (end + pt - 1) / pt;
            for (uint64_t b = first; b < last && b < s.block_count; ++b) {
                const rt_page_ref p = t.plan.block_table[s.block_offset + b];
                bool seen = false;
                for (const Captured& c : t.captured)
                    if (c.kind == RT_CAPTURE_PAGE && c.index == p.index && c.generation == p.generation) seen = true;
                if (seen) continue;
                Captured c;
                c.kind = RT_CAPTURE_PAGE;
                c.index = p.index;
                c.generation = p.generation;
                c.bytes.resize(page_bytes);
                pages.read_raw(p, c.bytes.data(), page_bytes);
                t.captured.push_back(std::move(c));
            }
            if (s.snapshot_out.generation != 0) {
                Captured c;
                c.kind = RT_CAPTURE_SNAPSHOT;
                c.index = s.snapshot_out.index;
                c.generation = s.snapshot_out.generation;
                c.bytes.resize(snap_bytes);
                snapshots.read_raw(s.snapshot_out, c.bytes.data(), snap_bytes);
                c.update = snapshots.update(s.snapshot_out);
                t.captured.push_back(std::move(c));
            }
        }
    }

    void run_ticket(uint64_t id, Ticket& t) noexcept {
        bool threw = true;  // cleared once execute() and its shape check pass
        std::vector<std::pair<size_t, std::string>> unresolved;
        try {
            resolve_relays(id, t, unresolved);
        } catch (...) {
            // Only allocation can throw here; the step cannot say which relay
            // it could not resolve, so it fails as a whole below.
            t.status = RT_INTERNAL;
            try {
                t.failure = step_name(id, t) + ": relay resolution failed: " + current_exception_text();
            } catch (...) {
                t.failure.clear();
            }
        }
        // Packet SV-7, ONE_MIND.md §8.4.9. Check only in deterministic mode,
        // and only when content checking was turned on before the first
        // submit (rt_engine_set_content_check). The flag is thread-local, so
        // a fast step and every other thread leave it off.
        const bool check = pages.content_check() && t.plan.mode == RT_MODE_DETERMINISTIC;
        rt::digest_check_enabled() = check;
        rt::digest_check_ns() = 0;
        try {
            if (t.status != RT_OK) rt::fail(t.status, t.failure);
            executor->execute(t.plan, pages, snapshots, t.out);
            if (t.out.seqs.size() != t.plan.seqs.size())
                rt::fail(RT_INTERNAL, Diag("executor returned the wrong number of sequences")
                                          .kv("got", t.out.seqs.size())
                                          .kv("plan_seq_count", t.plan.seqs.size()));
            threw = false;
            // Packet ASYNC-1: a relay that could not be resolved ran on the
            // placeholder; its output is discarded and the sequence fails.
            for (auto& u : unresolved) {
                rt::SeqOutput& o = t.out.seqs[u.first];
                o.status = RT_INVALID_ARGUMENT;
                o.tokens.clear();
                o.accepted_drafts = 0;
                o.logits.clear();
                o.top_ids.clear();
                o.error = std::move(u.second);
            }
            // An executor may reject individual sequences (e.g. draft_count > 0
            // -> RT_UNSUPPORTED) without throwing. The plan status is then the
            // first failing sequence's status in plan order; other sequences
            // keep their outputs.
            for (size_t i = 0; i < t.out.seqs.size(); ++i) {
                const rt::SeqOutput& s = t.out.seqs[i];
                t.tokens_out += uint32_t(s.tokens.size());
                if (s.status == RT_OK) continue;
                if (t.failed_seqs++ == 0) {
                    t.status = s.status;
                    t.failure = step_name(id, t) + " seq[" + std::to_string(i) + "] seq_id=" +
                                std::to_string(s.seq_id) + ": " +
                                (s.error.empty() ? std::string(rt::status_name(s.status)) +
                                                       " (executor gave no reason)"
                                                 : s.error);
                }
            }
        } catch (...) {
            t.status = current_exception_status();
            const std::string cause = current_exception_text();
            try {
                t.failure = step_name(id, t) + ": executor failed: " + cause;
            } catch (...) {
                t.failure.clear();  // reported below as a lost message, never as success
            }
        }
        t.exec_end_ns = now_ns();
        t.encode_ns = t.exec_end_ns - t.start_ns;
        t.digest_check_ns = rt::digest_check_ns();
        rt::digest_check_enabled() = false;
        rt::digest_check_ns() = 0;
        // In-place writes (data(), host_row) do not pass through write_*.
        // Record the digest of every slot this step opened, in both modes,
        // so a later deterministic read checks the bytes that were written.
        // With content checking off this computes nothing (the pools mark
        // the digests absent). A step opens only slots it pinned, and the
        // pins are still held: no other thread touches those records, so the
        // hashing runs without the mutex, and the unpin publishes the result.
        try {
            pages.commit_open_digests(t.pinned_pages);
            snapshots.commit_open_digests(t.pinned_snaps);
            // Packet RES: under the mutex, since it writes slots this step does not pin.
            std::lock_guard<std::mutex> lk(mu);
            snapshots.settle_unpinned();
        } catch (...) {
            if (t.status == RT_OK) {
                t.status = current_exception_status();
                try {
                    t.failure = step_name(id, t) + ": content digest record failed: " + current_exception_text();
                } catch (...) {
                    t.failure.clear();
                }
            }
        }

        if (threw) {
            // A plan whose execution threw reports one empty result per
            // sequence carrying the plan status, so collect and the receipt
            // see the same shape (partial executor output is discarded).
            t.tokens_out = 0;
            t.failed_seqs = uint32_t(t.plan.seqs.size());
            try {
                const uint64_t gpu = t.out.gpu_ns;
                t.out = rt::ExecOutput{};
                t.out.gpu_ns = gpu;
                t.out.seqs.resize(t.plan.seqs.size());
                for (size_t i = 0; i < t.plan.seqs.size(); ++i) {
                    t.out.seqs[i].seq_id = t.plan.seqs[i].seq_id;
                    t.out.seqs[i].status = t.status;
                }
            } catch (...) {
                t.out.seqs.clear();
                try {
                    t.failure += "; per-sequence results dropped: out of host memory";
                } catch (...) {
                }
            }
        }

        try {
            keep_relay_source(t);
        } catch (...) {
            // Out of host memory: no later step can relay from this one, and
            // a relay that tries is refused with the reason "no output".
            relay_src.clear();
        }
        if (t.capture) {
            try {
                capture_step(t);
            } catch (...) {
                t.captured.clear();
                if (t.status == RT_OK) {
                    t.status = current_exception_status();
                    try {
                        t.failure = step_name(id, t) + ": step capture failed: " + current_exception_text();
                    } catch (...) {
                        t.failure.clear();
                    }
                }
            }
        }

        const uint64_t receipt_start = now_ns();
        try {
            t.receipt = compute_receipt(t);
        } catch (...) {
            t.receipt.fill(0);
            if (t.status == RT_OK) {
                t.status = RT_INTERNAL;
                try {
                    t.failure = step_name(id, t) + ": receipt hashing failed, receipt is all zero: " +
                                current_exception_text();
                } catch (...) {
                    t.failure.clear();
                }
            }
        }
        t.receipt_ns = now_ns() - receipt_start;
    }

    // Receipt layout (all little-endian):
    //   "rt-receipt-v1" (13 bytes), u32 RT_ABI_VERSION, weights_sha256[32],
    //   canonical_bytes(plan), u32 ticket status, then per output sequence in
    //   plan order: u64 seq_id, u32 status, u64 token count, u32 per token.
    // Input page/snapshot generations are part of canonical_bytes(plan).
    // Timings and failure text are NOT part of the receipt: two runs of the
    // same plan on the same inputs give the same receipt (G-DET).
    std::array<uint8_t, 32> compute_receipt(const Ticket& t) const {
        rt::Sha256 h;
        static const char kTag[] = "rt-receipt-v1";
        h.update(kTag, sizeof(kTag) - 1);
        h.update_u32(RT_ABI_VERSION);
        h.update(model.desc.weights_sha256, sizeof(model.desc.weights_sha256));
        const std::vector<uint8_t> plan_bytes = rt::canonical_bytes(t.plan);
        h.update(plan_bytes.data(), plan_bytes.size());
        h.update_u32(uint32_t(t.status));
        for (const rt::SeqOutput& s : t.out.seqs) {
            h.update_u64(s.seq_id);
            h.update_u32(uint32_t(s.status));
            h.update_u64(uint64_t(s.tokens.size()));
            for (uint32_t tok : s.tokens) h.update_u32(tok);
        }
        return h.finish();
    }
};

namespace {

// Runs `fn`, converts every exception to an RT_* status and writes
// "<site>: <message>" to `err`. `site` is the ABI function name.
template <typename Fn>
int32_t guarded(rt_error* err, const char* site, Fn&& fn) noexcept {
    try {
        fn();
        rt::clear_error(err);
        return RT_OK;
    } catch (...) {
        const int32_t status = current_exception_status();
        std::string text;
        try {
            // An rt::Failure already says what is wrong; other exceptions get
            // their kind spelled out by current_exception_text().
            try {
                throw;
            } catch (const rt::Failure& e) {
                text = std::string(site) + ": " + e.what();
            } catch (...) {
                text = std::string(site) + ": " + current_exception_text();
            }
        } catch (...) {
            rt::write_error(err, status, site);
            return status;
        }
        rt::write_error(err, status, text.c_str());
        return status;
    }
}

int32_t null_arg(rt_error* err, const char* site, const char* arg) noexcept {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s: %s is NULL", site, arg);
    rt::write_error(err, RT_INVALID_ARGUMENT, buf);
    return RT_INVALID_ARGUMENT;
}

template <typename Ref>
void sort_unique(std::vector<Ref>& v) {
    auto key = [](const Ref& r) { return (uint64_t(r.index) << 32) | r.generation; };
    // A decode loop's block table is usually ascending already; then there is
    // nothing to sort and nothing to drop (audit F12).
    if (std::adjacent_find(v.begin(), v.end(),
                           [&](const Ref& a, const Ref& b) { return key(a) >= key(b); }) == v.end())
        return;
    std::sort(v.begin(), v.end(), [&](const Ref& a, const Ref& b) { return key(a) < key(b); });
    v.erase(std::unique(v.begin(), v.end(),
                        [&](const Ref& a, const Ref& b) { return key(a) == key(b); }),
            v.end());
}

}  // namespace

struct rt_state_lease {
    std::shared_ptr<const rt::StateUpdate> update;  // not null: the lease is of an update, one part
#ifdef RT_HAVE_MLX_EXECUTOR
    std::shared_ptr<const rt::HeldState> state;
    std::vector<std::vector<float>> widened;  // the parts not lying in the row's own form
#endif
};

namespace {

// A lease of `update` in *out, which stays NULL when there is none.
void give_update(std::shared_ptr<const rt::StateUpdate> update, rt_state_lease** out, uint32_t* parts) {
    if (!update) return;
    auto lease = std::make_unique<rt_state_lease>();
    lease->update = std::move(update);
    *parts = 1;
    *out = lease.release();
}

// What a collected ticket captured of one ref. The caller holds engine->mu.
const Captured& captured(const rt_engine* engine, uint64_t ticket, uint32_t kind, uint32_t index, uint32_t generation) {
    const auto it = engine->captures.find(ticket);
    if (it == engine->captures.end())
        rt::fail(RT_UNKNOWN_TICKET, Diag("no capture for this ticket; not collected, released, or capture off")
                                        .kv("ticket", ticket)
                                        .kv("capture", engine->capture ? "on" : "off"));
    for (const Captured& c : it->second)
        if (c.kind == kind && c.index == index && c.generation == generation) return c;
    rt::fail(RT_INVALID_ARGUMENT, Diag("the step did not capture this ref (it did not write it)")
                                      .kv("ticket", ticket)
                                      .kv("kind", kind)
                                      .kv("index", index)
                                      .kv("generation", generation));
}

}  // namespace

extern "C" {

uint32_t rt_abi_version(void) { return RT_ABI_VERSION; }

uint32_t rt_abi_extensions(void) {
    return RT_EXT_STEP_DETAIL | RT_EXT_ENGINE_TIMING | RT_EXT_FAULT | RT_EXT_SUBSTRATE | RT_EXT_ACCEL |
           RT_EXT_COMPLETION;
}

const char* rt_version(void) { return "rt-engine 0.2.0 (PROPOSED; one-mind intake IR-A-ENG-01)"; }

rt_engine* rt_engine_create(const rt_model_desc* model, const rt_pool_desc* pool,
                            rt_complete_fn on_complete, void* ctx, rt_error* err) {
    static const char kSite[] = "rt_engine_create";
    if (!model) { null_arg(err, kSite, "model"); return nullptr; }
    if (!pool) { null_arg(err, kSite, "pool"); return nullptr; }
    rt_engine* engine = nullptr;
    const int32_t st = guarded(err, kSite, [&] {
        // Validate before constructing anything: ModelCopy dereferences
        // model->layers, which is only safe once the descriptor is checked.
        validate_model_desc(*model);
        validate_pool_desc(*pool);
        // The worker thread starts as the last step of the constructor, so a
        // throwing constructor never leaves a running thread behind.
        engine = new rt_engine(*model, *pool, on_complete, ctx);
    });
    return st == RT_OK ? engine : nullptr;
}

rt_engine* rt_engine_create_mlx(const rt_model_desc* model, const rt_weights_desc* weights,
                                const rt_mlx_settings* settings, const rt_pool_desc* pool,
                                rt_complete_fn on_complete, void* ctx, rt_error* err) {
    static const char kSite[] = "rt_engine_create_mlx";
    if (!model) { null_arg(err, kSite, "model"); return nullptr; }
    if (!weights) { null_arg(err, kSite, "weights"); return nullptr; }
    if (!settings) { null_arg(err, kSite, "settings"); return nullptr; }
    if (!pool) { null_arg(err, kSite, "pool"); return nullptr; }
    (void)on_complete;
    (void)ctx;
    // Packet MC-1: this call states no weight conventions, and the engine assumes none.
    guarded(err, kSite, [&] {
        validate_model_desc(*model);
        validate_pool_desc(*pool);
        rt::fail(RT_UNSUPPORTED,
                 "real weights are opened by rt_engine_create_mlx_conv, which states the weight conventions "
                 "(norm offsets, conv layout, gated-delta eps, activations); this call states none and is refused");
    });
    return nullptr;
}

rt_engine* rt_engine_create_mlx_conv(const rt_model_desc* model, const rt_weights_desc* weights,
                                     const rt_weight_conventions* conventions, const rt_mlx_settings* settings,
                                     const rt_pool_desc* pool, rt_complete_fn on_complete, void* ctx,
                                     rt_error* err) {
    static const char kSite[] = "rt_engine_create_mlx_conv";
    if (!model) { null_arg(err, kSite, "model"); return nullptr; }
    if (!weights) { null_arg(err, kSite, "weights"); return nullptr; }
    if (!conventions) { null_arg(err, kSite, "conventions"); return nullptr; }
    if (!settings) { null_arg(err, kSite, "settings"); return nullptr; }
    if (!pool) { null_arg(err, kSite, "pool"); return nullptr; }
    rt_engine* engine = nullptr;
    const int32_t st = guarded(err, kSite, [&] {
        validate_model_desc(*model);
        // Before the pool: an engine without MLX refuses the pool, and these
        // checks hold for every engine.
        rt::validate_weight_conventions(*weights, *conventions);
        validate_pool_desc(*pool);
        if (pool->executor != RT_EXECUTOR_MLX)
            rt::fail(RT_UNSUPPORTED, Diag("pool.executor: real weights need RT_EXECUTOR_MLX")
                                         .kv("got", pool->executor)
                                         .kv("need", RT_EXECUTOR_MLX));
        engine = new rt_engine(*model, *pool, on_complete, ctx, weights, conventions, settings);
    });
    return st == RT_OK ? engine : nullptr;
}

void rt_engine_destroy(rt_engine* engine) {
    if (!engine) return;
    // The worker drains already-queued tickets (their callbacks still fire),
    // then exits, and the completion thread (if any) delivers every callback
    // it was handed; uncollected tickets are dropped with the engine.
    engine->stop_threads();
    // A failure nobody collected must not vanish with the engine.
    for (const auto& kv : engine->tickets) {
        const Ticket& t = kv.second;
        if (t.done && t.status != RT_OK) {
            std::fprintf(stderr, "rt_engine_destroy: dropping uncollected failed step: %s (status=%s)\n",
                         t.failure.empty() ? "no message" : t.failure.c_str(), rt::status_name(t.status));
        }
    }
    if (!engine->fault.empty())
        std::fprintf(stderr, "rt_engine_destroy: engine ended faulted: %s\n", engine->fault.c_str());
    delete engine;
}

int32_t rt_engine_describe(const rt_engine* engine, rt_engine_caps* out, rt_error* err) {
    static const char kSite[] = "rt_engine_describe";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        rt_engine_caps c{};
        c.abi_version = RT_ABI_VERSION;
        c.layer_count = engine->model.desc.layer_count;
        c.attention_layers = engine->shape.attention_layers;
        c.recurrent_layers = engine->shape.recurrent_layers;
        for (uint32_t i = 0; i < engine->model.desc.layer_count; ++i) {
            const rt_layer_desc& l = engine->model.desc.layers[i];
            c.max_kv_heads = std::max(c.max_kv_heads, l.kv_heads);
            c.max_head_dim = std::max(c.max_head_dim, l.head_dim);
        }
        c.page_tokens = engine->pool_desc.page_tokens;
        c.page_count = engine->pool_desc.page_count;
        c.snapshot_count = engine->pool_desc.snapshot_count;
        c.determinism_modes = engine->executor->determinism_modes();
        c.max_in_flight = engine->pool_desc.max_in_flight;
        c.executor = engine->pool_desc.executor;
        c.page_bytes = engine->executor->page_floats() * (engine->pages.is_bf16() ? 2u : 4u);
        c.snapshot_bytes = engine->executor->snapshot_floats() * (engine->snapshots.is_bf16() ? 2u : 4u);
        c.page_dtype = engine->pages.dtype();
        c.snapshot_dtype = engine->snapshots.dtype();
        *out = c;
    });
}

int32_t rt_engine_stats_get(const rt_engine* engine, rt_engine_stats* out, rt_error* err) {
    static const char kSite[] = "rt_engine_stats_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        rt_engine_stats s{};
        s.in_flight = engine->in_flight;
        s.pages_free = engine->pages.free_count();
        s.pages_used = engine->pages.used_count();
        s.pages_pinned = engine->pages.pinned_count();
        s.host_slots_free = engine->pages.host_free_count();
        s.snapshots_free = engine->snapshots.free_count();
        s.submitted = engine->submitted;
        s.completed = engine->completed;
        s.rejected = engine->rejected;
        *out = s;
    });
}

int32_t rt_engine_timing_get(const rt_engine* engine, rt_engine_timing* out, rt_error* err) {
    static const char kSite[] = "rt_engine_timing_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->timing;
        out->now_ns = engine->now_ns();
    });
}

int32_t rt_engine_fault_get(const rt_engine* engine, rt_error* out) {
    if (!engine) return null_arg(out, "rt_engine_fault_get", "engine");
    if (!out) return RT_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine->fault.empty()) {
        rt::clear_error(out);
    } else {
        rt::write_error(out, RT_INTERNAL, engine->fault.c_str());
    }
    return RT_OK;
}

int32_t rt_engine_set_content_check(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_set_content_check";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("content checking is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", on));
        if (on == 1u && engine->overlap)
            rt::fail(RT_BUSY, "content checking and the overlapped step exclude each other, and overlap is on");
        engine->pages.set_content_check(on == 1u);
        engine->snapshots.set_content_check(on == 1u);
    });
}

int32_t rt_engine_set_overlap(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_set_overlap";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("the overlapped step is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", on));
        if (on == 1u && engine->pages.content_check())
            rt::fail(RT_BUSY, "the overlapped step and content checking exclude each other, and checking is on");
        if (on == 1u && engine->step_program != RT_STEP_PROGRAM_OFF)
            rt::fail(RT_BUSY, Diag("the overlapped step and the step program are not measured together, and the "
                                   "program is on")
                                  .kv("step_program", engine->step_program));
        engine->executor->set_overlap(on == 1u);
        engine->overlap = on == 1u;
    });
}

int32_t rt_engine_enable_prefill_pipeline(rt_engine* engine, rt_error* err) {
    static const char kSite[] = "rt_engine_enable_prefill_pipeline";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, "engine is shutting down");
        if (engine->submitted != 0) rt::fail(RT_BUSY, "prefill pipeline must be enabled before the first submission");
        if (!engine->overlap) rt::fail(RT_UNSUPPORTED, "prefill pipeline requires overlap");
        engine->executor->enable_prefill_pipeline();
    });
}

int32_t rt_engine_prefill_pipelined(const rt_engine* engine, uint64_t* count, rt_error* err) {
    static const char kSite[] = "rt_engine_prefill_pipelined";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!count) return null_arg(err, kSite, "count");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *count = engine->executor->prefill_pipelined();
    });
}

int32_t rt_engine_set_step_program(rt_engine* engine, uint32_t mode, rt_error* err) {
    static const char kSite[] = "rt_engine_set_step_program";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (mode != RT_STEP_PROGRAM_OFF && mode != RT_STEP_PROGRAM_COMPILED && mode != RT_STEP_PROGRAM_FUSED)
            rt::fail(RT_INVALID_ARGUMENT,
                     Diag("mode: need RT_STEP_PROGRAM_OFF, RT_STEP_PROGRAM_COMPILED or RT_STEP_PROGRAM_FUSED").kv("got", mode));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", mode));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("the step program is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", mode));
        if (mode != RT_STEP_PROGRAM_OFF && engine->overlap)
            rt::fail(RT_BUSY, "the step program and the overlapped step are not measured together, and overlap is on");
        engine->executor->set_step_program(mode);
        engine->step_program = mode;
    });
}

int32_t rt_engine_step_program_get(const rt_engine* engine, uint32_t* mode, uint64_t* programs, uint64_t* steps,
                                   uint64_t* traces, uint64_t* stacked, rt_error* err) {
    static const char kSite[] = "rt_engine_step_program_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!mode) return null_arg(err, kSite, "mode");
    if (!programs) return null_arg(err, kSite, "programs");
    if (!steps) return null_arg(err, kSite, "steps");
    if (!traces) return null_arg(err, kSite, "traces");
    if (!stacked) return null_arg(err, kSite, "stacked");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const rt::StepProgramCounts c = engine->executor->step_program_counts();
        *mode = engine->step_program;
        *programs = c.programs;
        *steps = c.steps;
        *traces = c.traces;
        *stacked = c.stacked;
    });
}

int32_t rt_engine_set_math(rt_engine* engine, uint32_t mode, rt_error* err) {
    static const char kSite[] = "rt_engine_set_math";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (mode != RT_MATH_LIBRARY && mode != RT_MATH_PINNED && mode != RT_MATH_EXACT && mode != RT_MATH_FIXED)
            rt::fail(RT_INVALID_ARGUMENT,
                     Diag("mode: need RT_MATH_LIBRARY, RT_MATH_PINNED, RT_MATH_EXACT or RT_MATH_FIXED").kv("got", mode));
        std::lock_guard<std::mutex> lk(engine->mu);
        // Packet FX-5a: RT_MATH_FIXED sizes the pools, so it is chosen at creation and never changed after.
        if (mode == RT_MATH_FIXED && engine->math != RT_MATH_FIXED)
            rt::fail(RT_INVALID_ARGUMENT, Diag("mode: RT_MATH_FIXED is chosen at creation: create the engine with "
                                               "rt_mlx_settings.math = RT_MATH_FIXED")
                                              .kv("math", engine->math));
        if (engine->math == RT_MATH_FIXED && mode != RT_MATH_FIXED)
            rt::fail(RT_UNSUPPORTED, Diag("mode: the engine was created with RT_MATH_FIXED; its pools hold "
                                          "fixed-point words and its math does not change")
                                         .kv("asked", mode));
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", mode));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("the math is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", mode));
        engine->executor->set_math(mode);
        engine->math = mode;
    });
}

int32_t rt_engine_math_get(const rt_engine* engine, uint32_t* mode, uint64_t* pinned_nodes, rt_error* err) {
    static const char kSite[] = "rt_engine_math_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!mode) return null_arg(err, kSite, "mode");
    if (!pinned_nodes) return null_arg(err, kSite, "pinned_nodes");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *mode = engine->math;
        *pinned_nodes = engine->executor->pinned_nodes();
    });
}

int32_t rt_engine_set_gdn_verify(rt_engine* engine, uint32_t mode, rt_error* err) {
    static const char kSite[] = "rt_engine_set_gdn_verify";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (mode != RT_GDN_VERIFY_KEEP && mode != RT_GDN_VERIFY_REPLAY)
            rt::fail(RT_INVALID_ARGUMENT,
                     Diag("mode: need RT_GDN_VERIFY_KEEP or RT_GDN_VERIFY_REPLAY").kv("got", mode));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", mode));
        // The worker reads the mode when it builds a verify pass: a change while a step is in flight could land
        // between that pass's build and its commit.
        if (engine->in_flight != 0)
            rt::fail(RT_BUSY, Diag("a step is in flight; the verify mode changes between steps")
                                  .kv("in_flight", engine->in_flight)
                                  .kv("asked", mode));
        engine->executor->set_gdn_verify(mode);
        engine->gdn_verify = mode;
    });
}

int32_t rt_engine_gdn_verify_get(const rt_engine* engine, uint32_t* mode, uint64_t* replays, uint64_t* replayed_rows,
                                 rt_error* err) {
    static const char kSite[] = "rt_engine_gdn_verify_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!mode) return null_arg(err, kSite, "mode");
    if (!replays) return null_arg(err, kSite, "replays");
    if (!replayed_rows) return null_arg(err, kSite, "replayed_rows");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const rt::GdnVerifyCounts c = engine->executor->gdn_verify_counts();
        *mode = engine->gdn_verify;
        *replays = c.replays;
        *replayed_rows = c.replayed_rows;
    });
}
int32_t rt_engine_set_state_residency(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_set_state_residency";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("state residency is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", on));
        engine->snapshots.set_residency(on == 1u);
    });
}

int32_t rt_engine_state_get(const rt_engine* engine, uint64_t* held, uint64_t* kept, uint64_t* settled,
                            uint64_t* leased, rt_error* err) {
    static const char kSite[] = "rt_engine_state_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!held || !kept || !settled || !leased) return null_arg(err, kSite, "held, kept, settled or leased");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const auto c = engine->snapshots.state_counts();
        *held = c.held;
        *kept = c.kept;
        *settled = c.settled;
        *leased = c.leased;
    });
}

int32_t rt_snapshot_lease(rt_engine* engine, rt_snapshot_ref snap, rt_state_lease** out, uint32_t* parts,
                          rt_error* err) {
    static const char kSite[] = "rt_snapshot_lease";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out || !parts) return null_arg(err, kSite, "out or parts");
    *out = nullptr;
    *parts = 0;
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_unpinned(snap);
#ifdef RT_HAVE_MLX_EXECUTOR
        auto lease = std::make_unique<rt_state_lease>();
        lease->state = engine->snapshots.lease(snap);
        if (!lease->state) return;
        *parts = uint32_t(lease->state->parts.size());
        *out = lease.release();
#endif
    });
}

int32_t rt_state_lease_read(rt_state_lease* lease, const void** data, uint64_t* bytes, uint32_t count, rt_error* err) {
    static const char kSite[] = "rt_state_lease_read";
    if (!lease) return null_arg(err, kSite, "lease");
    if (!data || !bytes) return null_arg(err, kSite, "data or bytes");
    return guarded(err, kSite, [&] {
        if (lease->update) {
            if (count != 1)
                rt::fail(RT_INVALID_ARGUMENT,
                         Diag("count is not the lease's number of parts").kv("got", count).kv("parts", 1));
            data[0] = lease->update->data();
            bytes[0] = lease->update->size();
            return;
        }
#ifdef RT_HAVE_MLX_EXECUTOR
        const auto& parts = lease->state->parts;
        if (count != parts.size())
            rt::fail(RT_INVALID_ARGUMENT, Diag("count is not the lease's number of parts")
                                              .kv("got", count)
                                              .kv("parts", uint64_t(parts.size())));
        lease->widened.resize(parts.size());
        for (uint32_t i = 0; i < count; ++i) {
            const mlx::core::array& a = parts[i].array;
            bytes[i] = uint64_t(a.size()) * sizeof(float);
            if (a.dtype() == mlx::core::float32 && a.flags().row_contiguous) {
                data[i] = a.data<float>();
                continue;
            }
            if (lease->widened[i].size() != a.size()) {  // the first read, or one that failed before this part
                std::vector<float> flat(a.size());
                rt::rt_copy_flat_f32(a, flat.data());
                lease->widened[i] = std::move(flat);
            }
            data[i] = lease->widened[i].data();
        }
#else
        (void)count;
        rt::fail(RT_INTERNAL, "a lease exists in a build that makes none");
#endif
    });
}

void rt_state_lease_free(rt_state_lease* lease) { delete lease; }

int32_t rt_snapshot_update_lease(rt_engine* engine, rt_snapshot_ref snap, rt_state_lease** out, uint32_t* parts,
                                 rt_error* err) {
    static const char kSite[] = "rt_snapshot_update_lease";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out || !parts) return null_arg(err, kSite, "out or parts");
    *out = nullptr;
    *parts = 0;
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_unpinned(snap);
        give_update(engine->snapshots.update(snap), out, parts);
    });
}

int32_t rt_engine_end_sequence(rt_engine* engine, uint64_t seq_id, rt_error* err) {
    static const char kSite[] = "rt_engine_end_sequence";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        // Packet ASYNC-1: only a step that names the sequence refuses it.
        for (const auto& kv : engine->tickets) {
            if (kv.second.done) continue;
            for (const rt_seq_plan& s : kv.second.plan.seqs)
                if (s.seq_id == seq_id)
                    rt::fail(RT_BUSY, Diag("a step that names this sequence is in flight")
                                          .kv("seq_id", seq_id)
                                          .kv("ticket", kv.first)
                                          .kv("in_flight", engine->in_flight));
        }
        engine->executor->end_sequence(seq_id);
    });
}

int32_t rt_engine_idle(const rt_engine* engine, rt_error* err) {
    static const char kSite[] = "rt_engine_idle";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        for (const auto& kv : engine->tickets)
            if (!kv.second.done) rt::fail(RT_NOT_READY, Diag("a step has not completed").kv("ticket", kv.first));
        if (engine->cstats.pending != 0)
            rt::fail(RT_NOT_READY, Diag("a completion callback has not returned").kv("pending", engine->cstats.pending));
        if (!engine->executor->idle()) rt::fail(RT_NOT_READY, Diag("a step enqueued ahead is still running"));
    });
}

int32_t rt_engine_set_capture(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_set_capture";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("step capture is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", on));
        engine->capture = on == 1u;
    });
}

int32_t rt_engine_set_tops(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_set_tops";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        // The worker reads it while it runs a step.
        if (engine->in_flight != 0)
            rt::fail(RT_BUSY, Diag("a step is in flight; whether it is ranked changes between steps")
                                  .kv("in_flight", engine->in_flight)
                                  .kv("asked", on));
        engine->executor->set_tops(on == 1u);
        engine->tops = on == 1u;
    });
}

int32_t rt_engine_tops_get(const rt_engine* engine, uint64_t ticket, uint64_t seq_id, uint32_t* ids,
                           uint64_t ids_capacity, uint32_t last[RT_TOP_LAST], uint32_t odds[RT_TOP_LAST],
                           uint64_t* tokens, rt_error* err) {
    static const char kSite[] = "rt_engine_tops_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!ids && ids_capacity != 0) return null_arg(err, kSite, "ids");
    if (!last) return null_arg(err, kSite, "last");
    if (!odds) return null_arg(err, kSite, "odds");
    if (!tokens) return null_arg(err, kSite, "tokens");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (!engine->tops || ticket == 0 || ticket != engine->tops_ticket)
            rt::fail(RT_UNKNOWN_TICKET, Diag("no ranks for this ticket; not the one collected last, or ranks off")
                                            .kv("ticket", ticket)
                                            .kv("collected_last", engine->tops_ticket)
                                            .kv("ranks", engine->tops ? "on" : "off"));
        for (const rt::SeqOutput& s : engine->tops_of) {
            if (s.seq_id != seq_id) continue;
            if (ids_capacity < s.top_ids.size())
                rt::fail(RT_INVALID_ARGUMENT, Diag("ids: buffer too small")
                                                  .kv("ids_capacity", ids_capacity)
                                                  .kv("need", uint64_t(s.top_ids.size())));
            std::copy(s.top_ids.begin(), s.top_ids.end(), ids);
            *tokens = s.top_ids.size() / RT_TOP_IDS;
            if (*tokens == 0) return;
            std::copy(s.top_last.begin(), s.top_last.end(), last);
            std::copy(s.top_odds.begin(), s.top_odds.end(), odds);
            return;
        }
        rt::fail(RT_INVALID_ARGUMENT, Diag("the step had no such sequence").kv("ticket", ticket).kv("seq_id", seq_id));
    });
}

int32_t rt_engine_hold_ahead(rt_engine* engine, uint32_t on, rt_error* err) {
    static const char kSite[] = "rt_engine_hold_ahead";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (on > 1u) rt::fail(RT_INVALID_ARGUMENT, Diag("on: need 0 or 1").kv("got", on));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", on));
        // The worker reads it once it has the step's graph.
        if (engine->in_flight != 0)
            rt::fail(RT_BUSY, Diag("a step is in flight; whether one is enqueued ahead changes between steps")
                                  .kv("in_flight", engine->in_flight)
                                  .kv("asked", on));
        engine->executor->hold_ahead(on == 1u);
    });
}

int32_t rt_capture_read(rt_engine* engine, uint64_t ticket, uint32_t kind, uint32_t index,
                        uint32_t generation, void* out, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_capture_read";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out && bytes != 0) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        if (kind != RT_CAPTURE_PAGE && kind != RT_CAPTURE_SNAPSHOT)
            rt::fail(RT_INVALID_ARGUMENT, Diag("kind: unknown").kv("got", kind).kv("known", "1=page,2=snapshot"));
        std::lock_guard<std::mutex> lk(engine->mu);
        const Captured& c = captured(engine, ticket, kind, index, generation);
        if (bytes != c.bytes.size())
            rt::fail(RT_INVALID_ARGUMENT, Diag("bytes: not the captured size")
                                              .kv("got", bytes)
                                              .kv("expected", c.bytes.size()));
        if (bytes != 0) std::memcpy(out, c.bytes.data(), bytes);
    });
}

int32_t rt_capture_update_lease(rt_engine* engine, uint64_t ticket, rt_snapshot_ref snap, rt_state_lease** out,
                                uint32_t* parts, rt_error* err) {
    static const char kSite[] = "rt_capture_update_lease";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out || !parts) return null_arg(err, kSite, "out or parts");
    *out = nullptr;
    *parts = 0;
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        give_update(captured(engine, ticket, RT_CAPTURE_SNAPSHOT, snap.index, snap.generation).update, out, parts);
    });
}

int32_t rt_capture_release(rt_engine* engine, uint64_t ticket, rt_error* err) {
    static const char kSite[] = "rt_capture_release";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->captures.erase(ticket) == 0)
            rt::fail(RT_UNKNOWN_TICKET, Diag("no capture for this ticket").kv("ticket", ticket));
    });
}

int32_t rt_engine_overlap_get(const rt_engine* engine, rt_overlap_stats* out, rt_error* err) {
    static const char kSite[] = "rt_engine_overlap_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const rt::OverlapCounts c = engine->executor->overlap_counts();
        *out = rt_overlap_stats{engine->overlap ? 1u : 0u, c.held, c.enqueued, c.used, c.dropped};
    });
}

int32_t rt_engine_rows_get(const rt_engine* engine, uint64_t* passes, uint64_t* rows, rt_error* err) {
    static const char kSite[] = "rt_engine_rows_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!passes) return null_arg(err, kSite, "passes");
    if (!rows) return null_arg(err, kSite, "rows");
    return guarded(err, kSite, [&] {
        const rt::RowCounts c = engine->executor->row_counts();
        *passes = c.passes;
        *rows = c.rows;
    });
}

int32_t rt_engine_rows_joined_get(const rt_engine* engine, uint64_t* joined, rt_error* err) {
    static const char kSite[] = "rt_engine_rows_joined_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!joined) return null_arg(err, kSite, "joined");
    return guarded(err, kSite, [&] { *joined = engine->executor->row_counts().joined; });
}

int32_t rt_engine_memory_get(const rt_engine* engine, rt_memory_stats* out, rt_error* err) {
    static const char kSite[] = "rt_engine_memory_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        const rt::MemoryCounts c = engine->executor->memory_counts();
        *out = rt_memory_stats{c.active, c.cache, c.peak_active, c.cache_limit};
    });
}

int32_t rt_engine_set_cache_limit(rt_engine* engine, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_engine_set_cache_limit";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (bytes == 0) rt::fail(RT_INVALID_ARGUMENT, Diag("bytes: need at least 1").kv("got", bytes));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", bytes));
        if (engine->submitted != 0)
            rt::fail(RT_BUSY, Diag("the cache bound is fixed once a plan has been submitted")
                                  .kv("submitted", engine->submitted)
                                  .kv("asked", bytes));
        engine->executor->set_cache_limit(bytes);
    });
}

int32_t rt_engine_kernel_answer(const rt_engine* engine, uint8_t out[32], rt_error* err) {
    static const char kSite[] = "rt_engine_kernel_answer";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        const auto answer = engine->executor->kernel_answer();
        if (!answer)
            rt::fail(RT_UNSUPPORTED, Diag("this executor has no known-answer input for this model")
                                         .kv("executor", engine->pool_desc.executor));
        std::copy(answer->begin(), answer->end(), out);
    });
}

int32_t rt_engine_completion_set(rt_engine* engine, uint32_t mode, rt_error* err) {
    static const char kSite[] = "rt_engine_completion_set";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (mode != RT_COMPLETION_INLINE && mode != RT_COMPLETION_DETACHED)
            rt::fail(RT_INVALID_ARGUMENT, Diag("mode: unknown completion mode")
                                              .kv("got", mode)
                                              .kv("known", "0=INLINE,1=DETACHED"));
        // One mode change at a time: the thread object is started and joined
        // outside `mu`.
        std::lock_guard<std::mutex> one(engine->mode_mu);
        std::thread retired;
        {
            std::lock_guard<std::mutex> lk(engine->mu);
            if (engine->shutting_down)
                rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("asked", mode));
            if (engine->submitted != 0)
                rt::fail(RT_BUSY, Diag("the completion mode is fixed once a plan has been submitted")
                                      .kv("submitted", engine->submitted)
                                      .kv("mode", engine->completion_mode)
                                      .kv("asked", mode));
            if (mode == RT_COMPLETION_DETACHED && !engine->on_complete)
                rt::fail(RT_INVALID_ARGUMENT,
                         Diag("mode: RT_COMPLETION_DETACHED needs an engine created with rt_complete_fn; "
                              "this one has none, so there is nothing to deliver")
                             .kv("asked", mode)
                             .kv("on_complete", "NULL"));
            if (mode == engine->completion_mode) return;
            if (mode == RT_COMPLETION_DETACHED) {
                engine->completer_stop = false;
                engine->completer = std::thread([engine] { engine->completer_loop(); });
            } else {
                engine->completer_stop = true;
                retired = std::move(engine->completer);
            }
            engine->completion_mode = mode;
        }
        if (retired.joinable()) {
            engine->ccv.notify_all();
            retired.join();
        }
    });
}

int32_t rt_engine_completion_get(const rt_engine* engine, rt_completion_stats* out, rt_error* err) {
    static const char kSite[] = "rt_engine_completion_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->cstats;
        out->mode = engine->completion_mode;
    });
}

#ifdef RT_TESTING
uint64_t rt_testing_pool_changes(rt_engine* engine) {
    if (!engine) return 0;
    std::lock_guard<std::mutex> lk(engine->mu);
    return engine->testing_pool_changes;
}

int32_t rt_testing_break(rt_engine* engine, uint32_t what, uint64_t* ticket, rt_error* err) {
    static const char kSite[] = "rt_testing_break";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!ticket) return null_arg(err, kSite, "ticket");
    return guarded(err, kSite, [&] {
        if (what != RT_TESTING_BREAK_LOSE_PAGE_PIN && what != RT_TESTING_BREAK_DROP_QUEUED_TICKET)
            rt::fail(RT_INVALID_ARGUMENT, Diag("what: unknown break").kv("got", what).kv("known", "1,2"));
        std::lock_guard<std::mutex> lk(engine->mu);
        // Every id still in `queue` is a ticket the worker has not taken.
        for (const uint64_t id : engine->queue) {
            auto it = engine->tickets.find(id);
            if (it == engine->tickets.end()) continue;
            if (what == RT_TESTING_BREAK_LOSE_PAGE_PIN) {
                if (it->second.pinned_pages.empty()) continue;
                engine->pages.debug_lose_pins(it->second.pinned_pages.front().index);
            } else {
                engine->tickets.erase(it);
            }
            *ticket = id;
            return;
        }
        rt::fail(RT_NOT_READY, Diag("no queued ticket to break; hold the worker first")
                                   .kv("what", what)
                                   .kv("queued", engine->queue.size()));
    });
}

int32_t rt_testing_fail_handover(rt_engine* engine, rt_error* err) {
    static const char kSite[] = "rt_testing_fail_handover";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->completion_mode != RT_COMPLETION_DETACHED)
            rt::fail(RT_INVALID_ARGUMENT, Diag("mode: there is no hand-over unless RT_COMPLETION_DETACHED")
                                              .kv("mode", engine->completion_mode));
        engine->testing_fail_handover = true;
    });
}

int32_t rt_testing_hold_completer(rt_engine* engine, uint32_t hold, rt_error* err) {
    static const char kSite[] = "rt_testing_hold_completer";
    if (!engine) return null_arg(err, kSite, "engine");
    const int32_t st = guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->completion_mode != RT_COMPLETION_DETACHED)
            rt::fail(RT_INVALID_ARGUMENT, Diag("mode: there is no completion thread unless RT_COMPLETION_DETACHED")
                                              .kv("mode", engine->completion_mode));
        engine->testing_hold_completer = hold != 0;
    });
    if (st == RT_OK) engine->ccv.notify_all();
    return st;
}

int32_t rt_testing_corrupt_byte(rt_engine* engine, uint32_t what, uint32_t index, rt_error* err) {
    static const char kSite[] = "rt_testing_corrupt_byte";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        if (what != RT_TESTING_CORRUPT_PAGE_BYTE && what != RT_TESTING_CORRUPT_SNAPSHOT_BYTE)
            rt::fail(RT_INVALID_ARGUMENT, Diag("what: unknown corruption")
                                              .kv("got", what)
                                              .kv("known", "3=page,4=snapshot"));
        std::lock_guard<std::mutex> lk(engine->mu);
        if (what == RT_TESTING_CORRUPT_PAGE_BYTE) engine->pages.debug_corrupt_byte(index);
        else engine->snapshots.debug_corrupt_byte(index);
    });
}
#endif

int32_t rt_submit(rt_engine* engine, const rt_step_plan* plan, uint64_t* ticket, rt_error* err) {
    static const char site[] = "rt_submit";
    if (!engine) return null_arg(err, site, "engine");
    if (!plan) return null_arg(err, site, "plan");
    if (!ticket) return null_arg(err, site, "ticket");
    const uint64_t entered_ns = engine->now_ns();
    return guarded(err, site, [&] {
        Ticket t;
        t.plan = rt::copy_plan(*plan);
        const rt::PoolShape ps{engine->pool_desc.page_tokens, engine->pool_desc.page_count,
                               engine->pool_desc.snapshot_count};
        rt::validate_plan(t.plan, engine->shape, ps);
        if ((t.plan.mode & engine->executor->determinism_modes()) == 0)
            rt::fail(RT_UNSUPPORTED, Diag("plan.mode: not supported by this executor")
                                         .kv("plan_id", t.plan.plan_id)
                                         .kv("mode", t.plan.mode)
                                         .kv("executor_modes", engine->executor->determinism_modes()));

        t.pinned_pages = t.plan.block_table;
        sort_unique(t.pinned_pages);
        for (const rt_seq_plan& s : t.plan.seqs) {
            if (s.snapshot_in.generation != 0) t.pinned_snaps.push_back(s.snapshot_in);
            if (s.snapshot_out.generation != 0) t.pinned_snaps.push_back(s.snapshot_out);
        }
        sort_unique(t.pinned_snaps);

        std::unique_lock<std::mutex> lk(engine->mu);
        if (engine->shutting_down)
            rt::fail(RT_SHUTDOWN, Diag("engine is shutting down").kv("plan_id", t.plan.plan_id));
        if (!engine->fault.empty())
            rt::fail(RT_INTERNAL, "engine faulted, refusing new plans; first fault: " + engine->fault);
        if (engine->capture && engine->captures.size() >= RT_CAPTURE_MAX_HELD) {
            ++engine->rejected;
            rt::fail(RT_BUSY, Diag("step capture: too many collected tickets hold a capture; release them first")
                                  .kv("plan_id", t.plan.plan_id)
                                  .kv("held", engine->captures.size())
                                  .kv("max_held", RT_CAPTURE_MAX_HELD));
        }
        t.capture = engine->capture;
        if (engine->in_flight >= engine->pool_desc.max_in_flight) {
            ++engine->rejected;
            rt::fail(RT_BUSY, Diag("in-flight limit reached; collect a finished ticket first")
                                  .kv("plan_id", t.plan.plan_id)
                                  .kv("in_flight", engine->in_flight)
                                  .kv("max_in_flight", engine->pool_desc.max_in_flight));
        }
        for (const rt_page_ref& p : t.pinned_pages) engine->pages.check(p);
        for (const rt_snapshot_ref& s : t.pinned_snaps) engine->snapshots.check(s);

        const uint64_t id = engine->next_ticket;
        auto it = engine->tickets.emplace(id, std::move(t)).first;
        Ticket& tk = it->second;
        try {
            engine->pages.pin(tk.pinned_pages);
            try {
                engine->snapshots.pin(tk.pinned_snaps);
            } catch (...) {
                engine->pages.unpin(tk.pinned_pages);
                throw;
            }
            try {
                engine->queue.push_back(id);
            } catch (...) {
                engine->snapshots.unpin(tk.pinned_snaps);
                engine->pages.unpin(tk.pinned_pages);
                throw;
            }
        } catch (...) {
            engine->tickets.erase(it);
            throw;
        }
        tk.queue_depth = engine->in_flight;  // tickets ahead of this one, running or uncollected
        tk.submit_ns = engine->now_ns();
        tk.submit_cost_ns = tk.submit_ns - entered_ns;
        engine->timing.submit_cost_ns += tk.submit_cost_ns;
        if (engine->timing.first_submit_ns == 0) engine->timing.first_submit_ns = tk.submit_ns;
        ++engine->next_ticket;
        ++engine->in_flight;
        ++engine->submitted;
        lk.unlock();
        engine->cv.notify_one();
        *ticket = id;
    });
}

static int32_t collect_impl(const char* site, rt_engine* engine, uint64_t ticket, rt_step_result* out,
                            rt_step_detail* detail, rt_error* err) {
    if (!engine) return null_arg(err, site, "engine");
    if (!out) return null_arg(err, site, "out");
    return guarded(err, site, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        auto it = engine->tickets.find(ticket);
        if (it == engine->tickets.end())
            rt::fail(RT_UNKNOWN_TICKET,
                     Diag("no such ticket; never issued or already collected")
                         .kv("ticket", ticket)
                         .kv("next_ticket", engine->next_ticket)
                         .kv("in_flight", engine->in_flight));
        Ticket& t = it->second;
        if (!t.done)
            rt::fail(RT_NOT_READY, Diag("ticket has not completed; wait for rt_complete_fn")
                                       .kv("ticket", ticket)
                                       .kv("state", t.start_ns != 0 ? "running" : "queued"));

        // Capacity checks first; a failure here does NOT consume the ticket.
        const auto& seqs = t.out.seqs;
        uint64_t total_tokens = 0;
        uint64_t total_logits = 0;
        for (size_t i = 0; i < seqs.size(); ++i) {
            total_tokens += seqs[i].tokens.size();
            if (i < t.plan.seqs.size() && t.plan.seqs[i].emit_logits) total_logits += seqs[i].logits.size();
        }
        if (out->seq_capacity < seqs.size() || (seqs.size() > 0 && out->seqs == nullptr))
            rt::fail(RT_INVALID_ARGUMENT, Diag("out->seqs: buffer too small; ticket not consumed")
                                              .kv("ticket", ticket)
                                              .kv("seq_capacity", out->seq_capacity)
                                              .kv("need", seqs.size())
                                              .kv("seqs", out->seqs ? "set" : "NULL"));
        if (out->token_capacity < total_tokens || (total_tokens > 0 && out->tokens == nullptr))
            rt::fail(RT_INVALID_ARGUMENT, Diag("out->tokens: buffer too small; ticket not consumed")
                                              .kv("ticket", ticket)
                                              .kv("token_capacity", out->token_capacity)
                                              .kv("need", total_tokens)
                                              .kv("tokens", out->tokens ? "set" : "NULL"));
        if (total_logits > 0 && (out->logits == nullptr || out->logits_capacity < total_logits))
            rt::fail(RT_INVALID_ARGUMENT, Diag("out->logits: buffer too small; ticket not consumed")
                                              .kv("ticket", ticket)
                                              .kv("logits_capacity", out->logits_capacity)
                                              .kv("need", total_logits)
                                              .kv("logits", out->logits ? "set" : "NULL"));

        uint32_t tok_off = 0;
        uint64_t logit_off = 0;
        for (size_t i = 0; i < seqs.size(); ++i) {
            const rt::SeqOutput& s = seqs[i];
            rt_seq_result r{};
            r.seq_id = s.seq_id;
            r.token_offset = tok_off;
            r.token_count = uint32_t(s.tokens.size());
            r.accepted_drafts = s.accepted_drafts;
            r.status = s.status;
            r.snapshot_out = s.snapshot_out;
            out->seqs[i] = r;
            if (!s.tokens.empty())
                std::memcpy(out->tokens + tok_off, s.tokens.data(), s.tokens.size() * sizeof(uint32_t));
            tok_off += uint32_t(s.tokens.size());
            if (i < t.plan.seqs.size() && t.plan.seqs[i].emit_logits && !s.logits.empty()) {
                std::memcpy(out->logits + logit_off, s.logits.data(), s.logits.size() * sizeof(float));
                logit_off += s.logits.size();
            }
        }
        out->plan_id = t.plan.plan_id;
        out->status = t.status;
        out->seq_count = uint32_t(seqs.size());
        out->token_count = tok_off;
        out->logits_count = logit_off;
        out->encode_ns = t.encode_ns;
        out->gpu_ns = t.out.gpu_ns;
        std::memcpy(out->receipt_sha256, t.receipt.data(), t.receipt.size());

        const uint64_t collect_ns = engine->now_ns();
        engine->timing.collect_wait_ns += collect_ns - t.done_ns;
        if (detail) {
            rt_step_detail d{};
            d.ticket = ticket;
            d.prev_ticket = t.prev_ticket;
            d.submit_ns = t.submit_ns;
            d.start_ns = t.start_ns;
            d.exec_end_ns = t.exec_end_ns;
            d.done_ns = t.done_ns;
            d.collect_ns = collect_ns;
            d.gap_ns = t.gap_ns;
            d.prev_callback_ns = t.prev_callback_ns;
            d.submit_cost_ns = t.submit_cost_ns;
            d.receipt_ns = t.receipt_ns;
            d.gpu_ns = t.out.gpu_ns;
            d.digest_check_ns = t.digest_check_ns;
            d.seq_count = uint32_t(seqs.size());
            d.failed_seqs = t.failed_seqs;
            d.tokens_out = tok_off;
            d.queue_depth = t.queue_depth;
            if (t.status == RT_OK) {
                rt::clear_error(&d.failure);
            } else {
                // A failed step always says something: a status with no text
                // means the text was lost, and that is itself reported.
                rt::write_error(&d.failure, t.status,
                                t.failure.empty() ? "step failed and its message was lost (out of host memory)"
                                                  : t.failure.c_str());
            }
            *detail = d;
        }

        if (t.capture) engine->captures[ticket] = std::move(t.captured);
        if (engine->tops) {
            engine->tops_ticket = ticket;
            engine->tops_of = std::move(t.out.seqs);
        }
        engine->tickets.erase(it);
        --engine->in_flight;
    });
}

int32_t rt_collect(rt_engine* engine, uint64_t ticket, rt_step_result* out, rt_error* err) {
    return collect_impl("rt_collect", engine, ticket, out, nullptr, err);
}

int32_t rt_collect_detail(rt_engine* engine, uint64_t ticket, rt_step_result* out,
                          rt_step_detail* detail, rt_error* err) {
    return collect_impl("rt_collect_detail", engine, ticket, out, detail, err);
}

int32_t rt_page_alloc(rt_engine* engine, uint32_t count, rt_page_ref* out, rt_error* err) {
    static const char kSite[] = "rt_page_alloc";
    if (!engine) return null_arg(err, kSite, "engine");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const std::vector<rt_page_ref> refs = engine->pages.alloc(count);
        std::copy(refs.begin(), refs.end(), out);
    });
}

namespace {

// The one place the engine tells its executor that a pool is about to change. Every caller has already run the
// call's refusals (PagePool::check_free and its like), so the step held ahead is given up only by
// a call that goes on to change the pool. The count exists in test builds only and is what the tests read.
void pools_will_change(rt_engine* engine) {
#ifdef RT_TESTING
    ++engine->testing_pool_changes;
#endif
    engine->executor->pools_changed();
}

}  // namespace

int32_t rt_page_free(rt_engine* engine, const rt_page_ref* pages, uint32_t count, rt_error* err) {
    static const char kSite[] = "rt_page_free";
    if (!engine) return null_arg(err, kSite, "engine");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!pages) return null_arg(err, kSite, "pages");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        // Refusals first: a call that is refused (stale ref, pinned page, duplicate) must not make the executor
        // discard the step it holds ahead (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
        engine->pages.check_free(pages, count);
        pools_will_change(engine);
        engine->pages.free(pages, count);
    });
}

int32_t rt_page_copy(rt_engine* engine, rt_page_ref src, rt_page_ref dst, rt_error* err) {
    static const char kSite[] = "rt_page_copy";
    if (!engine) return null_arg(err, kSite, "engine");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.check_copy(src, dst);
        pools_will_change(engine);
        engine->pages.copy(src, dst);
    });
}

int32_t rt_page_spill(rt_engine* engine, rt_page_ref page, rt_host_ref* out, rt_error* err) {
    static const char kSite[] = "rt_page_spill";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->pages.spill(page);
        pools_will_change(engine);
    });
}

int32_t rt_page_restore(rt_engine* engine, rt_host_ref host, rt_page_ref* out, rt_error* err) {
    static const char kSite[] = "rt_page_restore";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->pages.restore(host);
    });
}

int32_t rt_snapshot_alloc(rt_engine* engine, uint32_t count, rt_snapshot_ref* out, rt_error* err) {
    static const char kSite[] = "rt_snapshot_alloc";
    if (!engine) return null_arg(err, kSite, "engine");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const std::vector<rt_snapshot_ref> refs = engine->snapshots.alloc(count);
        std::copy(refs.begin(), refs.end(), out);
    });
}

int32_t rt_snapshot_free(rt_engine* engine, const rt_snapshot_ref* snaps, uint32_t count, rt_error* err) {
    static const char kSite[] = "rt_snapshot_free";
    if (!engine) return null_arg(err, kSite, "engine");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!snaps) return null_arg(err, kSite, "snaps");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_free(snaps, count);
        pools_will_change(engine);
        engine->snapshots.free(snaps, count);
    });
}

uint32_t rt_kv_slot_count(const rt_engine* engine) {
    return engine ? uint32_t(engine->layout.slots.size()) : 0u;
}

int32_t rt_kv_slot_get(const rt_engine* engine, uint32_t index, rt_kv_slot_desc* out, rt_error* err) {
    static const char kSite[] = "rt_kv_slot_get";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        if (index >= engine->layout.slots.size())
            rt::fail(RT_INVALID_ARGUMENT, Diag("index: KV slot out of range")
                                              .kv("got", index)
                                              .kv("slot_count", engine->layout.slots.size()));
        std::lock_guard<std::mutex> lk(engine->mu);  // `math` can be set by another caller
        if (engine->math == RT_MATH_FIXED)
            rt::fail(RT_UNSUPPORTED, "rt_kv_slot_get: the engine was created with RT_MATH_FIXED; its K/V rows are "
                                     "fixed-point words and base_float names no element of them");
        const rt::KvSlot& s = engine->layout.slots[index];
        rt_kv_slot_desc d{};
        d.base_float = s.base;
        d.kv_heads = s.kv_heads;
        d.head_dim = s.head_dim;
        d.model_layer = s.model_layer;
        *out = d;
    });
}

namespace {
// Packet FX-5a: under RT_MATH_FIXED the pools hold fixed-point words; a call that reads or writes them as float32
// would interpret them, and is refused. The raw calls copy the bytes as they are.
void refuse_floats_under_fixed(const rt_engine* engine, const char* site) {
    if (engine->math == RT_MATH_FIXED)
        rt::fail(RT_UNSUPPORTED, Diag(std::string(site) + ": the engine was created with RT_MATH_FIXED; its pools "
                                      "hold fixed-point words, not floats (use the _raw call)"));
}

void check_floats(uint64_t got, uint64_t want, const char* unit) {
    if (got != want)
        rt::fail(RT_INVALID_ARGUMENT, Diag("floats: element count does not match the engine layout")
                                          .kv("got", got)
                                          .kv("expected", want)
                                          .kv("unit", unit));
}
}  // namespace

int32_t rt_page_read(rt_engine* engine, rt_page_ref page, float* out, uint64_t floats, rt_error* err) {
    static const char kSite[] = "rt_page_read";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        refuse_floats_under_fixed(engine, "rt_page_read");
        check_floats(floats, engine->pages.page_floats(), "page");
        engine->pages.check_unpinned(page);
        engine->pages.read_floats(page, out, floats);
    });
}

int32_t rt_page_write(rt_engine* engine, rt_page_ref page, const float* in, uint64_t floats, rt_error* err) {
    static const char kSite[] = "rt_page_write";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!in) return null_arg(err, kSite, "in");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        refuse_floats_under_fixed(engine, "rt_page_write");
        check_floats(floats, engine->pages.page_floats(), "page");
        engine->pages.check_unpinned(page);
        pools_will_change(engine);
        engine->pages.write_floats(page, in, floats);
    });
}

int32_t rt_snapshot_read(rt_engine* engine, rt_snapshot_ref snap, float* out, uint64_t floats, rt_error* err) {
    static const char kSite[] = "rt_snapshot_read";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        refuse_floats_under_fixed(engine, "rt_snapshot_read");
        check_floats(floats, engine->snapshots.floats_per_snapshot(), "snapshot");
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.read_floats(snap, out, floats);
    });
}

int32_t rt_snapshot_write(rt_engine* engine, rt_snapshot_ref snap, const float* in, uint64_t floats, rt_error* err) {
    static const char kSite[] = "rt_snapshot_write";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!in) return null_arg(err, kSite, "in");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        refuse_floats_under_fixed(engine, "rt_snapshot_write");
        check_floats(floats, engine->snapshots.floats_per_snapshot(), "snapshot");
        engine->snapshots.check_write(snap);
        pools_will_change(engine);
        engine->snapshots.write_floats(snap, in, floats);
    });
}

int32_t rt_page_read_raw(rt_engine* engine, rt_page_ref page, void* out, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_page_read_raw";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.check_unpinned(page);
        engine->pages.read_raw(page, out, bytes);
    });
}

namespace {
uint64_t row_bytes_locked(const rt_engine* engine) {
    if (engine->math == RT_MATH_FIXED) return 0;
    uint64_t floats = 0;
    for (const rt::KvSlot& s : engine->layout.slots) floats += 2 * uint64_t(s.kv_heads) * s.head_dim;
    return floats * (engine->pages.is_bf16() ? 2 : 4);
}
}  // namespace

uint64_t rt_page_row_bytes(const rt_engine* engine) {
    if (!engine) return 0;
    std::lock_guard<std::mutex> lk(engine->mu);
    return row_bytes_locked(engine);
}

int32_t rt_page_row(rt_engine* engine, rt_page_ref page, const void* copy, uint32_t row, void* out, uint64_t bytes,
                    rt_error* err) {
    static const char kSite[] = "rt_page_row";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const uint64_t want = row_bytes_locked(engine);
        if (want == 0 || bytes != want)
            rt::fail(RT_INVALID_ARGUMENT, Diag("rt_page_row: byte count does not match a token's row in a page")
                                              .kv("got", bytes).kv("expected", want));
        const uint64_t pt = engine->layout.page_tokens;
        if (row >= pt)
            rt::fail(RT_INVALID_ARGUMENT, Diag("rt_page_row: no such token slot in a page").kv("row", row).kv("page_tokens", pt));
        if (!copy) engine->pages.check_unpinned(page);
        const auto* from = copy ? static_cast<const uint8_t*>(copy) : engine->pages.bytes_of(page);
        const uint64_t esz = engine->pages.is_bf16() ? 2 : 4;
        auto* to = static_cast<uint8_t*>(out);
        for (const rt::KvSlot& s : engine->layout.slots) {
            const uint64_t width = uint64_t(s.kv_heads) * s.head_dim;
            for (uint64_t kv = 0; kv < 2; ++kv, to += width * esz)
                std::memcpy(to, from + (s.base + (kv * pt + row) * width) * esz, width * esz);
        }
    });
}

int32_t rt_page_write_raw(rt_engine* engine, rt_page_ref page, const void* in, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_page_write_raw";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!in) return null_arg(err, kSite, "in");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.check_unpinned(page);
        engine->pages.check_write_raw(in, bytes);
        pools_will_change(engine);
        engine->pages.write_raw(page, in, bytes);
    });
}

int32_t rt_snapshot_read_raw(rt_engine* engine, rt_snapshot_ref snap, void* out, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_snapshot_read_raw";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!out) return null_arg(err, kSite, "out");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.read_raw(snap, out, bytes);
    });
}

int32_t rt_snapshot_write_raw(rt_engine* engine, rt_snapshot_ref snap, const void* in, uint64_t bytes, rt_error* err) {
    static const char kSite[] = "rt_snapshot_write_raw";
    if (!engine) return null_arg(err, kSite, "engine");
    if (!in) return null_arg(err, kSite, "in");
    return guarded(err, kSite, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_write(snap);
        engine->snapshots.check_write_raw(in, bytes);
        pools_will_change(engine);
        engine->snapshots.write_raw(snap, in, bytes);
    });
}

}  // extern "C"

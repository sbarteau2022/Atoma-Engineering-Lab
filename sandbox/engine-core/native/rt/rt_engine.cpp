// rt_engine.cpp — C ABI implementation of the v2 runtime engine. PROPOSED.
//
// First-draft structure only: nothing here is qualified or benchmarked.
//
// Threading model
//  - One engine mutex (`mu`) guards every piece of mutable engine state:
//    the page pool and snapshot store bookkeeping, the ticket map, the queue,
//    the counters and the shutting_down flag.
//  - One worker thread pops tickets in FIFO order and runs the executor
//    WITHOUT holding the mutex. That is safe because every page and snapshot
//    the plan names is pinned for the duration (pinned slots cannot be freed,
//    copied, spilled or restored over), and the Ticket object itself is only
//    touched by the worker until `done` is set under the mutex.
//  - The completion callback is invoked by the worker after releasing the
//    mutex, so a callback that (illegally) re-entered the engine, or a caller
//    collecting from another thread, cannot deadlock against it.
#include "rt_abi.h"
#include "rt_executor.h"
#include "rt_internal.h"
#ifdef RT_HAVE_MLX_EXECUTOR
#include "rt_mlx_executor.h"
#include "rt_mlx_model_executor.h"
#endif
#include "rt_embed_pool.h"
#include "rt_page_pool.h"
#include "rt_plan_validator.h"
#include "rt_sha256.h"
#include "rt_snapshot_store.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Ticket {
    rt::OwnedPlan plan;
    std::vector<rt_page_ref> pinned_pages;      // deduplicated block-table refs
    std::vector<rt_snapshot_ref> pinned_snaps;  // deduplicated non-zero snapshot refs
    std::vector<rt_embed_ref> pinned_embeds;    // deduplicated embed refs
    rt::ExecOutput out;                         // one SeqOutput per plan sequence once done
    int32_t status = RT_OK;
    bool done = false;  // guarded by rt_engine::mu
    uint64_t encode_ns = 0;
    std::array<uint8_t, 32> receipt{};
};

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// ABI v2: one validator shared with the executor (rt_executor.h).
void validate_model_desc(const rt_model_desc& m) { rt::validate_model(m); }

void validate_pool_desc(const rt_pool_desc& p) {
    using rt::fail;
    if (!is_pow2(p.page_tokens)) fail(RT_INVALID_ARGUMENT, "pool.page_tokens must be a power of two");
    if (p.page_count == 0) fail(RT_INVALID_ARGUMENT, "pool.page_count must be > 0");
    if (p.max_in_flight == 0 || p.max_in_flight > rt::kMaxInFlight)
        fail(RT_INVALID_ARGUMENT, "pool.max_in_flight must be in 1..3");
#ifdef RT_HAVE_MLX_EXECUTOR
    if (p.executor != RT_EXECUTOR_REFERENCE && p.executor != RT_EXECUTOR_MLX)
        fail(RT_INVALID_ARGUMENT, "unknown pool.executor");
#else
    if (p.executor == RT_EXECUTOR_MLX)
        fail(RT_UNSUPPORTED, "MLX executor not compiled into this engine (build with rt-mlx)");
    if (p.executor != RT_EXECUTOR_REFERENCE) fail(RT_INVALID_ARGUMENT, "unknown pool.executor");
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
// `weights` non-NULL selects the real-weight MLX executor
// (rt_engine_create_weighted has already checked executor == MLX).
std::unique_ptr<rt::Executor> build_executor(const rt_model_desc& model, const rt_pool_desc& pool,
                                             const rt_weights_desc* weights) {
#ifdef RT_HAVE_MLX_EXECUTOR
    auto exec = weights ? rt::make_mlx_model_executor(model, *weights, pool.page_tokens)
        : pool.executor == RT_EXECUTOR_MLX
        ? rt::make_mlx_executor(model, pool.page_tokens)
        : rt::make_reference_executor(model, pool.page_tokens);
#else
    if (weights) rt::fail(RT_UNSUPPORTED, "real-weight executor not compiled into this engine (build with rt-mlx)");
    auto exec = rt::make_reference_executor(model, pool.page_tokens);
#endif
    if (!exec) rt::fail(RT_INTERNAL, "executor factory returned NULL");
    return exec;
}

}  // namespace

struct rt_engine {
    // Declared first so `model.desc` stays valid for the executor's lifetime.
    ModelCopy model;
    rt_pool_desc pool_desc;
    rt::ModelShape shape;
    rt::KvLayout layout;
    std::unique_ptr<rt::Executor> executor;
    rt::PagePool pages;
    rt::SnapshotStore snapshots;
    rt::EmbedPool embeds;
    rt_complete_fn on_complete;
    void* ctx;

    mutable std::mutex mu;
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

    std::thread worker;  // started last, joined by rt_engine_destroy

    rt_engine(const rt_model_desc& m, const rt_pool_desc& p, rt_complete_fn cb, void* c,
              const rt_weights_desc* weights = nullptr)
        : model(m),
          pool_desc(p),
          shape(),
          layout(),
          executor(build_executor(model.desc, pool_desc, weights)),
          pages(p.page_count, p.host_page_count, executor->page_floats(), weights != nullptr),
          snapshots(p.snapshot_count, executor->snapshot_floats(), weights != nullptr),
          embeds(0, 0, model.desc.hidden_size),
          on_complete(cb),
          ctx(c) {
        shape = rt::model_shape(model.desc);
        layout = rt::kv_layout(model.desc, p.page_tokens);
        if (layout.page_floats() != executor->page_floats())
            rt::fail(RT_INTERNAL, "executor page size disagrees with KV layout");
        worker = std::thread([this] { worker_loop(); });
    }

    ~rt_engine() {
        // rt_engine_destroy joins first; this is a backstop for any path that
        // deletes an engine whose worker is still running.
        stop_worker();
    }

    void stop_worker() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            shutting_down = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void worker_loop() noexcept {
        for (;;) {
            uint64_t id = 0;
            Ticket* t = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] { return !queue.empty() || shutting_down; });
                if (queue.empty()) return;  // shutting down and fully drained
                id = queue.front();
                queue.pop_front();
                auto it = tickets.find(id);
                if (it == tickets.end()) continue;  // cannot happen: queued tickets are never erased
                t = &it->second;
            }

            // --- Unlocked: only this thread touches *t until done is set. ---
            run_ticket(*t);

            {
                std::lock_guard<std::mutex> lk(mu);
                // Unpin pages and snapshots independently so a failure in one
                // never leaves the other pinned.
                try {
                    pages.unpin(t->pinned_pages);
                } catch (...) {
                    if (t->status == RT_OK) t->status = RT_INTERNAL;
                }
                try {
                    snapshots.unpin(t->pinned_snaps);
                } catch (...) {
                    if (t->status == RT_OK) t->status = RT_INTERNAL;
                }
                try {
                    embeds.unpin(t->pinned_embeds);
                } catch (...) {
                    if (t->status == RT_OK) t->status = RT_INTERNAL;
                }
                t->pinned_pages.clear();
                t->pinned_snaps.clear();
                t->pinned_embeds.clear();
                t->done = true;
                ++completed;
            }
            // Never invoke the callback while holding the mutex.
            if (on_complete) on_complete(ctx, id);
        }
    }

    void run_ticket(Ticket& t) noexcept {
        const auto start = std::chrono::steady_clock::now();
        bool threw = true;  // cleared once execute() and its shape check pass
        try {
            executor->execute(t.plan, pages, snapshots, embeds, t.out);
            if (t.out.seqs.size() != t.plan.seqs.size())
                rt::fail(RT_INTERNAL, "executor returned the wrong number of sequences");
            threw = false;
            // An executor may reject individual sequences (e.g. draft_count > 0
            // -> RT_UNSUPPORTED) without throwing. The plan status is then the
            // first failing sequence's status in plan order; other sequences
            // keep their outputs.
            for (const rt::SeqOutput& s : t.out.seqs) {
                if (s.status != RT_OK) {
                    t.status = s.status;
                    break;
                }
            }
        } catch (const rt::Failure& e) {
            t.status = e.status;
        } catch (...) {
            t.status = RT_INTERNAL;
        }
        const auto end = std::chrono::steady_clock::now();
        t.encode_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

        if (threw) {
            // A plan whose execution threw reports one empty result per
            // sequence carrying the plan status, so collect and the receipt
            // see the same shape (partial executor output is discarded).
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
            }
        }

        try {
            t.receipt = compute_receipt(t);
        } catch (...) {
            if (t.status == RT_OK) t.status = RT_INTERNAL;
            t.receipt.fill(0);
        }
    }

    // Receipt layout (all little-endian):
    //   "rt-receipt-v1" (13 bytes), u32 RT_ABI_VERSION, weights_sha256[32],
    //   canonical_bytes(plan), u32 ticket status, then per output sequence in
    //   plan order: u64 seq_id, u32 status, u64 token count, u32 per token.
    // Input page/snapshot generations are part of canonical_bytes(plan).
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

template <typename Fn>
int32_t guarded(rt_error* err, Fn&& fn) noexcept {
    try {
        fn();
        rt::clear_error(err);
        return RT_OK;
    } catch (const rt::Failure& e) {
        rt::write_error(err, e.status, e.what());
        return e.status;
    } catch (const std::bad_alloc&) {
        rt::write_error(err, RT_INTERNAL, "out of host memory");
        return RT_INTERNAL;
    } catch (const std::exception& e) {
        rt::write_error(err, RT_INTERNAL, e.what());
        return RT_INTERNAL;
    } catch (...) {
        rt::write_error(err, RT_INTERNAL, "unknown internal error");
        return RT_INTERNAL;
    }
}

int32_t null_arg(rt_error* err, const char* what) noexcept {
    rt::write_error(err, RT_INVALID_ARGUMENT, what);
    return RT_INVALID_ARGUMENT;
}

template <typename Ref>
void sort_unique(std::vector<Ref>& v) {
    auto key = [](const Ref& r) { return (uint64_t(r.index) << 32) | r.generation; };
    std::sort(v.begin(), v.end(), [&](const Ref& a, const Ref& b) { return key(a) < key(b); });
    v.erase(std::unique(v.begin(), v.end(),
                        [&](const Ref& a, const Ref& b) { return key(a) == key(b); }),
            v.end());
}

}  // namespace

extern "C" {

uint32_t rt_abi_version(void) { return RT_ABI_VERSION; }

const char* rt_version(void) { return "rt-engine 0.1.0-draft (PROPOSED)"; }

rt_engine* rt_engine_create(const rt_model_desc* model, const rt_pool_desc* pool,
                            rt_complete_fn on_complete, void* ctx, rt_error* err) {
    if (!model) { null_arg(err, "model is NULL"); return nullptr; }
    if (!pool) { null_arg(err, "pool is NULL"); return nullptr; }
    rt_engine* engine = nullptr;
    const int32_t st = guarded(err, [&] {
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

rt_engine* rt_engine_create_weighted(const rt_model_desc* model, const rt_weights_desc* weights,
                                     const rt_pool_desc* pool, rt_complete_fn on_complete, void* ctx,
                                     rt_error* err) {
    if (!model) { null_arg(err, "model is NULL"); return nullptr; }
    if (!weights) { null_arg(err, "weights is NULL"); return nullptr; }
    if (!pool) { null_arg(err, "pool is NULL"); return nullptr; }
    rt_engine* engine = nullptr;
    const int32_t st = guarded(err, [&] {
        validate_model_desc(*model);
        validate_pool_desc(*pool);
        if (pool->executor != RT_EXECUTOR_MLX)
            rt::fail(RT_UNSUPPORTED, "real weights need pool.executor == RT_EXECUTOR_MLX");
        engine = new rt_engine(*model, *pool, on_complete, ctx, weights);
    });
    return st == RT_OK ? engine : nullptr;
}

void rt_engine_destroy(rt_engine* engine) {
    if (!engine) return;
    // The worker drains already-queued tickets (their callbacks still fire),
    // then exits; uncollected tickets are dropped with the engine.
    engine->stop_worker();
    delete engine;
}

int32_t rt_engine_describe(const rt_engine* engine, rt_engine_caps* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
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
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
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

int32_t submit_impl(rt_engine* engine, const rt_step_plan* plan, const rt_embed_ref* embeds,
                    uint32_t embed_count, uint64_t* ticket, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!plan) return null_arg(err, "plan is NULL");
    if (!ticket) return null_arg(err, "ticket is NULL");
    if (embed_count > 0 && !embeds) return null_arg(err, "embeds is NULL");
    return guarded(err, [&] {
        Ticket t;
        t.plan = rt::copy_plan(*plan);
        const rt::PoolShape ps{engine->pool_desc.page_tokens, engine->pool_desc.page_count,
                               engine->pool_desc.snapshot_count};
        rt::validate_plan(t.plan, engine->shape, ps);
        if ((t.plan.mode & engine->executor->determinism_modes()) == 0)
            rt::fail(RT_UNSUPPORTED, "plan mode not supported by this executor");

        t.pinned_pages = t.plan.block_table;
        sort_unique(t.pinned_pages);
        for (const rt_seq_plan& s : t.plan.seqs) {
            if (s.snapshot_in.generation != 0) t.pinned_snaps.push_back(s.snapshot_in);
            if (s.snapshot_out.generation != 0) t.pinned_snaps.push_back(s.snapshot_out);
        }
        sort_unique(t.pinned_snaps);
        if (embed_count > 0) {
            t.pinned_embeds.assign(embeds, embeds + embed_count);
        }
        for (const rt_embed_span& sp : t.plan.embed_spans) {
            t.pinned_embeds.push_back(sp.embed);
        }
        sort_unique(t.pinned_embeds);

        std::unique_lock<std::mutex> lk(engine->mu);
        if (engine->shutting_down) rt::fail(RT_SHUTDOWN, "engine is shutting down");
        if (engine->in_flight >= engine->pool_desc.max_in_flight) {
            ++engine->rejected;
            rt::fail(RT_BUSY, "max_in_flight plans already in flight");
        }
        for (const rt_page_ref& p : t.pinned_pages) engine->pages.check(p);
        for (const rt_snapshot_ref& s : t.pinned_snaps) engine->snapshots.check(s);
        for (const rt_embed_ref& e : t.pinned_embeds) engine->embeds.check(e);
        for (const rt_embed_span& sp : t.plan.embed_spans) {
            const uint32_t active = engine->embeds.active_rows(sp.embed);
            if (uint64_t(sp.embed_row) + sp.rows > active) {
                rt::fail(RT_INVALID_ARGUMENT,
                         "embed_span: [embed_row, +rows) exceeds active rows in embed slot");
            }
        }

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
                engine->embeds.pin(tk.pinned_embeds);
            } catch (...) {
                engine->snapshots.unpin(tk.pinned_snaps);
                engine->pages.unpin(tk.pinned_pages);
                throw;
            }
            try {
                engine->queue.push_back(id);
            } catch (...) {
                engine->embeds.unpin(tk.pinned_embeds);
                engine->snapshots.unpin(tk.pinned_snaps);
                engine->pages.unpin(tk.pinned_pages);
                throw;
            }
        } catch (...) {
            engine->tickets.erase(it);
            throw;
        }
        ++engine->next_ticket;
        ++engine->in_flight;
        ++engine->submitted;
        lk.unlock();
        engine->cv.notify_one();
        *ticket = id;
    });
}

int32_t rt_submit(rt_engine* engine, const rt_step_plan* plan, uint64_t* ticket, rt_error* err) {
    return submit_impl(engine, plan, nullptr, 0, ticket, err);
}

int32_t rt_submit_with_embeds(rt_engine* engine, const rt_step_plan* plan,
                              const rt_embed_ref* embeds, uint32_t embed_count,
                              uint64_t* ticket, rt_error* err) {
    return submit_impl(engine, plan, embeds, embed_count, ticket, err);
}

int32_t rt_collect(rt_engine* engine, uint64_t ticket, rt_step_result* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        auto it = engine->tickets.find(ticket);
        if (it == engine->tickets.end()) rt::fail(RT_UNKNOWN_TICKET, "unknown ticket");
        Ticket& t = it->second;
        if (!t.done) rt::fail(RT_NOT_READY, "ticket not complete");

        // Capacity checks first; a failure here does NOT consume the ticket.
        const auto& seqs = t.out.seqs;
        uint64_t total_tokens = 0;
        uint64_t total_logits = 0;
        for (size_t i = 0; i < seqs.size(); ++i) {
            total_tokens += seqs[i].tokens.size();
            if (i < t.plan.seqs.size() && t.plan.seqs[i].emit_logits) total_logits += seqs[i].logits.size();
        }
        if (out->seq_capacity < seqs.size() || (seqs.size() > 0 && out->seqs == nullptr))
            rt::fail(RT_INVALID_ARGUMENT, "result seq buffer too small");
        if (out->token_capacity < total_tokens || (total_tokens > 0 && out->tokens == nullptr))
            rt::fail(RT_INVALID_ARGUMENT, "result token buffer too small");
        if (total_logits > 0 && (out->logits == nullptr || out->logits_capacity < total_logits))
            rt::fail(RT_INVALID_ARGUMENT, "result logits buffer too small");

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

        engine->tickets.erase(it);
        --engine->in_flight;
    });
}

int32_t rt_page_alloc(rt_engine* engine, uint32_t count, rt_page_ref* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const std::vector<rt_page_ref> refs = engine->pages.alloc(count);
        std::copy(refs.begin(), refs.end(), out);
    });
}

int32_t rt_page_free(rt_engine* engine, const rt_page_ref* pages, uint32_t count, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!pages) return null_arg(err, "pages is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.free(pages, count);
    });
}

int32_t rt_page_copy(rt_engine* engine, rt_page_ref src, rt_page_ref dst, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.copy(src, dst);
    });
}

int32_t rt_page_spill(rt_engine* engine, rt_page_ref page, rt_host_ref* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->pages.spill(page);
    });
}

int32_t rt_page_restore(rt_engine* engine, rt_host_ref host, rt_page_ref* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        *out = engine->pages.restore(host);
    });
}

int32_t rt_snapshot_alloc(rt_engine* engine, uint32_t count, rt_snapshot_ref* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const std::vector<rt_snapshot_ref> refs = engine->snapshots.alloc(count);
        std::copy(refs.begin(), refs.end(), out);
    });
}

int32_t rt_snapshot_free(rt_engine* engine, const rt_snapshot_ref* snaps, uint32_t count, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!snaps) return null_arg(err, "snaps is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.free(snaps, count);
    });
}

uint32_t rt_kv_slot_count(const rt_engine* engine) {
    return engine ? uint32_t(engine->layout.slots.size()) : 0u;
}

int32_t rt_kv_slot_get(const rt_engine* engine, uint32_t index, rt_kv_slot_desc* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        if (index >= engine->layout.slots.size())
            rt::fail(RT_INVALID_ARGUMENT, "kv slot index out of range");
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
void check_floats(uint64_t got, uint64_t want, const char* what) {
    if (got != want)
        rt::fail(RT_INVALID_ARGUMENT, std::string(what) + ": floats " + std::to_string(got) +
                                          " != expected " + std::to_string(want));
}
}  // namespace

int32_t rt_page_read(rt_engine* engine, rt_page_ref page, float* out, uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        check_floats(floats, engine->pages.page_floats(), "rt_page_read");
        engine->pages.check_unpinned(page);
        engine->pages.read_floats(page, out, floats);
    });
}

int32_t rt_page_write(rt_engine* engine, rt_page_ref page, const float* in, uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!in) return null_arg(err, "in is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        check_floats(floats, engine->pages.page_floats(), "rt_page_write");
        engine->pages.check_unpinned(page);
        engine->pages.write_floats(page, in, floats);
    });
}

int32_t rt_snapshot_read(rt_engine* engine, rt_snapshot_ref snap, float* out, uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        check_floats(floats, engine->snapshots.floats_per_snapshot(), "rt_snapshot_read");
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.read_floats(snap, out, floats);
    });
}

int32_t rt_snapshot_write(rt_engine* engine, rt_snapshot_ref snap, const float* in, uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!in) return null_arg(err, "in is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        check_floats(floats, engine->snapshots.floats_per_snapshot(), "rt_snapshot_write");
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.write_floats(snap, in, floats);
    });
}

int32_t rt_page_read_raw(rt_engine* engine, rt_page_ref page, void* out, uint64_t bytes, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.check_unpinned(page);
        engine->pages.read_raw(page, out, bytes);
    });
}

int32_t rt_page_write_raw(rt_engine* engine, rt_page_ref page, const void* in, uint64_t bytes, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!in) return null_arg(err, "in is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->pages.check_unpinned(page);
        engine->pages.write_raw(page, in, bytes);
    });
}

int32_t rt_snapshot_read_raw(rt_engine* engine, rt_snapshot_ref snap, void* out, uint64_t bytes, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.read_raw(snap, out, bytes);
    });
}

int32_t rt_snapshot_write_raw(rt_engine* engine, rt_snapshot_ref snap, const void* in, uint64_t bytes, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!in) return null_arg(err, "in is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->snapshots.check_unpinned(snap);
        engine->snapshots.write_raw(snap, in, bytes);
    });
}

int32_t rt_embed_pool_init(rt_engine* engine, uint32_t slot_count, uint32_t max_rows, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->embeds.reset(slot_count, max_rows, engine->model.desc.hidden_size);
    });
}

int32_t rt_embed_alloc(rt_engine* engine, uint32_t count, rt_embed_ref* out, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        const std::vector<rt_embed_ref> refs = engine->embeds.alloc(count);
        std::copy(refs.begin(), refs.end(), out);
    });
}

int32_t rt_embed_free(rt_engine* engine, const rt_embed_ref* embeds, uint32_t count, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (count == 0) { rt::clear_error(err); return RT_OK; }
    if (!embeds) return null_arg(err, "embeds is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->embeds.free(embeds, count);
    });
}

int32_t rt_embed_write(rt_engine* engine, rt_embed_ref embed, uint32_t rows, const float* in,
                       uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!in) return null_arg(err, "in is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->embeds.write(embed, rows, in, floats);
    });
}

int32_t rt_embed_read(rt_engine* engine, rt_embed_ref embed, uint32_t rows, float* out,
                      uint64_t floats, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    if (!out) return null_arg(err, "out is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->embeds.read(embed, rows, out, floats);
    });
}

int32_t rt_embed_stats_get(const rt_engine* engine, uint32_t* slot_count, uint32_t* max_rows,
                           uint32_t* free_count, uint32_t* pinned_count, rt_error* err) {
    if (!engine) return null_arg(err, "engine is NULL");
    return guarded(err, [&] {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (slot_count) *slot_count = engine->embeds.slot_count();
        if (max_rows) *max_rows = engine->embeds.max_rows();
        if (free_count) *free_count = engine->embeds.free_count();
        if (pinned_count) *pinned_count = engine->embeds.pinned_count();
    });
}

}  // extern "C"

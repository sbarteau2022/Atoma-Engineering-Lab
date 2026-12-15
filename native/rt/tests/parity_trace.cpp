// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Parity trace (intake stage I8). Drives the engine through the plain C ABI
// v3 only and prints everything a caller can observe that must not change in
// a refactor: sampled tokens, receipts, logits bits, page and snapshot bytes,
// and the status code of every refused call. tests/run_parity.sh builds this
// file twice, once against the sandboxed source and once against the
// refactored engine, and requires the two outputs to be byte-identical.
//
// Error TEXT is deliberately not in the trace: making it more specific is the
// point of the refactor. Status codes are in the trace.
#include "rt_step_driver.h"

#include <cinttypes>
#include <cstring>

namespace {

using namespace rt_drive;

uint64_t fnv(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void print_hex(const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) std::printf("%02x", b[i]);
}

int32_t plain_collect(rt_engine* e, uint64_t t, rt_step_result* out, rt_error* err) {
    return rt_collect(e, t, out, err);
}

void print_step(const char* tag, const StepBuf& b) {
    std::printf("%s plan=%" PRIu64 " status=%d seqs=%u tokens=", tag, b.result.plan_id, b.result.status,
                b.result.seq_count);
    for (uint32_t i = 0; i < b.result.token_count; ++i) std::printf("%u,", b.rtokens[i]);
    std::printf(" receipt=");
    print_hex(b.result.receipt_sha256, 32);
    if (b.result.logits_count)
        std::printf(" logits=%016" PRIx64, fnv(b.rlogits.data(), b.result.logits_count * sizeof(float)));
    std::printf("\n");
}

void dump_state(Driver& d, const std::vector<Seq>& seqs, bool recurrent) {
    rt_engine_caps caps{};
    rt_error err{};
    if (rt_engine_describe(d.engine(), &caps, &err) != RT_OK) die("rt_engine_describe", err);
    const uint64_t page_floats = caps.page_bytes / 4;
    const uint64_t snap_floats = caps.snapshot_bytes / 4;
    std::vector<float> buf(page_floats);
    for (const Seq& s : seqs) {
        uint64_t h = 1469598103934665603ull;
        for (const rt_page_ref& p : s.pages) {
            if (rt_page_read(d.engine(), p, buf.data(), page_floats, &err) != RT_OK) die("rt_page_read", err);
            h = fnv(buf.data(), page_floats * sizeof(float), h);
        }
        std::printf("  seq=%" PRIu64 " context=%u pages=%zu kv=%016" PRIx64, s.id, s.context_len,
                    s.pages.size(), h);
        if (recurrent) {
            std::vector<float> sb(snap_floats);
            if (rt_snapshot_read(d.engine(), s.snap, sb.data(), snap_floats, &err) != RT_OK)
                die("rt_snapshot_read", err);
            std::printf(" state=%016" PRIx64, fnv(sb.data(), snap_floats * sizeof(float)));
        }
        std::printf("\n");
    }
}

// Batched prefill of three ragged sequences, then `steps` decode steps with
// every sequence in one plan, then the same prompts decoded one sequence per
// plan (batch invariance is visible as equal token lines).
void run_model(const Model& model, uint32_t page_tokens, bool seeded, uint32_t steps) {
    std::printf("model=%s page_tokens=%u sampling=%s\n", model.name.c_str(), page_tokens,
                seeded ? "seeded" : "greedy");
    Driver d(model, page_tokens, 256, 64);
    rt_engine_caps caps{};
    rt_error err{};
    if (rt_engine_describe(d.engine(), &caps, &err) != RT_OK) die("rt_engine_describe", err);
    std::printf("  caps attention=%u recurrent=%u page_bytes=%" PRIu64 " snapshot_bytes=%" PRIu64
                " kv_slots=%u modes=%u\n",
                caps.attention_layers, caps.recurrent_layers, uint64_t(caps.page_bytes),
                uint64_t(caps.snapshot_bytes), rt_kv_slot_count(d.engine()), caps.determinism_modes);

    const uint32_t lens[3] = {11, 5, 23};
    std::vector<Seq> seqs(3);
    for (uint32_t i = 0; i < 3; ++i) {
        seqs[i].id = 100 + i;
        seqs[i].next = prompt(0xA11CE + i, lens[i], model.vocab);
        if (seeded) {
            seqs[i].sample.kind = RT_SAMPLE_SEEDED;
            seqs[i].sample.temperature = 0.7f + 0.1f * float(i);
            seqs[i].sample.top_p = 0.9f;
            seqs[i].sample.top_k = 40;
            seqs[i].sample.seed = 0x5EED0000 + i;
        } else {
            seqs[i].sample.kind = RT_SAMPLE_GREEDY;
            seqs[i].sample.temperature = 1.0f;
            seqs[i].sample.top_p = 1.0f;
        }
    }
    StepBuf b;
    uint64_t plan_id = 1;
    d.build(b, seqs, plan_id++, 1);
    d.run(b, plain_collect);
    print_step("  prefill", b);
    d.advance(b, seqs);
    for (uint32_t s = 0; s < steps; ++s) {
        d.build(b, seqs, plan_id++, s + 1 == steps ? 1u : 0u);
        d.run(b, plain_collect);
        print_step("  decode", b);
        d.advance(b, seqs);
    }
    dump_state(d, seqs, model.recurrent());

    // Chunked prefill of sequence 0's prompt in two pieces on a fresh engine
    // must leave the same K/V and state as one piece (prefix exactness).
    Driver d2(model, page_tokens, 256, 64);
    std::vector<Seq> one(1);
    one[0].id = 100;
    one[0].sample = seqs[0].sample;
    const std::vector<uint32_t> full = prompt(0xA11CE, lens[0], model.vocab);
    one[0].next.assign(full.begin(), full.begin() + 4);
    d2.build(b, one, 900, 0);
    d2.run(b, plain_collect);
    print_step("  chunk1", b);
    d2.advance(b, one);
    one[0].next.assign(full.begin() + 4, full.end());
    one[0].emitted.clear();
    d2.build(b, one, 901, 1);
    d2.run(b, plain_collect);
    print_step("  chunk2", b);
    d2.advance(b, one);
    dump_state(d2, one, model.recurrent());
}

// Every refused call a v3 caller can make, by status code.
void run_refusals() {
    std::printf("refusals\n");
    const Model model = model_set()[0];
    {
        rt_model_desc m = model.desc();
        rt_pool_desc p{};
        p.page_tokens = 3;  // not a power of two
        p.page_count = 8;
        p.snapshot_count = 4;
        p.max_in_flight = 1;
        p.executor = RT_EXECUTOR_REFERENCE;
        rt_error err{};
        rt_engine* e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        std::printf("  create page_tokens=3 -> %s status=%d\n", e ? "engine" : "null", err.status);
        p.page_tokens = 4;
        p.max_in_flight = 9;
        e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        std::printf("  create max_in_flight=9 -> %s status=%d\n", e ? "engine" : "null", err.status);
        p.max_in_flight = 1;
        p.executor = RT_EXECUTOR_MLX;
        e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        std::printf("  create executor=MLX -> %s status=%d\n", e ? "engine" : "null", err.status);
        m.vocab_size = 0;
        p.executor = RT_EXECUTOR_REFERENCE;
        e = rt_engine_create(&m, &p, nullptr, nullptr, &err);
        std::printf("  create vocab=0 -> %s status=%d\n", e ? "engine" : "null", err.status);
        std::printf("  create model=NULL -> status=%d\n",
                    (rt_engine_create(nullptr, &p, nullptr, nullptr, &err), err.status));
    }
    Driver d(model, 4, 8, 4);
    rt_error err{};
    rt_step_result r{};
    std::printf("  collect unknown ticket -> %d\n", rt_collect(d.engine(), 77, &r, &err));
    rt_page_ref bogus{3, 9};
    std::printf("  free stale page -> %d\n", rt_page_free(d.engine(), &bogus, 1, &err));
    rt_page_ref many[16];
    std::printf("  alloc 16 of 8 pages -> %d\n", rt_page_alloc(d.engine(), 16, many, &err));
    rt_host_ref host{};
    rt_page_ref pg{};
    rt_page_alloc(d.engine(), 1, &pg, &err);
    std::printf("  spill with no host slots -> %d\n", rt_page_spill(d.engine(), pg, &host, &err));
    float f = 0.0f;
    std::printf("  page_read wrong size -> %d\n", rt_page_read(d.engine(), pg, &f, 1, &err));
    std::printf("  page_copy onto itself -> %d\n", rt_page_copy(d.engine(), pg, pg, &err));
    rt_page_free(d.engine(), &pg, 1, &err);
    std::printf("  free freed page -> %d\n", rt_page_free(d.engine(), &pg, 1, &err));

    // Invalid plans at submit.
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].next = prompt(1, 6, model.vocab);
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    seqs[0].sample.temperature = 1.0f;
    seqs[0].sample.top_p = 1.0f;
    StepBuf b;
    d.build(b, seqs, 5, 0);
    uint64_t t = 0;
    b.plan.abi_version = 1;
    std::printf("  submit wrong abi -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.plan.abi_version = RT_ABI_VERSION;
    b.plan.mode = RT_MODE_DETERMINISTIC | RT_MODE_FAST;
    std::printf("  submit two modes -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.plan.mode = RT_MODE_DETERMINISTIC;
    b.tokens[2] = model.vocab + 5;
    std::printf("  submit token >= vocab -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.tokens[2] = 1;
    b.seqs[0].first_position = 3;
    std::printf("  submit first_position != context_len -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.seqs[0].first_position = 0;
    b.seqs[0].block_count += 1;
    std::printf("  submit wrong block_count -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.seqs[0].block_count -= 1;
    const rt_page_ref keep = b.bt[0];
    b.bt[0].generation += 7;
    std::printf("  submit stale page -> %d\n", rt_submit(d.engine(), &b.plan, &t, &err));
    b.bt[0] = keep;

    // A plan the oracle refuses per sequence: drafts are not implemented.
    std::vector<uint32_t> drafts = {1, 2};  // 6 query + 2 drafts still fit the 2 pages already planned
    b.seqs[0].draft_count = 2;
    b.plan.draft_tokens = drafts.data();
    b.plan.draft_token_count = 2;
    if (rt_submit(d.engine(), &b.plan, &t, &err) != RT_OK) die("rt_submit drafts", err);
    wait_done(d.waiter(), t);
    const int32_t st = rt_collect(d.engine(), t, &b.result, &err);
    std::printf("  draft plan collect=%d plan_status=%d seq_status=%d tokens=%u receipt=", st, b.result.status,
                b.rseqs[0].status, b.result.token_count);
    print_hex(b.result.receipt_sha256, 32);
    std::printf("\n");
    rt_engine_stats s{};
    rt_engine_stats_get(d.engine(), &s, &err);
    std::printf("  stats in_flight=%u submitted=%" PRIu64 " completed=%" PRIu64 " rejected=%" PRIu64
                " pages_pinned=%u\n",
                s.in_flight, s.submitted, s.completed, s.rejected, s.pages_pinned);
}

}  // namespace

int main() {
    std::printf("abi=%u\n", rt_abi_version());
    for (const Model& m : model_set()) {
        run_model(m, 4, false, 24);
        run_model(m, 16, true, 24);
    }
    run_refusals();
    return 0;
}

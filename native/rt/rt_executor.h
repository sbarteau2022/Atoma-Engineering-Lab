// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_executor.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Executor interface: runs one validated, pinned plan. PROPOSED.
// The engine calls execute() on its single worker thread, without holding the
// engine mutex; every page and snapshot the plan names is pinned for the call.
#pragma once
#include "rt_page_pool.h"
#include "rt_plan_validator.h"
#include "rt_snapshot_store.h"

#include <optional>
#include <array>
#include <memory>
#include <vector>

namespace rt {

struct SeqOutput {
    uint64_t seq_id = 0;
    std::vector<uint32_t> tokens;  // accepted drafts + 1
    uint32_t accepted_drafts = 0;
    int32_t status = RT_OK;
    rt_snapshot_ref snapshot_out{};
    std::vector<float> logits;     // vocab_size floats a row when emit_logits, 1 + drafts rows; 2 adds hidden_size; else empty
    std::string error;             // why status != RT_OK, in rt::Diag form; empty when RT_OK
    std::vector<uint32_t> top_ids;  // rt_engine_set_tops: RT_TOP_IDS a token, or empty
    std::array<uint32_t, RT_TOP_LAST> top_last{}, top_odds{};  // of the last token's row
};

// Packet ASYNC-1: what the step the worker ran last left for a sequence, the
// source of a relayed token (RT_SEQ_RELAY).
struct RelaySource {
    uint64_t plan_id = 0;
    uint32_t next_pos = 0;  // context_len + query_len + accepted drafts
    uint32_t token = 0;     // the last token the step sampled for the sequence
    int32_t status = RT_OK; // the sequence's status in that step
    bool has_token = false;
};
inline RelaySource relay_source(uint64_t plan_id, const rt_seq_plan& p, const SeqOutput& o) {
    RelaySource r;
    r.plan_id = plan_id;
    r.status = o.status;
    r.has_token = !o.tokens.empty();
    r.token = r.has_token ? o.tokens.back() : 0;
    r.next_pos = p.context_len + p.query_len + o.accepted_drafts;
    return r;
}

struct ExecOutput {
    std::vector<SeqOutput> seqs;   // same order as plan.seqs
    uint64_t gpu_ns = 0;           // 0 for CPU executors
};

// What happened to the steps an executor enqueued ahead (rt_overlap_stats). One a sequence: a pass of several
// sequences enqueued ahead is that many steps.
struct OverlapCounts {
    uint32_t held = 0;
    uint64_t enqueued = 0, used = 0, dropped = 0;
};

// Packet S-7c: passes that computed one token of each of several sequences, and the sequences' steps in them. Packet
// GDB: `joined`, the passes built with their recurrent states copied side by side first.
struct RowCounts {
    uint64_t passes = 0, rows = 0, joined = 0;
};

// Packet T-S1a (rt_engine_step_program_get): keys traced, steps run through a program, traces MLX made.
struct StepProgramCounts {
    uint64_t programs = 0, steps = 0, traces = 0;
    uint64_t stacked = 0;  // projection groups read as one stacked matmul (RT_STEP_PROGRAM_FUSED)
};

// Packet GDN-REPLAY (rt_engine_gdn_verify_get): verify passes committed by replay, and the row updates they ran.
struct GdnVerifyCounts {
    uint64_t replays = 0, replayed_rows = 0;
};

// Packet MEM-1: what the executor's allocator holds, for the whole process (rt_memory_stats).
struct MemoryCounts {
    uint64_t active = 0, cache = 0, peak_active = 0, cache_limit = 0;
};

class Executor {
public:
    virtual ~Executor() = default;
    // Write rule (stated 2026-12-18, review F1 of evidence/review/recorder-cache-R15.txt):
    // execute() writes K/V only at positions [context_len, context_len + query_len + draft_count)
    // of each sequence, so only the pages of its block table that hold those positions, and
    // writes no other page. The Rust recorder reuses a page's digest on that rule
    // (crates/om-drive/src/record.rs); om-drive/tests/recorder_cache.rs checks it on the
    // reference executor. An executor that breaks it breaks every receipt.
    virtual void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                         ExecOutput& out) = 0;
    virtual uint32_t determinism_modes() const = 0;  // RT_MODE_* bitmask
    virtual uint64_t page_floats() const = 0;
    virtual RowCounts row_counts() const { return {}; }
    virtual uint64_t snapshot_floats() const = 0;
    // The known answer of rt_engine_kernel_answer, taken once at construction; nullopt when there is none.
    virtual std::optional<std::array<uint8_t, 32>> kernel_answer() const { return std::nullopt; }
    // Packet S-7b, rt_engine_set_overlap. An executor that cannot enqueue a step ahead refuses it.
    virtual void set_overlap(bool on) {
        if (on) fail(RT_UNSUPPORTED, "this executor has no overlapped step");
    }
    virtual void enable_prefill_pipeline() {
        fail(RT_UNSUPPORTED, "this executor has no prefill pipeline");
    }
    virtual uint64_t prefill_pipelined() const { return 0; }
    // Packet DRAFT-M1, rt_engine_set_tops and rt_engine_hold_ahead.
    virtual void set_tops(bool on) {
        if (on) fail(RT_UNSUPPORTED, "this executor does not say what its rows ranked next");
    }
    virtual void hold_ahead(bool) {}
    // The next three come from a caller's thread, also while a step runs, and must not wait for the device.
    // The sequence takes no more steps: a step enqueued ahead for it is discarded.
    virtual void end_sequence(uint64_t) {}
    // A page or a snapshot is about to change outside a step: whatever was enqueued ahead is discarded.
    virtual void pools_changed() {}
    // Between steps: whether the device has done with everything enqueued ahead.
    virtual bool idle() const { return true; }
    virtual OverlapCounts overlap_counts() const { return {}; }
    // Packet T-S1a, rt_engine_set_step_program. An executor without a step program refuses any mode but off.
    virtual void set_step_program(uint32_t mode) {
        if (mode != RT_STEP_PROGRAM_OFF) fail(RT_UNSUPPORTED, "this executor has no step program");
    }
    virtual StepProgramCounts step_program_counts() const { return {}; }
    // Packet T-S1c, rt_engine_set_math. An executor without pinned math refuses RT_MATH_PINNED.
    virtual void set_math(uint32_t mode) {
        if (mode != RT_MATH_LIBRARY) fail(RT_UNSUPPORTED, "this executor has no pinned math");
    }
    virtual uint64_t pinned_nodes() const { return 0; }
    // Packet GDN-REPLAY, rt_engine_set_gdn_verify. An executor with no verify pass takes only KEEP (it has nothing
    // to replay, so the setting changes nothing there).
    virtual void set_gdn_verify(uint32_t mode) {
        if (mode != RT_GDN_VERIFY_KEEP) fail(RT_UNSUPPORTED, "this executor has no verify pass to replay");
    }
    virtual GdnVerifyCounts gdn_verify_counts() const { return {}; }
    // Packet MEM-1, rt_engine_memory_get and rt_engine_set_cache_limit.
    virtual MemoryCounts memory_counts() const { fail(RT_UNSUPPORTED, "this executor does not allocate through MLX"); }
    virtual void set_cache_limit(uint64_t) { fail(RT_UNSUPPORTED, "this executor keeps no buffer cache to bound"); }
};

// Deterministic CPU toy model for tests (RT_EXECUTOR_REFERENCE). Contract:
//  - Rejects (Failure RT_UNSUPPORTED) vocab_size > 4096, hidden/head sizes
//    whose q/k/v would exceed 1M floats per token, or position_scheme other
//    than RT_POS_NONE/RT_POS_ROPE. Rejects draft_count > 0 at execute time.
//  - Per token at position p in attention layer l: q, k, v are generated by a
//    counter-based hash of (token, p, l, head, dim) mapped to [-1, 1] with that
//    layer's own geometry, then positioned by the layer's scheme (rt_position.h:
//    NoPE, RoPE or TPPE). KV-sharing layers compute only q.
//    K/V are written to pages (write_kv_reference) before attention runs.
//  - Recurrent layers: state <- 0.5 * state + g(token, layer, index), where g
//    is the same hash; state lives in the sequence's snapshot. snapshot_in
//    is copied to snapshot_out first (or zeros when snapshot_in is none).
//  - Logits for a sequence's last query row: logits[v] = sum over attention
//    layers and heads of dot(out, e_v) + sum over recurrent state of
//    state[j] * e_v[j], where e_v is hash-generated.
//  - Sampling: greedy = argmax, lowest index on ties. Seeded = softmax at
//    `temperature` (top_k/top_p applied in that order), drawn with
//    splitmix64(seed ^ seq_id * 0x9E3779B97F4A7C15 ^ position).
//  - Supports both RT_MODE_DETERMINISTIC and RT_MODE_FAST (identical here).
//  - Per-sequence failures (e.g. drafts) set that SeqOutput's status and do
//    not abort other sequences; an exception from execute() fails them all.
//  - The sampling "position" is the absolute position of the sequence's last
//    query row. Hash key layout and the split of recurrent state across
//    layers are documented at the top of rt_reference_executor.cpp; they are
//    reference-executor details, not ABI.
// Same plan + same page/snapshot contents => bit-identical output.
std::unique_ptr<Executor> make_reference_executor(const rt_model_desc& model, uint32_t page_tokens);

// Full ABI v2 model-descriptor validation (rules in rt_abi.h). Shared by
// rt_engine_create and the executors. Throws Failure(RT_INVALID_ARGUMENT).
void validate_model(const rt_model_desc& model);

// Checks an rt_weight_conventions against its rt_weights_desc (rules in
// rt_abi.h, packet MC-1). Needs no executor, so an engine built without MLX
// checks it too. Throws RT_INVALID_ARGUMENT naming the field.
void validate_weight_conventions(const rt_weights_desc& w, const rt_weight_conventions& c);


// Model shape derived from a descriptor (attention vs recurrent layer counts).
ModelShape model_shape(const rt_model_desc& model);
KvLayout kv_layout(const rt_model_desc& model, uint32_t page_tokens);

}  // namespace rt

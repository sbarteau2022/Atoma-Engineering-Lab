// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_plan_validator.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Step-plan copy, validation and canonical serialization. PROPOSED.
// Owner: implemented in rt_plan_validator.cpp. Pure C++, no threads, no MLX.
#pragma once
#include "rt_internal.h"

#include <vector>

namespace rt {

struct ModelShape {
    uint32_t attention_layers = 0;
    uint32_t recurrent_layers = 0;
    uint32_t vocab_size = 0;
};

struct PoolShape {
    uint32_t page_tokens = 0;
    uint32_t page_count = 0;
    uint32_t snapshot_count = 0;
};

// Owned deep copy of an rt_step_plan. No pointers into caller memory survive.
struct OwnedPlan {
    uint32_t mode = 0;
    uint64_t plan_id = 0;
    std::vector<rt_seq_plan> seqs;
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> cu_seqlens;
    std::vector<rt_page_ref> block_table;
    std::vector<uint32_t> draft_tokens;
    std::vector<rt_embed_span> embed_spans;

    // Tokens of sequence i: tokens[cu_seqlens[i] .. cu_seqlens[i+1]).
    // Pages of sequence i: block_table[seqs[i].block_offset .. + block_count).
    // Embed spans of sequence i: embed_spans[seqs[i].embed_offset .. + embed_count).
};

// Structural checks, then a deep copy. Throws Failure(RT_INVALID_ARGUMENT) on:
// abi_version != RT_ABI_VERSION; mode not exactly one RT_MODE_* bit;
// a NULL pointer with a non-zero count; counts above the kMax* limits;
// cu_seqlens absent when seq_count > 0.
OwnedPlan copy_plan(const rt_step_plan& plan);

// Checks every invariant documented on rt_seq_plan in rt_abi.h, plus:
// tokens < vocab_size; seq_ids unique; block ranges and draft ranges in bounds
// (overflow-safe); page indices < page_count and generation != 0; snapshot
// indices < snapshot_count; a page written by one sequence (blocks covering
// positions [context_len, context_len + query_len)) appears in no other
// sequence's table and only once in its own; snapshot_out refs unique and
// distinct from every snapshot_in; flags/reserved fields zero. With no
// recurrent layers, both snapshot refs of every sequence must be zero.
// Does NOT check generations against the live pool (PagePool::check does).
// Throws Failure(RT_INVALID_ARGUMENT) with a message naming the field and seq index.
void validate_plan(const OwnedPlan& plan, const ModelShape& model, const PoolShape& pool);

// Indices into plan.block_table of the pages sequence `seq` writes this step.
std::vector<uint32_t> written_block_slots(const OwnedPlan& plan, uint32_t seq, uint32_t page_tokens);

// Canonical little-endian serialization for receipts: every scalar field in
// declaration order, every vector length-prefixed (u64). Independent of
// struct padding and pointer values; identical plans give identical bytes.
std::vector<uint8_t> canonical_bytes(const OwnedPlan& plan);

}  // namespace rt

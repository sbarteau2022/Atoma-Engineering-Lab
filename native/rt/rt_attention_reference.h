// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_attention_reference.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// CPU reference for paged variable-length causal attention. PROPOSED.
// Owner: implemented in rt_attention_reference.cpp. This is the oracle the
// future Metal kernel (rt_paged_attention.metal) must match.
//
// Semantics (one attention layer):
//   q, out: [plan.tokens.size()][q_heads][head_dim], row-major, f32, where
//   kv_heads and head_dim are those of KV slot params.slot (ABI v2: per layer).
//   Query row r of sequence i (r in [0, query_len_i)) sits at absolute
//   position p = context_len_i + r and attends to positions [0, p] of that
//   sequence, read from its pages: position t lives in page
//   block_table[block_offset_i + t / page_tokens], slot t % page_tokens.
//   GQA: query head h reads kv head h / (q_heads / kv_heads); q_heads must be
//   a multiple of kv_heads (RT_INVALID_ARGUMENT otherwise).
//   Sliding window w > 0: attend to positions [max(0, p - w + 1), p].
//   Softmax(scale * q.k) over those positions, then weighted sum of v.
//
// Determinism contract: keys are reduced in ascending position order with a
// fixed algorithm (running max + sum, f32 accumulators, no threading inside a
// row), so a row's output depends only on its own sequence's data — never on
// which other sequences share the plan (batch invariance). Rows may be
// computed in any order.
#pragma once
#include "rt_page_pool.h"
#include "rt_plan_validator.h"

namespace rt {

struct AttentionParams {
    KvLayout layout;
    uint32_t slot = 0;     // KV slot (layout.slots index) this layer reads/writes
    uint32_t q_heads = 0;
    uint32_t window = 0;   // 0 = full causal
    float scale = 0.0f;    // usually 1/sqrt(head_dim)
};

void paged_attention_reference(const float* q, float* out, const AttentionParams& params,
                               const OwnedPlan& plan, const PagePool& pool);

// Writes K and V rows for every query token of the plan into its page slot
// (position context_len_i + r). k, v: [plan.tokens.size()][kv_heads][head_dim].
void write_kv_reference(const float* k, const float* v, const AttentionParams& params,
                        const OwnedPlan& plan, PagePool& pool);

}  // namespace rt

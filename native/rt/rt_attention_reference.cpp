// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_attention_reference.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// CPU reference for paged variable-length causal attention. PROPOSED.
// Implements rt_attention_reference.h. Evidence label: PROPOSED — first-draft
// oracle; not benchmarked, not compared against any real model.
//
// Reduction contract (the Metal kernel rt_paged_attention.metal mirrors it):
//   for one (query row, q head):
//     m = -inf, l = 0, acc[0..head_dim) = 0          (all f32)
//     for t = lo .. p ascending:
//       s = scale * dot(q, k_t)    (dot: f32, ascending d)
//       if s > m: c = exp(m - s); l *= c; acc[d] *= c; m = s
//       w = exp(s - m); l += w; acc[d] += w * v_t[d]
//     out[d] = acc[d] / l
// Nothing in a row reads another row's state, so the output of a row depends
// only on its own sequence's q/K/V (batch invariance).
#include "rt_attention_reference.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace rt {
namespace {

struct Checked {
    uint32_t kv_heads;
    uint32_t group;  // q_heads / kv_heads
    uint32_t head_dim;
    uint32_t page_tokens;
};

Checked check_params(const AttentionParams& p, const OwnedPlan& plan, uint64_t pool_page_floats) {
    const KvLayout& L = p.layout;
    if (p.slot >= L.slots.size())
        fail(RT_INVALID_ARGUMENT, "attention: KV slot " + std::to_string(p.slot) + " >= slot count " +
                                      std::to_string(L.slots.size()));
    const KvSlot& S = L.slots[p.slot];
    if (S.kv_heads == 0 || S.head_dim == 0 || L.page_tokens == 0 || p.q_heads == 0)
        fail(RT_INVALID_ARGUMENT, "attention: zero kv_heads/head_dim/page_tokens/q_heads");
    if (p.q_heads % S.kv_heads != 0)
        fail(RT_INVALID_ARGUMENT, "attention: q_heads " + std::to_string(p.q_heads) +
                                      " not a multiple of kv_heads " + std::to_string(S.kv_heads));
    if (pool_page_floats != L.page_floats())
        fail(RT_INVALID_ARGUMENT, "attention: pool page_floats does not match KvLayout");
    if (plan.cu_seqlens.size() != plan.seqs.size() + 1)
        fail(RT_INVALID_ARGUMENT, "attention: cu_seqlens size != seq_count + 1");
    if (!plan.seqs.empty() && plan.cu_seqlens.back() != plan.tokens.size())
        fail(RT_INVALID_ARGUMENT, "attention: cu_seqlens[seq_count] != token_count");
    // Defensive per-sequence bounds: every position a row may touch must map to
    // a block inside this sequence's own slice of the block table.
    for (size_t i = 0; i < plan.seqs.size(); ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        uint32_t b = plan.cu_seqlens[i], e = plan.cu_seqlens[i + 1];
        if (e < b || e - b != s.query_len)
            fail(RT_INVALID_ARGUMENT, "attention: query_len mismatch at seq " + std::to_string(i));
        uint64_t total = uint64_t(s.context_len) + s.query_len;
        uint64_t need = ceil_div(total, L.page_tokens);
        if (s.block_count < need)
            fail(RT_INVALID_ARGUMENT, "attention: block_count too small at seq " + std::to_string(i));
        if (uint64_t(s.block_offset) + s.block_count > plan.block_table.size())
            fail(RT_INVALID_ARGUMENT, "attention: block range out of table at seq " + std::to_string(i));
    }
    return Checked{S.kv_heads, p.q_heads / S.kv_heads, S.head_dim, L.page_tokens};
}

}  // namespace

void write_kv_reference(const float* k, const float* v, const AttentionParams& params,
                        const OwnedPlan& plan, PagePool& pool) {
    const Checked c = check_params(params, plan, pool.page_floats());
    const KvLayout& L = params.layout;
    const uint64_t row = uint64_t(c.kv_heads) * c.head_dim;
    for (size_t i = 0; i < plan.seqs.size(); ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        for (uint32_t r = 0; r < s.query_len; ++r) {
            const uint64_t tok = uint64_t(plan.cu_seqlens[i]) + r;
            const uint32_t pos = s.context_len + r;
            const rt_page_ref page = plan.block_table[s.block_offset + pos / c.page_tokens];
            const uint32_t slot = pos % c.page_tokens;
            float* base = pool.data(page);
            const float* ks = k + tok * row;
            const float* vs = v + tok * row;
            for (uint32_t h = 0; h < c.kv_heads; ++h) {
                float* kd = base + L.offset(params.slot, 0, slot, h);
                float* vd = base + L.offset(params.slot, 1, slot, h);
                for (uint32_t d = 0; d < c.head_dim; ++d) {
                    kd[d] = ks[uint64_t(h) * c.head_dim + d];
                    vd[d] = vs[uint64_t(h) * c.head_dim + d];
                }
            }
        }
    }
}

void paged_attention_reference(const float* q, float* out, const AttentionParams& params,
                               const OwnedPlan& plan, const PagePool& pool) {
    const Checked c = check_params(params, plan, pool.page_floats());
    const KvLayout& L = params.layout;
    const uint32_t q_heads = params.q_heads;
    const uint64_t qrow = uint64_t(q_heads) * c.head_dim;
    std::vector<float> acc(c.head_dim);

    for (size_t i = 0; i < plan.seqs.size(); ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        for (uint32_t r = 0; r < s.query_len; ++r) {
            const uint64_t tok = uint64_t(plan.cu_seqlens[i]) + r;
            const uint32_t p = s.context_len + r;
            const uint32_t lo =
                (params.window > 0 && p + 1 > params.window) ? p + 1 - params.window : 0u;
            for (uint32_t h = 0; h < q_heads; ++h) {
                const uint32_t kvh = h / c.group;
                const float* qv = q + tok * qrow + uint64_t(h) * c.head_dim;
                float m = -std::numeric_limits<float>::infinity();
                float l = 0.0f;
                for (uint32_t d = 0; d < c.head_dim; ++d) acc[d] = 0.0f;

                for (uint32_t t = lo; t <= p; ++t) {  // ascending key order, fixed
                    const rt_page_ref page = plan.block_table[s.block_offset + t / c.page_tokens];
                    const uint32_t slot = t % c.page_tokens;
                    const float* base = pool.data(page);
                    const float* kv = base + L.offset(params.slot, 0, slot, kvh);
                    const float* vv = base + L.offset(params.slot, 1, slot, kvh);
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < c.head_dim; ++d) dot += qv[d] * kv[d];
                    const float sc = params.scale * dot;
                    if (sc > m) {
                        const float corr = std::exp(m - sc);  // exp(-inf) == 0 on first key
                        l *= corr;
                        for (uint32_t d = 0; d < c.head_dim; ++d) acc[d] *= corr;
                        m = sc;
                    }
                    const float w = std::exp(sc - m);
                    l += w;
                    for (uint32_t d = 0; d < c.head_dim; ++d) acc[d] += w * vv[d];
                }
                float* o = out + tok * qrow + uint64_t(h) * c.head_dim;
                for (uint32_t d = 0; d < c.head_dim; ++d) o[d] = acc[d] / l;
            }
        }
    }
}

}  // namespace rt

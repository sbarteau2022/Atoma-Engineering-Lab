// COMPONENT-TESTED on Apple M5 Pro against rt_attention_reference.cpp (native/rt/tests/run_metal_tests.sh);
// not built by build.rs, not used by any executor yet. ABI v2: per-layer KV slot geometry.
//
// Paged variable-length causal attention (one attention layer), Metal Shading
// Language skeleton for the next stage. Mirrors rt::paged_attention_reference:
//   - q, out: [total_q][q_heads][head_dim] f32, all scheduled query tokens packed.
//   - One threadgroup per (query token, q head): grid = (total_q, q_heads),
//     threads_per_threadgroup.x = head_dim (one thread per output dim).
//   - The owning sequence is found by binary search over cu_seqlens (the
//     vllm-metal varlen approach).
//   - K/V are read through the sequence's block table:
//       position t -> page block_table[block_offset[seq] + t / page_tokens],
//       slot t % page_tokens, float offset per KvLayout::offset (rt_internal.h):
//       layer_base + ((kv * page_tokens + slot) * kv_heads + head) * head_dim,
//       where layer_base, kv_heads and head_dim are this layer's KV slot (ABI v2).
//   - Keys are visited sequentially in ascending position order with the same
//     online softmax (running max m, running sum l, f32) as the CPU reference.
//     Each thread computes the full q.k dot product itself in ascending d
//     (redundant across the threadgroup, but it keeps the reference reduction
//     order exactly; no tree reduction), then updates only its own acc[d].
//   - Numerical equivalence to the CPU reference is NOT established. It needs
//     at least: fast-math disabled, precise exp, and a qualification run.
#include <metal_stdlib>
using namespace metal;

struct RtPagedAttentionParams {
    uint  seq_count;
    uint  total_q;
    uint  q_heads;
    uint  kv_heads;          // q_heads % kv_heads == 0 (checked on host)
    uint  head_dim;          // == threads_per_threadgroup.x
    uint  page_tokens;
    uint  window;            // 0 = full causal
    float scale;             // per layer (ABI v2 attn_scale)
    ulong page_floats;       // KvLayout::page_floats()
    ulong layer_base;        // KvSlot::base of this layer's KV slot
};

// Pages are addressed by index into one contiguous pool buffer; the host
// passes page indices only (generations are checked on the host before
// encode, never on the GPU).
static inline ulong rt_kv_offset(constant RtPagedAttentionParams& p, uint kv, uint slot, uint head) {
    return p.layer_base + ((ulong(kv) * p.page_tokens + slot) * p.kv_heads + head) * p.head_dim;
}

// Largest i with cu_seqlens[i] <= token, i in [0, seq_count). cu_seqlens has
// seq_count + 1 non-decreasing entries; sequences with query_len >= 1 only.
static inline uint rt_find_seq(device const uint* cu_seqlens, uint seq_count, uint token) {
    uint lo = 0, hi = seq_count;  // invariant: cu_seqlens[lo] <= token < cu_seqlens[hi]
    while (hi - lo > 1) {
        uint mid = lo + (hi - lo) / 2;
        if (cu_seqlens[mid] <= token) lo = mid; else hi = mid;
    }
    return lo;
}

kernel void rt_paged_varlen_attention(
    device const float*  q             [[buffer(0)]],   // [total_q][q_heads][head_dim]
    device float*        out           [[buffer(1)]],   // [total_q][q_heads][head_dim]
    device const float*  kv_pool       [[buffer(2)]],   // page_count * page_floats
    device const uint*   block_table   [[buffer(3)]],   // page indices
    device const uint*   cu_seqlens    [[buffer(4)]],   // seq_count + 1
    device const uint*   context_len   [[buffer(5)]],   // per sequence
    device const uint*   block_offset  [[buffer(6)]],   // per sequence, into block_table
    constant RtPagedAttentionParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  d      [[thread_index_in_threadgroup]])
{
    const uint token = tg_pos.x;
    const uint h     = tg_pos.y;
    if (token >= p.total_q || h >= p.q_heads || d >= p.head_dim) return;

    const uint seq   = rt_find_seq(cu_seqlens, p.seq_count, token);
    const uint r     = token - cu_seqlens[seq];
    const uint pos   = context_len[seq] + r;               // absolute position
    const uint lo    = (p.window > 0 && pos + 1 > p.window) ? pos + 1 - p.window : 0u;
    const uint group = p.q_heads / p.kv_heads;
    const uint kvh   = h / group;                           // GQA mapping
    const uint boff  = block_offset[seq];

    device const float* qv = q + (ulong(token) * p.q_heads + h) * p.head_dim;

    float m   = -INFINITY;
    float l   = 0.0f;
    float acc = 0.0f;

    for (uint t = lo; t <= pos; ++t) {                     // ascending, sequential
        const uint page = block_table[boff + t / p.page_tokens];
        const uint slot = t % p.page_tokens;
        device const float* base = kv_pool + ulong(page) * p.page_floats;
        device const float* kv = base + rt_kv_offset(p, 0u, slot, kvh);
        device const float* vv = base + rt_kv_offset(p, 1u, slot, kvh);

        float dot = 0.0f;                                   // ascending d, every thread
        for (uint j = 0; j < p.head_dim; ++j) dot += qv[j] * kv[j];
        const float sc = p.scale * dot;

        if (sc > m) {
            const float corr = precise::exp(m - sc);        // 0 on the first key
            l   *= corr;
            acc *= corr;
            m    = sc;
        }
        const float w = precise::exp(sc - m);
        l   += w;
        acc += w * vv[d];
    }
    out[(ulong(token) * p.q_heads + h) * p.head_dim + d] = acc / l;
}

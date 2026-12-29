// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_reference_executor.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Deterministic CPU toy-model executor (RT_EXECUTOR_REFERENCE), ABI v2.
// PROPOSED. Implements make_reference_executor, model_shape, kv_layout and
// validate_model from rt_executor.h. A test oracle for scheduling, paging and
// positional behaviour only: it is not a language model and says nothing
// about the numerics of any real checkpoint.
//
// Fixed choices (pinned by tests):
//  - Hash: h0 = splitmix64(domain); h_{n+1} = splitmix64(h_n ^ field_n);
//    value = ((h_last >> 40) * 2^-24) * 2 - 1, in [-1, 1).
//    Domains: 1 q, 2 k, 3 v (token, position, model layer, head, dim);
//    4 gated-delta drive, 7 Mamba2 drive (token, model layer, state index);
//    5 attention unembedding (v, model layer, head, dim); 6 state
//    unembedding (v, state index).
//  - Every attention layer uses its own q_heads/kv_heads/head_dim, window,
//    attn_scale and position scheme (rt_position.h). A layer with
//    kv_source >= 0 computes only q and reads its source layer's pages.
//  - Recurrent state: each GATED_DELTA / MAMBA2 layer owns state_bytes/4
//    consecutive floats, in model order; per token
//    s <- decay * s + drive, decay 0.5 (gated delta) or 0.75 (Mamba2).
//  - MLP_ONLY layers have no mixer and contribute nothing to the toy logits
//    (the toy has no hidden stream for an MLP to act on).
//  - Logit accumulation in f32: attention layers ascending (heads, dims
//    ascending), then state indices ascending.
//  - Drafts (One Mind addition, packet B1-LANE, ONE_MIND.md 8.4.15): a step
//    of one query token after context may carry draft_count = D > 0 drafts.
//    The query and the drafts run as 1 + D rows of one pass; row j is the
//    row a solo step of the query, then drafts 1..j, would compute (every
//    row reads only its own and earlier positions, in the same order), so its
//    logits and token have the bits of that solo step. Token y_j is sampled
//    at position context_len + j; draft j + 1 is accepted iff it equals y_j,
//    and the step returns y_0..y_a (a accepted drafts and one more). The K/V
//    bytes of the rejected rows are put back as they were before the step
//    and snapshot_out holds the state after row a, so nothing of a rejected
//    row stays. Any other step shape with drafts is refused per sequence
//    (RT_UNSUPPORTED), as the source refused every draft.
//  - Seeded sampling: probabilities in f64 over logits / temperature; order by
//    (logit desc, index asc); keep top_k (0 = all); then the shortest prefix
//    whose mass reaches top_p (top_p in (0, 1]; 1 disables); draw
//    u = (splitmix64(seed ^ seq_id * 0x9E3779B97F4A7C15 ^ position) >> 11) * 2^-53
//    with position = absolute position of the sequence's last query row.
#include "rt_executor.h"
#include "rt_attention_reference.h"
#include "rt_position.h"
#include "rt_tops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace rt {
namespace {

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kMaxFloatsPerToken = 1ull << 20;

inline uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + kGolden;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline float to_unit(uint64_t x) {
    return float(double(x >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
}

template <class... T>
inline float hashv(uint64_t domain, T... fields) {
    uint64_t h = splitmix64(domain);
    ((h = splitmix64(h ^ uint64_t(fields))), ...);
    return to_unit(h);
}

bool is_attention(uint32_t kind) {
    return kind == RT_LAYER_FULL_ATTENTION || kind == RT_LAYER_SLIDING_ATTENTION;
}
bool is_recurrent(uint32_t kind) { return kind == RT_LAYER_GATED_DELTA || kind == RT_LAYER_MAMBA2; }

void check_layers_ptr(const rt_model_desc& m) {
    if (m.layer_count > 0 && m.layers == nullptr)
        fail(RT_INVALID_ARGUMENT, "model: layers is NULL with layer_count > 0");
}

class ReferenceExecutor final : public Executor {
public:
    ReferenceExecutor(const rt_model_desc& m, uint32_t page_tokens) {
        validate_model(m);
        if (page_tokens == 0) fail(RT_INVALID_ARGUMENT, "reference executor: page_tokens == 0");
        if (m.vocab_size > 4096) fail(RT_UNSUPPORTED, Diag("reference executor: vocab_size above the CPU oracle limit").kv("got", m.vocab_size).kv("max", 4096));
        if (m.recurrent_state_bytes / 4 > kMaxFloatsPerToken * 64)
            fail(RT_UNSUPPORTED, Diag("reference executor: recurrent state above the CPU oracle limit")
                                     .kv("state_floats", m.recurrent_state_bytes / 4)
                                     .kv("max", kMaxFloatsPerToken * 64));
        layers_.assign(m.layers, m.layers + m.layer_count);
        for (uint32_t i = 0; i < m.layer_count; ++i) {
            const rt_layer_desc& L = layers_[i];
            const char* const what = "reference executor: q/k/v floats per token";
            const uint64_t floats = checked_mul(uint64_t(L.q_heads) + 2ull * L.kv_heads, L.head_dim, what);
            if (is_attention(L.kind) && floats > kMaxFloatsPerToken)
                fail(RT_UNSUPPORTED, Diag("reference executor: q/k/v floats per token above the CPU oracle limit")
                                         .kv("layer", i)
                                         .kv("got", floats)
                                         .kv("max", kMaxFloatsPerToken));
        }
        if (m.tppe) tppe_ = std::make_unique<TppeTable>(*m.tppe);
        vocab_ = m.vocab_size;
        layout_ = kv_layout(m, page_tokens);
        snapshot_floats_ = m.recurrent_state_bytes / 4;
        uint64_t off = 0;
        for (const rt_layer_desc& L : layers_) {
            state_off_.push_back(off);
            off += L.state_bytes / 4;
        }
    }

    uint32_t determinism_modes() const override { return RT_MODE_DETERMINISTIC | RT_MODE_FAST; }
    void set_tops(bool on) override {
        if (on && vocab_ < RT_TOP_LAST)
            fail(RT_UNSUPPORTED, Diag("reference executor: the vocabulary is smaller than the ranks asked for")
                                     .kv("vocab", vocab_)
                                     .kv("ranks", RT_TOP_LAST));
        tops_ = on;
    }
    uint64_t page_floats() const override { return layout_.page_floats(); }
    uint64_t snapshot_floats() const override { return snapshot_floats_; }

    void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                 ExecOutput& out) override {
        const size_t n = plan.seqs.size();
        if (plan.cu_seqlens.size() != n + 1)
            fail(RT_INVALID_ARGUMENT, Diag("reference executor: plan.cu_seqlens has the wrong length")
                                          .kv("got", plan.cu_seqlens.size())
                                          .kv("expected", n + 1));
        const bool recurrent = snapshot_floats_ > 0;
        if (recurrent && snapshots.floats_per_snapshot() != snapshot_floats_)
            fail(RT_INVALID_ARGUMENT, Diag("reference executor: snapshot store size does not match the model")
                                          .kv("store_floats", snapshots.floats_per_snapshot())
                                          .kv("model_floats", snapshot_floats_));

        out.gpu_ns = 0;
        out.seqs.assign(n, SeqOutput{});
        for (size_t i = 0; i < n; ++i) {
            out.seqs[i].seq_id = plan.seqs[i].seq_id;
            out.seqs[i].snapshot_out = plan.seqs[i].snapshot_out;
            out.seqs[i].status = seq_precheck(plan.seqs[i], recurrent, out.seqs[i].error);
        }

        // Sub-plan of the sequences that run (rows are independent, so dropping
        // failed sequences cannot change the others' results).
        OwnedPlan sub;
        sub.mode = plan.mode;
        sub.plan_id = plan.plan_id;
        sub.block_table = plan.block_table;
        sub.cu_seqlens.push_back(0);
        std::vector<size_t> orig;
        for (size_t i = 0; i < n; ++i) {
            if (out.seqs[i].status != RT_OK) continue;
            const uint32_t b = plan.cu_seqlens[i], e = plan.cu_seqlens[i + 1];
            if (e < b || e > plan.tokens.size() || e - b != plan.seqs[i].query_len || e == b) {
                out.seqs[i].status = RT_INVALID_ARGUMENT;
                out.seqs[i].error = Diag("reference executor: token range does not match query_len")
                                        .kv("cu_begin", b)
                                        .kv("cu_end", e)
                                        .kv("plan_tokens", plan.tokens.size())
                                        .kv("query_len", plan.seqs[i].query_len);
                continue;
            }
            const rt_seq_plan& ps = plan.seqs[i];
            if (ps.emit_logits >= 2) {
                out.seqs[i].status = RT_UNSUPPORTED;
                out.seqs[i].error = Diag("reference executor: it has no hidden state to return (emit_logits " +
                                         std::to_string(ps.emit_logits) + ")")
                                        .kv("seq_id", ps.seq_id);
                continue;
            }
            if (ps.draft_count > 0 && uint64_t(ps.draft_offset) + ps.draft_count > plan.draft_tokens.size()) {
                out.seqs[i].status = RT_INVALID_ARGUMENT;
                out.seqs[i].error = Diag("reference executor: the draft range is outside draft_tokens")
                                        .kv("draft_offset", ps.draft_offset)
                                        .kv("draft_count", ps.draft_count)
                                        .kv("draft_tokens", plan.draft_tokens.size());
                continue;
            }
            sub.seqs.push_back(ps);
            sub.tokens.insert(sub.tokens.end(), plan.tokens.begin() + b, plan.tokens.begin() + e);
            if (ps.draft_count > 0) {
                // The drafts are rows of this pass after the query token.
                sub.seqs.back().query_len += ps.draft_count;
                sub.tokens.insert(sub.tokens.end(), plan.draft_tokens.begin() + ps.draft_offset,
                                  plan.draft_tokens.begin() + ps.draft_offset + ps.draft_count);
            }
            sub.cu_seqlens.push_back(uint32_t(sub.tokens.size()));
            orig.push_back(i);
        }
        const size_t S = sub.seqs.size();
        if (S == 0) return;
        const uint64_t T = sub.tokens.size();

        // The K/V bytes of every position a draft row will write, as they are
        // before the step, so a rejected row can be put back (bitwise rollback).
        std::vector<std::vector<std::vector<float>>> saved(S);
        for (size_t i = 0; i < S; ++i) {
            const rt_seq_plan& ps = plan.seqs[orig[i]];
            if (ps.draft_count == 0) continue;
            const uint32_t P = layout_.page_tokens;
            const uint32_t first = (ps.context_len + 1) / P;
            const uint32_t last = (ps.context_len + ps.draft_count) / P;
            for (uint32_t blk = first; blk <= last; ++blk) {
                const float* src = static_cast<const PagePool&>(pages).data(sub.block_table[ps.block_offset + blk]);
                saved[i].emplace_back(src, src + layout_.page_floats());
            }
        }

        // --- Attention layers, model order (a KV-sharing layer follows its source).
        // last[i][layer] = that layer's output row for sequence i's last query.
        std::vector<std::vector<std::vector<float>>> last(S, std::vector<std::vector<float>>(layers_.size()));
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            const rt_layer_desc& L = layers_[li];
            if (!is_attention(L.kind)) continue;
            const bool own_kv = L.kv_source < 0;
            const uint64_t qrow = uint64_t(L.q_heads) * L.head_dim;
            const uint64_t kvrow = uint64_t(L.kv_heads) * L.head_dim;
            std::vector<float> q(T * qrow), att(T * qrow), k, v;
            if (own_kv) {
                k.resize(T * kvrow);
                v.resize(T * kvrow);
            }
            for (size_t i = 0; i < S; ++i) {
                const rt_seq_plan& s = sub.seqs[i];
                for (uint32_t r = 0; r < s.query_len; ++r) {
                    const uint64_t tok = uint64_t(sub.cu_seqlens[i]) + r;
                    const uint64_t id = sub.tokens[tok];
                    const uint32_t pos = s.context_len + r;
                    float* qd = &q[tok * qrow];
                    for (uint32_t h = 0; h < L.q_heads; ++h) {
                        for (uint32_t d = 0; d < L.head_dim; ++d)
                            qd[uint64_t(h) * L.head_dim + d] = hashv(1, id, pos, li, h, d);
                        apply_position(qd + uint64_t(h) * L.head_dim, L, pos, tppe_.get());
                    }
                    if (own_kv) {
                        float* kd = &k[tok * kvrow];
                        float* vd = &v[tok * kvrow];
                        for (uint32_t h = 0; h < L.kv_heads; ++h) {
                            for (uint32_t d = 0; d < L.head_dim; ++d) {
                                kd[uint64_t(h) * L.head_dim + d] = hashv(2, id, pos, li, h, d);
                                vd[uint64_t(h) * L.head_dim + d] = hashv(3, id, pos, li, h, d);
                            }
                            apply_position(kd + uint64_t(h) * L.head_dim, L, pos, tppe_.get());
                        }
                    }
                }
            }
            AttentionParams ap;
            ap.layout = layout_;
            ap.slot = uint32_t(layout_.layer_slot[li]);
            ap.q_heads = L.q_heads;
            ap.window = L.kind == RT_LAYER_SLIDING_ATTENTION ? L.window : 0u;
            ap.scale = L.attn_scale;
            if (own_kv) write_kv_reference(k.data(), v.data(), ap, sub, pages);
            paged_attention_reference(q.data(), att.data(), ap, sub, pages);
            for (size_t i = 0; i < S; ++i) {
                // A drafted sequence keeps every row from its query token on
                // (1 + D rows); any other keeps its last row.
                const uint64_t rows = 1ull + plan.seqs[orig[i]].draft_count;
                const uint64_t lt = uint64_t(sub.cu_seqlens[i + 1]) - rows;
                last[i][li].assign(att.begin() + lt * qrow, att.begin() + (lt + rows) * qrow);
            }
        }

        // --- Recurrent layers token by token, logits, sampling -----------------
        for (size_t i = 0; i < S; ++i) {
            const rt_seq_plan& s = sub.seqs[i];
            const uint32_t D = plan.seqs[orig[i]].draft_count;
            // states[j]: the state after row (query_len - 1 - D) + j, j = 0..D.
            std::vector<std::vector<float>> states(1u + D);
            if (recurrent) {
                float* so = snapshots.data(s.snapshot_out);
                if (s.snapshot_in.generation != 0) {
                    const float* si = static_cast<const SnapshotStore&>(snapshots).data(s.snapshot_in);
                    std::memmove(so, si, snapshot_floats_ * sizeof(float));
                } else {
                    std::fill(so, so + snapshot_floats_, 0.0f);
                }
                for (uint32_t r = 0; r < s.query_len; ++r) {
                    const uint64_t id = sub.tokens[uint64_t(sub.cu_seqlens[i]) + r];
                    for (uint32_t li = 0; li < layers_.size(); ++li) {
                        const rt_layer_desc& L = layers_[li];
                        if (!is_recurrent(L.kind)) continue;
                        const bool mamba = L.kind == RT_LAYER_MAMBA2;
                        const float decay = mamba ? 0.75f : 0.5f;
                        const uint64_t b = state_off_[li], e = b + L.state_bytes / 4;
                        for (uint64_t j = b; j < e; ++j)
                            so[j] = decay * so[j] + hashv(mamba ? 7 : 4, id, li, j);
                    }
                    if (r + 1 + D >= s.query_len) states[r + 1 + D - s.query_len].assign(so, so + snapshot_floats_);
                }
                // Packet STATE-ADD: a step of one token says what it added, the floats summed into the decayed state.
                if (plan.seqs[orig[i]].query_len == 1 && D == 0) {
                    StateUpdate added;
                    added.reserve(snapshot_floats_ * sizeof(float));
                    const uint64_t id = sub.tokens[uint64_t(sub.cu_seqlens[i])];
                    for (uint32_t li = 0; li < layers_.size(); ++li) {
                        if (!is_recurrent(layers_[li].kind)) continue;
                        const int salt = layers_[li].kind == RT_LAYER_MAMBA2 ? 7 : 4;
                        for (uint64_t j = state_off_[li], e = j + layers_[li].state_bytes / 4; j < e; ++j) {
                            const float f = hashv(salt, id, li, j);
                            const auto* b = reinterpret_cast<const uint8_t*>(&f);
                            added.insert(added.end(), b, b + sizeof f);
                        }
                    }
                    snapshots.set_update(s.snapshot_out.index, std::move(added));
                }
            }
            SeqOutput& so = out.seqs[orig[i]];
            so.tokens.clear();
            so.logits.clear();
            so.top_ids.clear();
            uint32_t accepted = 0;
            int32_t st = RT_OK;
            for (uint32_t j = 0; j <= D; ++j) {
                std::vector<float> logits = logits_of(last[i], j, states[j]);
                const uint32_t position = s.context_len + s.query_len - 1 - D + j;
                // A row with a non-finite logit is refused, not sampled: NaN breaks the order the seeded sort needs
                // and pins the greedy argmax (outside audit 2026-12-19; rt_sampling.h check_logits is the same rule).
                size_t bad = 0;
                if (!logits_finite(logits, bad)) {
                    st = RT_INTERNAL;
                    so.error = Diag("reference executor: a logit row is empty or holds a non-finite value and is "
                                    "not sampled")
                                   .kv("seq_id", s.seq_id)
                                   .kv("row", j)
                                   .kv("index", uint64_t(bad))
                                   .kv("vocab", uint64_t(logits.size()));
                    break;
                }
                const uint32_t tok = sample(logits, s.sample, s.seq_id, position, st);
                if (st != RT_OK) break;
                // The rows after the first rejected draft are computed too, and
                // their logits are returned (rt_abi.h), but not their tokens.
                if (s.emit_logits) so.logits.insert(so.logits.end(), logits.begin(), logits.end());
                if (so.tokens.size() == accepted) {
                    so.tokens.push_back(tok);
                    if (tops_ && s.sample.kind == RT_SAMPLE_GREEDY) {
                        so.top_last = top_ids<RT_TOP_LAST>(logits.data(), logits.size());
                        so.top_ids.insert(so.top_ids.end(), so.top_last.begin(), so.top_last.begin() + RT_TOP_IDS);
                        so.top_odds = top_odds(logits.data(), so.top_last, log_sum_exp(logits.data(), logits.size()));
                    }
                    if (j < D && tok == plan.draft_tokens[plan.seqs[orig[i]].draft_offset + j]) ++accepted;
                }
            }
            so.status = st;
            if (st != RT_OK) {
                so.tokens.clear();
                so.logits.clear();
                so.top_ids.clear();
                continue;
            }
            so.accepted_drafts = accepted;
            if (D > 0) {
                if (recurrent) {
                    float* sop = snapshots.data(s.snapshot_out);
                    std::memcpy(sop, states[accepted].data(), snapshot_floats_ * sizeof(float));
                }
                restore_rejected(plan.seqs[orig[i]], accepted, saved[i], sub.block_table, pages);
            }
        }
    }

private:
    // Returns the sequence status and, on refusal, says why in `why`.
    int32_t seq_precheck(const rt_seq_plan& s, bool recurrent, std::string& why) const {
        if (s.draft_count > 0 && (s.query_len != 1 || s.context_len == 0)) {
            // The verify pass follows a prefill and has one token of its own,
            // as on the MLX executor's verify arm (rt_abi.h RT_MLX_ARM_VERIFY).
            why = Diag("reference executor: speculative drafts are not implemented by the CPU oracle for this step: "
                       "drafts are verified after one query token with context")
                      .kv("draft_count", s.draft_count)
                      .kv("query_len", s.query_len)
                      .kv("context_len", s.context_len);
            return RT_UNSUPPORTED;
        }
        if (s.query_len == 0) {
            why = "reference executor: query_len must be >= 1 (got=0)";
            return RT_INVALID_ARGUMENT;
        }
        if (recurrent && s.snapshot_out.generation == 0) {
            why = Diag("reference executor: model has recurrent layers, so snapshot_out is required")
                      .kv("snapshot_out.index", s.snapshot_out.index)
                      .kv("snapshot_out.generation", 0);
            return RT_INVALID_ARGUMENT;
        }
        if (s.sample.kind == RT_SAMPLE_GREEDY) return RT_OK;
        if (s.sample.kind != RT_SAMPLE_SEEDED) {
            why = Diag("reference executor: unknown sample.kind").kv("got", s.sample.kind).kv("known", "0=GREEDY,1=SEEDED");
            return RT_INVALID_ARGUMENT;
        }
        if (!(s.sample.temperature > 0.0f) || !std::isfinite(s.sample.temperature)) {
            why = Diag("reference executor: seeded sampling needs a finite temperature > 0")
                      .kv("got", s.sample.temperature);
            return RT_INVALID_ARGUMENT;
        }
        if (!(s.sample.top_p > 0.0f && s.sample.top_p <= 1.0f)) {
            why = Diag("reference executor: seeded sampling needs 0 < top_p <= 1").kv("got", s.sample.top_p);
            return RT_INVALID_ARGUMENT;
        }
        return RT_OK;
    }

    // The logits of row `j` of a sequence's kept attention rows (one row per
    // attention layer, q_heads * head_dim floats a row) and the state after
    // that row. Accumulation order: attention layers ascending (heads, dims
    // ascending), then state indices ascending, in f32.
    std::vector<float> logits_of(const std::vector<std::vector<float>>& rows, uint32_t j,
                                 const std::vector<float>& state) const {
        std::vector<float> logits(vocab_);
        for (uint32_t vtok = 0; vtok < vocab_; ++vtok) {
            float acc = 0.0f;
            for (uint32_t li = 0; li < layers_.size(); ++li) {
                const rt_layer_desc& L = layers_[li];
                if (!is_attention(L.kind)) continue;
                const uint64_t qrow = uint64_t(L.q_heads) * L.head_dim;
                const float* row = rows[li].data() + uint64_t(j) * qrow;
                for (uint32_t h = 0; h < L.q_heads; ++h)
                    for (uint32_t d = 0; d < L.head_dim; ++d)
                        acc += row[uint64_t(h) * L.head_dim + d] * hashv(5, vtok, li, h, d);
            }
            for (uint64_t k = 0; k < state.size(); ++k) acc += state[k] * hashv(6, vtok, k);
            logits[vtok] = acc;
        }
        return logits;
    }

    // Puts back, for every KV-owning attention layer, the K/V bytes of the
    // positions of the rejected draft rows, [context_len + 1 + accepted,
    // context_len + 1 + draft_count), from `saved` (the pages from the one
    // holding position context_len + 1 on, copied before the step).
    void restore_rejected(const rt_seq_plan& s, uint32_t accepted, const std::vector<std::vector<float>>& saved,
                          const std::vector<rt_page_ref>& block_table, PagePool& pages) const {
        const uint32_t P = layout_.page_tokens;
        const uint32_t first_block = (s.context_len + 1) / P;
        for (uint32_t pos = s.context_len + 1 + accepted; pos < s.context_len + 1 + s.draft_count; ++pos) {
            const uint32_t blk = pos / P, slot = pos % P;
            if (blk < first_block || blk - first_block >= saved.size())
                fail(RT_INTERNAL, Diag("reference executor: a rejected draft row lies outside the pages saved before the step")
                                      .kv("position", pos)
                                      .kv("block", blk)
                                      .kv("first_saved_block", first_block)
                                      .kv("saved_blocks", saved.size()));
            const std::vector<float>& before = saved[blk - first_block];
            float* base = pages.data(block_table[s.block_offset + blk]);
            for (uint32_t si = 0; si < layout_.slots.size(); ++si) {
                const KvSlot& ks = layout_.slots[si];
                for (uint32_t kv = 0; kv < 2; ++kv)
                    for (uint32_t h = 0; h < ks.kv_heads; ++h) {
                        const uint64_t off = layout_.offset(si, kv, slot, h);
                        std::memcpy(base + off, before.data() + off, ks.head_dim * sizeof(float));
                    }
            }
        }
    }

    static bool logits_finite(const std::vector<float>& logits, size_t& at) {
        at = 0;
        if (logits.empty()) return false;
        for (size_t i = 0; i < logits.size(); ++i)
            if (!std::isfinite(logits[i])) {
                at = i;
                return false;
            }
        return true;
    }

    // `logits` passed logits_finite.
    uint32_t sample(const std::vector<float>& logits, const rt_sample_spec& sp, uint64_t seq_id,
                    uint32_t position, int32_t& status) const {
        status = RT_OK;
        const uint32_t V = uint32_t(logits.size());
        if (sp.kind == RT_SAMPLE_GREEDY) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < V; ++i)
                if (logits[i] > logits[best]) best = i;  // strict: lowest index wins ties
            return best;
        }
        std::vector<uint32_t> idx(V);
        for (uint32_t i = 0; i < V; ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(),
                         [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        uint32_t keep = (sp.top_k == 0 || sp.top_k > V) ? V : sp.top_k;
        const double t = sp.temperature;
        const double mx = double(logits[idx[0]]) / t;
        std::vector<double> p(keep);
        double z = 0.0;
        for (uint32_t i = 0; i < keep; ++i) z += (p[i] = std::exp(double(logits[idx[i]]) / t - mx));
        if (sp.top_p < 1.0f) {
            double cum = 0.0;
            uint32_t k2 = keep;
            for (uint32_t i = 0; i < keep; ++i) {
                cum += p[i];
                if (cum >= double(sp.top_p) * z) { k2 = i + 1; break; }
            }
            keep = k2;
        }
        double zk = 0.0;
        for (uint32_t i = 0; i < keep; ++i) zk += p[i];
        const uint64_t r = splitmix64(sp.seed ^ (seq_id * kGolden) ^ uint64_t(position));
        const double u = double(r >> 11) * (1.0 / 9007199254740992.0) * zk;
        double cum = 0.0;
        for (uint32_t i = 0; i < keep; ++i) {
            cum += p[i];
            if (u < cum) return idx[i];
        }
        return idx[keep - 1];
    }

    std::vector<rt_layer_desc> layers_;
    std::unique_ptr<TppeTable> tppe_;
    uint32_t vocab_ = 0;
    bool tops_ = false;  // rt_engine_set_tops
    KvLayout layout_;
    uint64_t snapshot_floats_ = 0;
    std::vector<uint64_t> state_off_;
};

}  // namespace

// Packet MC-1. Here, beside validate_model, because every build and every test that checks a model links this
// file.
namespace {

const char* norm_role_name(uint32_t role) {
    switch (role) {
        case RT_NORM_ROLE_INPUT: return "input";
        case RT_NORM_ROLE_POST_ATTENTION: return "post_attention";
        case RT_NORM_ROLE_FINAL: return "final";
        case RT_NORM_ROLE_Q: return "q";
        case RT_NORM_ROLE_K: return "k";
        case RT_NORM_ROLE_GATED: return "gated";
        default: return "unknown";
    }
}

void check_activation(const char* field, uint32_t code) {
    if (code != RT_ACT_SILU)
        fail(RT_INVALID_ARGUMENT, Diag(std::string("conventions.") + field + ": unknown activation code")
                                      .kv("got", code)
                                      .kv("known", "1=SILU"));
}

void check_absent(const char* field, uint32_t got) {
    if (got != 0)
        fail(RT_INVALID_ARGUMENT,
             Diag(std::string("conventions.") + field + ": the weights state no gated-delta layer, so this must be 0")
                 .kv("got", got)
                 .kv("weights.gd_key_heads", 0));
}

}  // namespace

void validate_weight_conventions(const rt_weights_desc& w, const rt_weight_conventions& c) {
    if (c.abi_version != RT_ABI_VERSION)
        fail(RT_INVALID_ARGUMENT, Diag("conventions.abi_version: not this header's version")
                                      .kv("got", c.abi_version)
                                      .kv("need", RT_ABI_VERSION));
    check_activation("ffn_activation", c.ffn_activation);
    if (w.gd_key_heads != 0) {
        check_activation("gd_conv_activation", c.gd_conv_activation);
        check_activation("gd_gate_activation", c.gd_gate_activation);
        if (c.gd_conv_layout != RT_CONV_LAYOUT_CHANNEL_KERNEL && c.gd_conv_layout != RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL)
            fail(RT_INVALID_ARGUMENT, Diag("conventions.gd_conv_layout: unknown layout code")
                                          .kv("got", c.gd_conv_layout)
                                          .kv("known", "1=CHANNEL_KERNEL,2=CHANNEL_ONE_KERNEL"));
        if (!(std::isfinite(c.gd_l2_eps) && c.gd_l2_eps > 0.0f))
            fail(RT_INVALID_ARGUMENT,
                 Diag("conventions.gd_l2_eps: not a positive finite number").kv("got", double(c.gd_l2_eps)));
    } else {
        check_absent("gd_conv_activation", c.gd_conv_activation);
        check_absent("gd_gate_activation", c.gd_gate_activation);
        check_absent("gd_conv_layout", c.gd_conv_layout);
        if (c.gd_l2_eps != 0.0f)
            fail(RT_INVALID_ARGUMENT, Diag("conventions.gd_l2_eps: the weights state no gated-delta layer, so this "
                                           "must be 0")
                                          .kv("got", double(c.gd_l2_eps)));
    }
    for (uint32_t r = 0; r < RT_NORM_ROLE_COUNT; ++r) {
        const float off = c.norm_offset[r];
        if (!std::isfinite(off))
            fail(RT_INVALID_ARGUMENT, Diag("conventions.norm_offset: not a finite number")
                                          .kv("role", norm_role_name(r))
                                          .kv("got", double(off)));
        const bool absent = (r == RT_NORM_ROLE_GATED && w.gd_key_heads == 0) ||
                            ((r == RT_NORM_ROLE_Q || r == RT_NORM_ROLE_K) && w.attn_qk_norm == 0);
        if (absent && off != 0.0f)
            fail(RT_INVALID_ARGUMENT, Diag("conventions.norm_offset: the weights have no tensor of this role, so its "
                                           "offset must be 0")
                                          .kv("role", norm_role_name(r))
                                          .kv("got", double(off)));
    }
}

void validate_model(const rt_model_desc& m) {
    if (m.abi_version != RT_ABI_VERSION) fail(RT_INVALID_ARGUMENT, Diag("model.abi_version: built against a different ABI")
                                      .kv("got", m.abi_version)
                                      .kv("expected", RT_ABI_VERSION));
    if (m.layer_count == 0) fail(RT_INVALID_ARGUMENT, "model.layer_count: must be > 0 (got=0)");
    check_layers_ptr(m);
    if (m.hidden_size == 0 || m.vocab_size == 0)
        fail(RT_INVALID_ARGUMENT, Diag("model: hidden_size and vocab_size must be > 0")
                                      .kv("hidden_size", m.hidden_size)
                                      .kv("vocab_size", m.vocab_size));
    if (m.reserved0 != 0) fail(RT_INVALID_ARGUMENT, Diag("model.reserved0: must be 0").kv("got", m.reserved0));
    if (m.dtype != RT_DTYPE_F32 && m.dtype != RT_DTYPE_BF16 && m.dtype != RT_DTYPE_F16)
        fail(RT_INVALID_ARGUMENT, Diag("model.dtype: unknown dtype").kv("got", m.dtype).kv("known", "1=F32,2=BF16,3=F16"));
    bool uses_tppe = false;
    uint64_t state = 0;
    for (uint32_t i = 0; i < m.layer_count; ++i) {
        const rt_layer_desc& L = m.layers[i];
        const std::string at = " (layer " + std::to_string(i) + ")";
        const bool attn_fields = L.q_heads || L.kv_heads || L.head_dim || L.window ||
                                 L.position_scheme || L.rope_dims || L.rope_split ||
                                 L.rope_freq_dims || L.rope_layout || L.rope_theta != 0.0f ||
                                 L.attn_scale != 0.0f;
        if (is_attention(L.kind)) {
            if (L.mlp_kind != RT_MLP_DENSE && L.mlp_kind != RT_MLP_MOE && L.mlp_kind != RT_MLP_NONE)
                fail(RT_INVALID_ARGUMENT, "unknown mlp_kind" + at);
            if (!L.q_heads || !L.kv_heads || !L.head_dim)
                fail(RT_INVALID_ARGUMENT, "attention layer needs q_heads, kv_heads, head_dim > 0" + at);
            if (L.q_heads % L.kv_heads != 0)
                fail(RT_INVALID_ARGUMENT, "q_heads must be a multiple of kv_heads" + at);
            if (!(std::isfinite(L.attn_scale) && L.attn_scale > 0.0f))
                fail(RT_INVALID_ARGUMENT, "attn_scale must be finite and > 0" + at);
            if ((L.kind == RT_LAYER_SLIDING_ATTENTION) != (L.window > 0))
                fail(RT_INVALID_ARGUMENT, "window must be > 0 exactly for sliding layers" + at);
            if (L.state_bytes != 0) fail(RT_INVALID_ARGUMENT, "attention layer with state_bytes" + at);
            validate_position(L, i, m.tppe != nullptr);
            uses_tppe |= L.position_scheme == RT_POS_TPPE;
            if (L.kv_source >= 0) {
                const uint32_t src = uint32_t(L.kv_source);
                if (src >= i || m.layers[src].kv_source != -1 ||
                    m.layers[src].kv_heads != L.kv_heads || m.layers[src].head_dim != L.head_dim ||
                    m.layers[src].kind != L.kind || m.layers[src].window != L.window)
                    fail(RT_INVALID_ARGUMENT, "kv_source must be an earlier KV-owning attention layer of the same kind, "
                                              "window and KV geometry" + at);
            } else if (L.kv_source != -1) {
                fail(RT_INVALID_ARGUMENT, "kv_source must be -1 or a layer index" + at);
            }
        } else if (is_recurrent(L.kind)) {
            if (L.mlp_kind != RT_MLP_DENSE && L.mlp_kind != RT_MLP_MOE && L.mlp_kind != RT_MLP_NONE)
                fail(RT_INVALID_ARGUMENT, "unknown mlp_kind" + at);
            if (attn_fields || L.kv_source != -1)
                fail(RT_INVALID_ARGUMENT, "recurrent layer with attention/rope fields" + at);
            if (L.state_bytes == 0 || L.state_bytes % 4 != 0)
                fail(RT_INVALID_ARGUMENT, "recurrent layer needs state_bytes > 0 and a multiple of 4" + at);
            state = checked_add(state, L.state_bytes, "model: sum of the layers' state_bytes");
        } else if (L.kind == RT_LAYER_MLP_ONLY) {
            if (L.mlp_kind != RT_MLP_DENSE && L.mlp_kind != RT_MLP_MOE)
                fail(RT_INVALID_ARGUMENT, "MLP-only layer needs mlp_kind DENSE or MOE" + at);
            if (attn_fields || L.kv_source != -1 || L.state_bytes != 0)
                fail(RT_INVALID_ARGUMENT, "MLP-only layer with mixer fields" + at);
        } else {
            fail(RT_INVALID_ARGUMENT, "unknown layer kind" + at);
        }
    }
    if (state != m.recurrent_state_bytes)
        fail(RT_INVALID_ARGUMENT, Diag("model.recurrent_state_bytes: does not equal the sum of layer state_bytes")
                                      .kv("got", m.recurrent_state_bytes)
                                      .kv("layer_sum", state));
    if (m.tppe && !uses_tppe) fail(RT_INVALID_ARGUMENT, "model: tppe set but no layer uses TPPE");
    if (m.tppe) TppeTable check(*m.tppe);
    if (m.injection_count > 0 && m.injections == nullptr)
        fail(RT_INVALID_ARGUMENT, Diag("model.injections: NULL with a non-zero count").kv("injection_count", m.injection_count));
    if (m.injection_count > 0 && m.feature_levels == 0)
        fail(RT_INVALID_ARGUMENT, "model: feature_levels must be > 0 when injection_count > 0");
    for (uint32_t i = 0; i < m.injection_count; ++i) {
        const rt_injection& inj = m.injections[i];
        if (inj.reserved != 0) fail(RT_INVALID_ARGUMENT, Diag("model.injections[" + std::to_string(i) + "].reserved: must be 0").kv("got", inj.reserved));
        if (inj.level >= m.feature_levels)
            fail(RT_INVALID_ARGUMENT, Diag("model.injections[" + std::to_string(i) + "].level: out of range")
                                          .kv("got", inj.level)
                                          .kv("feature_levels", m.feature_levels));
        if (inj.site == RT_INJECT_INPUT) {
            if (inj.layer != 0) fail(RT_INVALID_ARGUMENT, Diag("model.injections[" + std::to_string(i) + "].layer: must be 0 for RT_INJECT_INPUT").kv("got", inj.layer));
        } else if (inj.site == RT_INJECT_AFTER_LAYER) {
            if (inj.layer >= m.layer_count)
                fail(RT_INVALID_ARGUMENT, Diag("model.injections[" + std::to_string(i) + "].layer: out of range for RT_INJECT_AFTER_LAYER")
                                          .kv("got", inj.layer)
                                          .kv("layer_count", m.layer_count));
        } else {
            fail(RT_INVALID_ARGUMENT, Diag("model.injections[" + std::to_string(i) + "].site: unknown site")
                                          .kv("got", inj.site)
                                          .kv("known", "0=INPUT,1=AFTER_LAYER"));
        }
    }
}

ModelShape model_shape(const rt_model_desc& model) {
    check_layers_ptr(model);
    ModelShape s;
    for (uint32_t i = 0; i < model.layer_count; ++i) {
        if (is_attention(model.layers[i].kind)) ++s.attention_layers;
        else if (is_recurrent(model.layers[i].kind)) ++s.recurrent_layers;
    }
    s.vocab_size = model.vocab_size;
    return s;
}

KvLayout kv_layout(const rt_model_desc& model, uint32_t page_tokens) {
    check_layers_ptr(model);
    KvLayout L;
    L.page_tokens = page_tokens;
    L.layer_slot.assign(model.layer_count, -1);
    uint64_t base = 0;
    for (uint32_t i = 0; i < model.layer_count; ++i) {
        const rt_layer_desc& d = model.layers[i];
        if (!is_attention(d.kind)) continue;
        if (d.kv_source >= 0) {
            L.layer_slot[i] = L.layer_slot[uint32_t(d.kv_source)];
            continue;
        }
        KvSlot s;
        s.base = base;
        s.kv_heads = d.kv_heads;
        s.head_dim = d.head_dim;
        s.model_layer = i;
        L.layer_slot[i] = int32_t(L.slots.size());
        L.slots.push_back(s);
        const char* what = "K/V page: 2 * page_tokens * kv_heads * head_dim over the layers";
        base = checked_add(base, checked_mul(checked_mul(2ull * page_tokens, d.kv_heads, what), d.head_dim, what), what);
    }
    // So page_floats() fits, and page_elements(), at most four times as many of two bytes under RT_MATH_FIXED.
    (void)checked_mul(base, 8, "K/V page: its bytes");
    return L;
}

std::unique_ptr<Executor> make_reference_executor(const rt_model_desc& model, uint32_t page_tokens) {
    return std::make_unique<ReferenceExecutor>(model, page_tokens);
}

}  // namespace rt

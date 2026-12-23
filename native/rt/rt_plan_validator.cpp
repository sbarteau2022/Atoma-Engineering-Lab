// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_plan_validator.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Step-plan copy, validation and canonical serialization. PROPOSED.
// Implements rt_plan_validator.h. Pure C++20, no threads, no MLX.
#include "rt_plan_validator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace rt {
namespace {

// Draft tokens have no dedicated kMax* limit; each sequence may use at most
// kMaxDrafts of them, so a plan never needs more than this many.
constexpr uint64_t kMaxDraftTokensPerPlan = uint64_t(kMaxSeqsPerPlan) * kMaxDrafts;

[[noreturn]] void invalid(const std::string& message) { fail(RT_INVALID_ARGUMENT, message); }

std::string seq_field(uint32_t i, const char* field) {
    return "seqs[" + std::to_string(i) + "]." + field;
}

template <typename T>
std::vector<T> copy_array(const T* src, uint32_t count) {
    if (count == 0) return {};
    return std::vector<T>(src, src + count);
}

void check_limit(const char* field, uint64_t value, uint64_t limit) {
    if (value > limit) {
        invalid(std::string("plan.") + field + ": " + std::to_string(value) + " exceeds limit " +
                std::to_string(limit));
    }
}

void check_pointer(const char* field, const void* ptr, uint32_t count) {
    if (ptr == nullptr && count != 0) {
        invalid(std::string("plan.") + field + ": NULL with count " + std::to_string(count));
    }
}

bool ref_is_zero(rt_snapshot_ref r) { return r.index == 0 && r.generation == 0; }

void check_sampling(uint32_t i, const rt_sample_spec& s) {
    if (s.kind == RT_SAMPLE_GREEDY) return;
    if (s.kind != RT_SAMPLE_SEEDED) {
        invalid(seq_field(i, "sample.kind") + ": unknown kind " + std::to_string(s.kind));
    }
    if (!std::isfinite(s.temperature) || !(s.temperature > 0.0f)) {
        invalid(seq_field(i, "sample.temperature") + ": seeded sampling needs a finite value > 0");
    }
    if (!(s.top_p > 0.0f && s.top_p <= 1.0f)) {  // also rejects NaN
        invalid(seq_field(i, "sample.top_p") + ": seeded sampling needs 0 < top_p <= 1");
    }
}

// Little-endian writer for canonical_bytes.
struct Writer {
    std::vector<uint8_t> out;
    void u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(uint8_t(v >> (8 * b)));
    }
    void u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(uint8_t(v >> (8 * b)));
    }
    void f32(float v) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(v));
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void len(size_t n) { u64(uint64_t(n)); }
};

}  // namespace

OwnedPlan copy_plan(const rt_step_plan& plan) {
    if (plan.abi_version != RT_ABI_VERSION) {
        invalid("plan.abi_version: " + std::to_string(plan.abi_version) + ", expected " +
                std::to_string(RT_ABI_VERSION));
    }
    if (plan.mode != RT_MODE_DETERMINISTIC && plan.mode != RT_MODE_FAST) {
        invalid("plan.mode: " + std::to_string(plan.mode) + " is not exactly one RT_MODE_* value");
    }
    if (plan.reserved_v3 != 0) {
        invalid("plan.reserved_v3: must be 0");
    }
    check_limit("seq_count", plan.seq_count, kMaxSeqsPerPlan);
    check_limit("token_count", plan.token_count, kMaxTokensPerPlan);
    check_limit("block_table_len", plan.block_table_len, kMaxBlockTableLen);
    check_limit("draft_token_count", plan.draft_token_count, kMaxDraftTokensPerPlan);
    check_limit("embed_span_count", plan.embed_span_count, kMaxTokensPerPlan);

    check_pointer("seqs", plan.seqs, plan.seq_count);
    check_pointer("tokens", plan.tokens, plan.token_count);
    check_pointer("block_table", plan.block_table, plan.block_table_len);
    check_pointer("draft_tokens", plan.draft_tokens, plan.draft_token_count);
    check_pointer("embed_spans", plan.embed_spans, plan.embed_span_count);
    if (plan.seq_count > 0 && plan.cu_seqlens == nullptr) {
        invalid("plan.cu_seqlens: NULL with seq_count " + std::to_string(plan.seq_count));
    }

    OwnedPlan owned;
    owned.mode = plan.mode;
    owned.plan_id = plan.plan_id;

    // cu_seqlens has seq_count + 1 entries. An empty plan may omit it; it is
    // then normalised to {0} so the canonical bytes do not depend on that choice.
    if (plan.cu_seqlens != nullptr) {
        owned.cu_seqlens = copy_array(plan.cu_seqlens, plan.seq_count + 1);
    } else {
        owned.cu_seqlens = {0};
    }
    if (owned.cu_seqlens[0] != 0) {
        invalid("plan.cu_seqlens[0]: " + std::to_string(owned.cu_seqlens[0]) + ", expected 0");
    }
    for (uint32_t i = 0; i < plan.seq_count; ++i) {
        if (owned.cu_seqlens[i + 1] < owned.cu_seqlens[i]) {
            invalid("plan.cu_seqlens[" + std::to_string(i + 1) + "]: " +
                    std::to_string(owned.cu_seqlens[i + 1]) + " decreases from " +
                    std::to_string(owned.cu_seqlens[i]));
        }
    }
    if (owned.cu_seqlens[plan.seq_count] != plan.token_count) {
        invalid("plan.token_count: " + std::to_string(plan.token_count) + " != cu_seqlens[" +
                std::to_string(plan.seq_count) + "] = " +
                std::to_string(owned.cu_seqlens[plan.seq_count]));
    }

    owned.seqs = copy_array(plan.seqs, plan.seq_count);
    owned.tokens = copy_array(plan.tokens, plan.token_count);
    owned.block_table = copy_array(plan.block_table, plan.block_table_len);
    owned.draft_tokens = copy_array(plan.draft_tokens, plan.draft_token_count);
    owned.embed_spans = copy_array(plan.embed_spans, plan.embed_span_count);
    return owned;
}

void validate_plan(const OwnedPlan& plan, const ModelShape& model, const PoolShape& pool) {
    if (pool.page_tokens == 0) invalid("pool.page_tokens: must be >= 1");

    const uint64_t seq_count = plan.seqs.size();
    // Re-check the OwnedPlan shape: it may have been built without copy_plan.
    if (seq_count > kMaxSeqsPerPlan) invalid("plan.seqs: count exceeds kMaxSeqsPerPlan");
    if (plan.cu_seqlens.size() != seq_count + 1) {
        invalid("plan.cu_seqlens: length " + std::to_string(plan.cu_seqlens.size()) +
                ", expected seq_count + 1 = " + std::to_string(seq_count + 1));
    }
    if (plan.cu_seqlens[0] != 0) invalid("plan.cu_seqlens[0]: expected 0");
    if (plan.cu_seqlens[seq_count] != plan.tokens.size()) {
        invalid("plan.cu_seqlens[" + std::to_string(seq_count) + "]: " +
                std::to_string(plan.cu_seqlens[seq_count]) + " != token count " +
                std::to_string(plan.tokens.size()));
    }
    if (plan.mode != RT_MODE_DETERMINISTIC && plan.mode != RT_MODE_FAST) {
        invalid("plan.mode: not exactly one RT_MODE_* value");
    }

    for (size_t t = 0; t < plan.tokens.size(); ++t) {
        if (plan.tokens[t] >= model.vocab_size) {
            invalid("plan.tokens[" + std::to_string(t) + "]: " + std::to_string(plan.tokens[t]) +
                    " >= vocab_size " + std::to_string(model.vocab_size));
        }
    }
    for (size_t t = 0; t < plan.draft_tokens.size(); ++t) {
        if (plan.draft_tokens[t] >= model.vocab_size) {
            invalid("plan.draft_tokens[" + std::to_string(t) + "]: " +
                    std::to_string(plan.draft_tokens[t]) + " >= vocab_size " +
                    std::to_string(model.vocab_size));
        }
    }

    const bool recurrent = model.recurrent_layers > 0;
    const uint64_t table_len = plan.block_table.size();
    const uint64_t draft_len = plan.draft_tokens.size();

    std::unordered_set<uint64_t> seq_ids;
    std::unordered_map<uint32_t, uint32_t> snap_out_owner;  // snapshot index -> seq
    std::unordered_set<uint32_t> snap_in_indices;

    for (uint32_t i = 0; i < seq_count; ++i) {
        const rt_seq_plan& s = plan.seqs[i];

        if (s.flags != 0 && s.flags != RT_SEQ_RELAY)
            invalid(seq_field(i, "flags") + ": must be 0 or RT_SEQ_RELAY (got " + std::to_string(s.flags) + ")");
        if (s.flags == RT_SEQ_RELAY) {
            // Packet ASYNC-1: a relayed token is one decode row with nothing
            // else attached, and its slot holds the placeholder 0.
            if (s.query_len != 1 || s.draft_count != 0 || s.embed_count != 0 || s.context_len == 0)
                invalid(seq_field(i, "flags") +
                        ": RT_SEQ_RELAY needs query_len 1, draft_count 0, embed_count 0, context_len > 0 (query_len=" +
                        std::to_string(s.query_len) + ", draft_count=" + std::to_string(s.draft_count) +
                        ", embed_count=" + std::to_string(s.embed_count) +
                        ", context_len=" + std::to_string(s.context_len) + ")");
            if (plan.cu_seqlens[i] >= plan.tokens.size() || plan.tokens[plan.cu_seqlens[i]] != 0)
                invalid(seq_field(i, "flags") + ": RT_SEQ_RELAY needs the placeholder token 0 in the sequence's slot");
        }
        if (s.reserved != 0) invalid(seq_field(i, "reserved") + ": must be 0");
        if (!seq_ids.insert(s.seq_id).second) {
            invalid(seq_field(i, "seq_id") + ": " + std::to_string(s.seq_id) + " is duplicated");
        }

        if (plan.cu_seqlens[i + 1] < plan.cu_seqlens[i]) {
            invalid("plan.cu_seqlens[" + std::to_string(i + 1) + "]: decreases");
        }
        const uint32_t span = plan.cu_seqlens[i + 1] - plan.cu_seqlens[i];
        if (s.query_len != span) {
            invalid(seq_field(i, "query_len") + ": " + std::to_string(s.query_len) +
                    " != cu_seqlens span " + std::to_string(span));
        }
        if (s.query_len == 0) invalid(seq_field(i, "query_len") + ": must be >= 1");
        if (s.first_position != s.context_len) {
            invalid(seq_field(i, "first_position") + ": " + std::to_string(s.first_position) +
                    " != context_len " + std::to_string(s.context_len));
        }

        const uint64_t total = uint64_t(s.context_len) + s.query_len;
        if (total > UINT32_MAX) {
            invalid(seq_field(i, "context_len") + ": context_len + query_len = " +
                    std::to_string(total) + " overflows uint32 positions");
        }
        // A draft that is accepted takes a position after the query, so the positions of the whole row
        // must fit as well. Without this a plan with large pages could pass the block count below while
        // context + query + accepted wraps a uint32 position in the executor (outside audit 2026-12-19,
        // ONE_MIND.md 8.4.21).
        if (total + s.draft_count > UINT32_MAX) {
            invalid(seq_field(i, "draft_count") + ": context_len + query_len + draft_count = " +
                    std::to_string(total + s.draft_count) + " overflows uint32 positions");
        }
        // Accepted drafts commit K/V after the query tokens, so the blocks must cover
        // context_len + query_len + draft_count (the executor writes up to context + query + accepted).
        const uint64_t want_blocks = ceil_div(total + s.draft_count, pool.page_tokens);
        if (s.block_count != want_blocks) {
            invalid(seq_field(i, "block_count") + ": " + std::to_string(s.block_count) +
                    ", expected ceil((context_len + query_len + draft_count) / page_tokens) = " +
                    std::to_string(want_blocks));
        }
        if (uint64_t(s.block_offset) + s.block_count > table_len) {
            invalid(seq_field(i, "block_offset") + ": range [" + std::to_string(s.block_offset) +
                    ", +" + std::to_string(s.block_count) + ") exceeds block_table_len " +
                    std::to_string(table_len));
        }
        for (uint32_t b = 0; b < s.block_count; ++b) {
            const uint32_t slot = s.block_offset + b;
            const rt_page_ref& p = plan.block_table[slot];
            if (p.index >= pool.page_count) {
                invalid(seq_field(i, "block_table") + "[" + std::to_string(slot) + "].index: " +
                        std::to_string(p.index) + " >= page_count " +
                        std::to_string(pool.page_count));
            }
            if (p.generation == 0) {
                invalid(seq_field(i, "block_table") + "[" + std::to_string(slot) +
                        "].generation: 0 is never valid");
            }
        }

        if (recurrent) {
            if (s.snapshot_in.generation == 0) {
                if (s.context_len != 0) {
                    invalid(seq_field(i, "snapshot_in") + ": required when context_len " +
                            std::to_string(s.context_len) + " > 0");
                }
                if (s.snapshot_in.index != 0) {
                    invalid(seq_field(i, "snapshot_in.index") + ": must be 0 when generation is 0");
                }
            } else {
                if (s.context_len == 0) {
                    invalid(seq_field(i, "snapshot_in") + ": must be none when context_len is 0");
                }
                if (s.snapshot_in.index >= pool.snapshot_count) {
                    invalid(seq_field(i, "snapshot_in.index") + ": " +
                            std::to_string(s.snapshot_in.index) + " >= snapshot_count " +
                            std::to_string(pool.snapshot_count));
                }
                snap_in_indices.insert(s.snapshot_in.index);
            }
            if (s.snapshot_out.generation == 0) {
                invalid(seq_field(i, "snapshot_out.generation") +
                        ": required when recurrent layers exist");
            }
            if (s.snapshot_out.index >= pool.snapshot_count) {
                invalid(seq_field(i, "snapshot_out.index") + ": " +
                        std::to_string(s.snapshot_out.index) + " >= snapshot_count " +
                        std::to_string(pool.snapshot_count));
            }
            auto [it, inserted] = snap_out_owner.emplace(s.snapshot_out.index, i);
            if (!inserted) {
                invalid(seq_field(i, "snapshot_out.index") + ": " +
                        std::to_string(s.snapshot_out.index) + " also written by seqs[" +
                        std::to_string(it->second) + "]");
            }
        } else {
            if (!ref_is_zero(s.snapshot_in)) {
                invalid(seq_field(i, "snapshot_in") + ": must be zero without recurrent layers");
            }
            if (!ref_is_zero(s.snapshot_out)) {
                invalid(seq_field(i, "snapshot_out") + ": must be zero without recurrent layers");
            }
        }

        check_sampling(i, s.sample);

        if (s.draft_count > kMaxDrafts) {
            invalid(seq_field(i, "draft_count") + ": " + std::to_string(s.draft_count) +
                    " > kMaxDrafts " + std::to_string(kMaxDrafts));
        }
        if (uint64_t(s.draft_offset) + s.draft_count > draft_len) {
            invalid(seq_field(i, "draft_offset") + ": range [" + std::to_string(s.draft_offset) +
                    ", +" + std::to_string(s.draft_count) + ") exceeds draft_token_count " +
                    std::to_string(draft_len));
        }
        if (s.emit_logits > 2) {
            invalid(seq_field(i, "emit_logits") + ": " + std::to_string(s.emit_logits) +
                    " must be 0, 1 or 2");
        }
        if (s.emit_logits == 2 && (s.draft_count != 0 || (s.flags & RT_SEQ_RELAY) != 0)) {
            invalid(seq_field(i, "emit_logits") +
                    ": 2 (logits and hidden state) takes no drafts and no relayed token");
        }
        if (uint64_t(s.embed_offset) + s.embed_count > plan.embed_spans.size()) {
            invalid(seq_field(i, "embed_offset") + ": range [" + std::to_string(s.embed_offset) +
                    ", +" + std::to_string(s.embed_count) + ") exceeds embed_span_count " +
                    std::to_string(plan.embed_spans.size()));
        }
        if (s.embed_count > 0) {
            std::vector<std::pair<uint32_t, uint32_t>> intervals;
            intervals.reserve(s.embed_count);
            for (uint32_t e = 0; e < s.embed_count; ++e) {
                const rt_embed_span& sp = plan.embed_spans[s.embed_offset + e];
                if (sp.reserved != 0) {
                    invalid(seq_field(i, "embed_spans") + "[" + std::to_string(e) + "].reserved: must be 0");
                }
                if (sp.rows == 0) {
                    invalid(seq_field(i, "embed_spans") + "[" + std::to_string(e) + "].rows: must be >= 1");
                }
                if (uint64_t(sp.query_offset) + sp.rows > s.query_len) {
                    invalid(seq_field(i, "embed_spans") + "[" + std::to_string(e) + "]: range [" +
                            std::to_string(sp.query_offset) + ", +" + std::to_string(sp.rows) +
                            ") exceeds query_len " + std::to_string(s.query_len));
                }
                if (sp.embed.generation == 0) {
                    invalid(seq_field(i, "embed_spans") + "[" + std::to_string(e) +
                            "].embed.generation: 0 is never valid");
                }
                intervals.emplace_back(sp.query_offset, sp.query_offset + sp.rows);
            }
            std::sort(intervals.begin(), intervals.end());
            for (size_t e = 1; e < intervals.size(); ++e) {
                if (intervals[e].first < intervals[e - 1].second) {
                    invalid(seq_field(i, "embed_spans") + ": overlapping query ranges");
                }
            }
        }
    }

    // snapshot_out must not alias any snapshot_in (by slot index).
    for (uint32_t i = 0; i < seq_count; ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        if (recurrent && snap_in_indices.count(s.snapshot_out.index)) {
            invalid(seq_field(i, "snapshot_out.index") + ": " +
                    std::to_string(s.snapshot_out.index) + " is also a snapshot_in");
        }
    }

    // Written pages: each must occur exactly once across every sequence's block
    // range. Read-only pages may be shared freely.
    struct Owner {
        uint32_t seq;
        uint32_t slot;
    };
    std::unordered_map<uint32_t, Owner> written;  // page index -> writer
    for (uint32_t i = 0; i < seq_count; ++i) {
        for (uint32_t slot : written_block_slots(plan, i, pool.page_tokens)) {
            const uint32_t page = plan.block_table[slot].index;
            auto [it, inserted] = written.emplace(page, Owner{i, slot});
            if (!inserted) {
                invalid(seq_field(i, "block_table") + "[" + std::to_string(slot) + "]: page " +
                        std::to_string(page) + " is written here and also written by seqs[" +
                        std::to_string(it->second.seq) + "] at block_table[" +
                        std::to_string(it->second.slot) + "]");
            }
        }
    }
    if (written.empty()) return;
    for (uint32_t i = 0; i < seq_count; ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        for (uint32_t b = 0; b < s.block_count; ++b) {
            const uint32_t slot = s.block_offset + b;
            auto it = written.find(plan.block_table[slot].index);
            if (it == written.end()) continue;
            if (it->second.seq == i && it->second.slot == slot) continue;
            invalid(seq_field(i, "block_table") + "[" + std::to_string(slot) + "]: page " +
                    std::to_string(it->first) + " is written by seqs[" +
                    std::to_string(it->second.seq) + "] at block_table[" +
                    std::to_string(it->second.slot) + "] and may not appear elsewhere");
        }
    }
}

std::vector<uint32_t> written_block_slots(const OwnedPlan& plan, uint32_t seq, uint32_t page_tokens) {
    if (seq >= plan.seqs.size()) {
        invalid("written_block_slots: seq " + std::to_string(seq) + " >= seq_count " +
                std::to_string(plan.seqs.size()));
    }
    if (page_tokens == 0) invalid("written_block_slots: page_tokens must be >= 1");
    const rt_seq_plan& s = plan.seqs[seq];
    if (uint64_t(s.block_offset) + s.block_count > plan.block_table.size()) {
        invalid(seq_field(seq, "block_offset") + ": range exceeds block_table");
    }
    std::vector<uint32_t> slots;
    for (uint32_t b = s.context_len / page_tokens; b < s.block_count; ++b) {
        slots.push_back(s.block_offset + b);
    }
    return slots;
}

std::vector<uint8_t> canonical_bytes(const OwnedPlan& plan) {
    static constexpr char kPrefix[] = "rt-plan-v1";
    Writer w;
    w.out.insert(w.out.end(), kPrefix, kPrefix + sizeof(kPrefix) - 1);

    w.u32(plan.mode);
    w.u64(plan.plan_id);

    w.len(plan.seqs.size());
    for (const rt_seq_plan& s : plan.seqs) {
        w.u64(s.seq_id);
        w.u32(s.query_len);
        w.u32(s.context_len);
        w.u32(s.first_position);
        w.u32(s.block_offset);
        w.u32(s.block_count);
        w.u32(s.flags);
        w.u32(s.snapshot_in.index);
        w.u32(s.snapshot_in.generation);
        w.u32(s.snapshot_out.index);
        w.u32(s.snapshot_out.generation);
        w.u32(s.sample.kind);
        w.f32(s.sample.temperature);
        w.f32(s.sample.top_p);
        w.u32(s.sample.top_k);
        w.u64(s.sample.seed);
        w.u32(s.draft_offset);
        w.u32(s.draft_count);
        w.u32(s.emit_logits);
        w.u32(s.reserved);
        w.u32(s.embed_offset);
        w.u32(s.embed_count);
    }

    w.len(plan.tokens.size());
    for (uint32_t t : plan.tokens) w.u32(t);
    w.len(plan.cu_seqlens.size());
    for (uint32_t c : plan.cu_seqlens) w.u32(c);
    w.len(plan.block_table.size());
    for (const rt_page_ref& p : plan.block_table) {
        w.u32(p.index);
        w.u32(p.generation);
    }
    w.len(plan.draft_tokens.size());
    for (uint32_t t : plan.draft_tokens) w.u32(t);
    w.len(plan.embed_spans.size());
    for (const rt_embed_span& sp : plan.embed_spans) {
        w.u32(sp.query_offset);
        w.u32(sp.rows);
        w.u32(sp.embed.index);
        w.u32(sp.embed.generation);
        w.u32(sp.embed_row);
        w.u32(sp.reserved);
    }
    return std::move(w.out);
}

}  // namespace rt

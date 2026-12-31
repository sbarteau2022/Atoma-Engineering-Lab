// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_plan_validator.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Tests for rt_plan_validator.{h,cpp}. PROPOSED.
#include "../rt_plan_validator.h"
#include "rt_test.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <limits>

using namespace rt;

namespace {

const ModelShape kRecurrent{2, 1, 100};
const ModelShape kAttnOnly{2, 0, 100};
const PoolShape kPool{4, 64, 8};

rt_seq_plan make_seq(uint64_t id, uint32_t query, uint32_t ctx, uint32_t offset, uint32_t blocks) {
    rt_seq_plan s;
    std::memset(&s, 0, sizeof(s));
    s.seq_id = id;
    s.query_len = query;
    s.context_len = ctx;
    s.first_position = ctx;
    s.block_offset = offset;
    s.block_count = blocks;
    s.sample.kind = RT_SAMPLE_GREEDY;
    return s;
}

// Owns every buffer an rt_step_plan points at.
struct Fixture {
    uint32_t abi_version = RT_ABI_VERSION;
    uint32_t mode = RT_MODE_DETERMINISTIC;
    uint64_t plan_id = 42;
    std::vector<rt_seq_plan> seqs;
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> cu;
    std::vector<rt_page_ref> table;
    std::vector<uint32_t> drafts;

    rt_step_plan raw() const {
        rt_step_plan p;
        std::memset(&p, 0, sizeof(p));
        p.abi_version = abi_version;
        p.mode = mode;
        p.plan_id = plan_id;
        p.seqs = seqs.empty() ? nullptr : seqs.data();
        p.seq_count = uint32_t(seqs.size());
        p.tokens = tokens.empty() ? nullptr : tokens.data();
        p.token_count = uint32_t(tokens.size());
        p.cu_seqlens = cu.empty() ? nullptr : cu.data();
        p.block_table = table.empty() ? nullptr : table.data();
        p.block_table_len = uint32_t(table.size());
        p.draft_tokens = drafts.empty() ? nullptr : drafts.data();
        p.draft_token_count = uint32_t(drafts.size());
        return p;
    }
    OwnedPlan owned() const { return copy_plan(raw()); }
};

// Three sequences, recurrent model, page_tokens 4:
//   seq0: decode-ish, context 8, query 3 -> 3 blocks [1,2,3]; writes block 2 (page 3)
//   seq1: context 8, query 1 -> 3 blocks [1,2,4]; writes block 2 (page 4)
//   seq2: prefill, query 5 -> 2 blocks [5,6]; writes both
// Pages 1 and 2 are a shared read-only prefix.
Fixture base_recurrent() {
    Fixture f;
    f.seqs.push_back(make_seq(11, 3, 8, 0, 3));
    f.seqs.push_back(make_seq(12, 1, 8, 3, 3));
    f.seqs.push_back(make_seq(13, 5, 0, 6, 2));
    f.seqs[0].snapshot_in = {0, 1};
    f.seqs[0].snapshot_out = {1, 1};
    f.seqs[1].snapshot_in = {0, 1};  // read-only snapshot shared by two seqs
    f.seqs[1].snapshot_out = {2, 1};
    f.seqs[2].snapshot_out = {3, 1};
    f.tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    f.cu = {0, 3, 4, 9};
    f.table = {{1, 1}, {2, 1}, {3, 1}, {1, 1}, {2, 1}, {4, 1}, {5, 1}, {6, 1}};
    return f;
}

Fixture base_attn() {
    Fixture f = base_recurrent();
    for (auto& s : f.seqs) {
        s.snapshot_in = {0, 0};
        s.snapshot_out = {0, 0};
    }
    return f;
}

void validate(const Fixture& f, const ModelShape& m = kRecurrent, const PoolShape& p = kPool) {
    validate_plan(f.owned(), m, p);
}

// Applies `mutate` to a fresh base plan and expects RT_INVALID_ARGUMENT from
// copy_plan + validate_plan.
#define REJECTS(mutate_body)                                       \
    do {                                                           \
        Fixture f_ = base_recurrent();                             \
        [&](Fixture& f) { mutate_body; }(f_);                      \
        CHECK_FAILS(validate(f_), RT_INVALID_ARGUMENT);            \
    } while (0)

#define REJECTS_ATTN(mutate_body)                                  \
    do {                                                           \
        Fixture f_ = base_attn();                                  \
        [&](Fixture& f) { mutate_body; }(f_);                      \
        CHECK_FAILS(validate(f_, kAttnOnly), RT_INVALID_ARGUMENT); \
    } while (0)

}  // namespace

// ---------------------------------------------------------------- accepted plans

RT_TEST(valid_multi_seq_shared_prefix_recurrent) {
    validate(base_recurrent());
}

RT_TEST(valid_multi_seq_shared_prefix_attention_only) {
    validate(base_attn(), kAttnOnly);
}

RT_TEST(valid_seeded_sampling_and_drafts) {
    Fixture f = base_recurrent();
    f.seqs[0].sample = {RT_SAMPLE_SEEDED, 0.7f, 1.0f, 40, 1234};
    f.seqs[1].sample = {RT_SAMPLE_SEEDED, 1e-6f, std::numeric_limits<float>::min(), 0, 1};
    f.drafts.assign(kMaxDrafts + 2, 7);
    f.seqs[0].draft_offset = 2;
    f.seqs[0].draft_count = kMaxDrafts;  // exactly at the limit, ends at draft_token_count
    // Blocks must cover context + query + drafts: ceil((8 + 3 + kMaxDrafts) / 4) fresh pages for seq 0.
    const uint32_t need = (8 + 3 + kMaxDrafts + 3) / 4;
    f.seqs[0].block_offset = uint32_t(f.table.size());
    f.seqs[0].block_count = need;
    for (uint32_t b = 0; b < need; ++b) f.table.push_back({20 + b, 1});
    f.seqs[1].draft_offset = uint32_t(f.drafts.size());  // empty range at the end
    f.seqs[2].emit_logits = 1;
    validate(f);
}

// Accepted drafts commit K/V after the query tokens; blocks sized for context + query only are rejected.
RT_TEST(rejects_drafts_without_blocks) {
    REJECTS({
        f.drafts.assign(4, 7);
        f.seqs[0].draft_count = 4;  // 8 + 3 + 4 = 15 tokens need 4 blocks; the fixture gives 3
    });
}

RT_TEST(valid_greedy_ignores_sampling_params) {
    Fixture f = base_recurrent();
    f.seqs[0].sample.temperature = std::nanf("");
    f.seqs[0].sample.top_p = -3.0f;
    validate(f);
}

RT_TEST(valid_empty_plan) {
    Fixture f;
    OwnedPlan p = f.owned();  // cu_seqlens NULL is allowed with seq_count 0
    CHECK(p.cu_seqlens.size() == 1 && p.cu_seqlens[0] == 0);
    validate_plan(p, kRecurrent, kPool);
    f.cu = {0};
    CHECK(canonical_bytes(f.owned()) == canonical_bytes(p));
}

RT_TEST(valid_positions_at_u32_limit) {
    // context_len + query_len == 0xFFFFFFFF exactly; page_tokens 2^31 -> 2 blocks.
    Fixture f;
    f.seqs.push_back(make_seq(1, 1, 0xFFFFFFFEu, 0, 2));
    f.tokens = {5};
    f.cu = {0, 1};
    f.table = {{0, 1}, {1, 1}};
    PoolShape pool{1u << 31, 4, 0};
    validate(f, kAttnOnly, pool);
    std::vector<uint32_t> w = written_block_slots(f.owned(), 0, pool.page_tokens);
    CHECK(w == std::vector<uint32_t>{1});
}

RT_TEST(copy_plan_is_deep) {
    Fixture f = base_recurrent();
    OwnedPlan p = f.owned();
    f.seqs[0].seq_id = 999;
    f.tokens[0] = 77;
    f.table[0].generation = 9;
    f.cu[1] = 2;
    CHECK(p.seqs[0].seq_id == 11);
    CHECK(p.tokens[0] == 1);
    CHECK(p.block_table[0].generation == 1);
    CHECK(p.cu_seqlens[1] == 3);
    CHECK(p.mode == RT_MODE_DETERMINISTIC && p.plan_id == 42);
}

// ---------------------------------------------------------------- copy_plan structure

RT_TEST(rejects_abi_version) { REJECTS(f.abi_version = RT_ABI_VERSION + 1); REJECTS(f.abi_version = 0); }

RT_TEST(rejects_mode_not_single_bit) {
    REJECTS(f.mode = 0);
    REJECTS(f.mode = RT_MODE_DETERMINISTIC | RT_MODE_FAST);
    REJECTS(f.mode = 4);
    Fixture ok = base_recurrent();
    ok.mode = RT_MODE_FAST;
    validate(ok);
}

RT_TEST(rejects_null_with_count) {
    Fixture f = base_recurrent();
    rt_step_plan p = f.raw();
    p.seqs = nullptr;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.tokens = nullptr;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.block_table = nullptr;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.cu_seqlens = nullptr;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.draft_tokens = nullptr;
    p.draft_token_count = 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
}

RT_TEST(rejects_counts_above_limits) {
    // Limits are checked before any pointer is dereferenced.
    Fixture f = base_recurrent();
    rt_step_plan p = f.raw();
    p.seq_count = kMaxSeqsPerPlan + 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.token_count = kMaxTokensPerPlan + 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.block_table_len = kMaxBlockTableLen + 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.block_table_len = 0xFFFFFFFFu;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
    p = f.raw();
    p.draft_token_count = kMaxSeqsPerPlan * kMaxDrafts + 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
}

RT_TEST(accepts_counts_at_limits) {
    // kMaxSeqsPerPlan prefill sequences of 1 token each, page_tokens 4.
    Fixture f;
    for (uint32_t i = 0; i < kMaxSeqsPerPlan; ++i) {
        f.seqs.push_back(make_seq(i, 1, 0, i, 1));
        f.tokens.push_back(i % 100);
        f.table.push_back({i, 1});
    }
    f.cu.resize(kMaxSeqsPerPlan + 1);
    for (uint32_t i = 0; i <= kMaxSeqsPerPlan; ++i) f.cu[i] = i;
    validate(f, kAttnOnly, PoolShape{4, kMaxSeqsPerPlan, 0});
}

RT_TEST(rejects_cu_seqlens_shape) {
    REJECTS(f.cu[0] = 1);
    REJECTS(f.cu = std::vector<uint32_t>({0, 4, 3, 9}));  // decreasing
    REJECTS(f.cu[3] = 8);                                   // != token_count
    REJECTS(f.tokens.push_back(1));                         // token_count != cu[seq_count]
}

// ---------------------------------------------------------------- per-seq invariants

RT_TEST(rejects_query_len_mismatch) {
    REJECTS(f.seqs[0].query_len = 2);
    REJECTS(f.seqs[0].query_len = 0xFFFFFFFFu);
}

RT_TEST(rejects_zero_query_len) {
    // Empty middle sequence: cu does not advance and query_len is 0.
    REJECTS(f.seqs[1].query_len = 0; f.tokens.erase(f.tokens.begin() + 3);
            f.cu = std::vector<uint32_t>({0, 3, 3, 8}));
}

RT_TEST(rejects_first_position_mismatch) {
    REJECTS(f.seqs[0].first_position = 7);
    REJECTS(f.seqs[2].first_position = 1);
}

RT_TEST(rejects_block_count_mismatch) {
    REJECTS(f.seqs[0].block_count = 2);   // too few
    REJECTS(f.seqs[0].block_count = 4);   // too many (table still in bounds via seq1 range)
    REJECTS(f.seqs[2].block_count = 1);
}

RT_TEST(rejects_position_overflow) {
    Fixture f;
    f.seqs.push_back(make_seq(1, 1, 0xFFFFFFFFu, 0, 2));
    f.tokens = {5};
    f.cu = {0, 1};
    f.table = {{0, 1}, {1, 1}};
    CHECK_FAILS(validate(f, kAttnOnly, PoolShape{1u << 31, 4, 0}), RT_INVALID_ARGUMENT);
}

RT_TEST(rejects_block_range_out_of_bounds) {
    REJECTS(f.seqs[2].block_offset = 7);  // [7, 9) beyond len 8
    // u32-overflow-prone offsets: offset + count wraps in 32 bits.
    REJECTS(f.seqs[2].block_offset = 0xFFFFFFFFu);
    REJECTS(f.seqs[2].block_offset = 0xFFFFFFFEu);
    REJECTS(f.seqs[0].block_offset = 0xFFFFFFFDu);
}

RT_TEST(rejects_page_index_out_of_range) {
    REJECTS(f.table[6].index = kPool.page_count);
    REJECTS(f.table[0].index = 0xFFFFFFFFu);
}

RT_TEST(rejects_page_generation_zero) {
    REJECTS(f.table[1].generation = 0);
}

RT_TEST(rejects_zero_page_tokens) {
    CHECK_FAILS(validate(base_recurrent(), kRecurrent, PoolShape{0, 64, 8}), RT_INVALID_ARGUMENT);
}

RT_TEST(rejects_tokens_out_of_vocab) {
    REJECTS(f.tokens[4] = kRecurrent.vocab_size);
    REJECTS(f.drafts = std::vector<uint32_t>({1, kRecurrent.vocab_size}));
}

RT_TEST(rejects_duplicate_seq_id) {
    REJECTS(f.seqs[2].seq_id = 11);
}

RT_TEST(rejects_flags_and_reserved) {
    REJECTS(f.seqs[1].flags = 1);
    REJECTS(f.seqs[1].reserved = 1);
}

RT_TEST(rejects_emit_logits_past_the_hidden_state_value) {
    REJECTS(f.seqs[0].emit_logits = 4);
    // 2 (logits and hidden state) and 3 (and the feed-forward rows, packet TC-1) are taken alone, never with drafts.
    Fixture alone = base_recurrent();
    alone.seqs[0].emit_logits = 2;
    validate(alone);
    Fixture tapped = base_recurrent();
    tapped.seqs[0].emit_logits = 3;
    validate(tapped);
    REJECTS(f.seqs[0].emit_logits = 3; f.drafts.assign(1, 3); f.seqs[0].draft_count = 1);
    Fixture drafted = base_recurrent();
    drafted.drafts.assign(1, 3);
    drafted.seqs[0].draft_count = 1;
    drafted.seqs[0].emit_logits = 1;
    validate(drafted);
    REJECTS(f.seqs[0].emit_logits = 2; f.drafts.assign(1, 3); f.seqs[0].draft_count = 1);
    REJECTS(f.seqs[0].emit_logits = 0xFFFFFFFFu);
    // Nor with a relayed token (nightly review 2026-12-31: this half of the
    // refusal had no test). Sequence 1 is one decode row with context, so it
    // relays once its slot holds the placeholder 0.
    Fixture relayed = base_recurrent();
    relayed.seqs[1].flags = RT_SEQ_RELAY;
    relayed.tokens[3] = 0;
    relayed.seqs[1].emit_logits = 1;
    validate(relayed);
    REJECTS(f.seqs[1].flags = RT_SEQ_RELAY; f.tokens[3] = 0; f.seqs[1].emit_logits = 2);
    REJECTS(f.seqs[1].flags = RT_SEQ_RELAY; f.tokens[3] = 0; f.seqs[1].emit_logits = 3);
}

RT_TEST(rejects_draft_count_above_max) {
    REJECTS(f.drafts.assign(kMaxDrafts + 1, 3); f.seqs[0].draft_count = kMaxDrafts + 1);
}

// Outside audit 2026-12-19 (ONE_MIND.md 8.4.21): context + query fits a uint32 position, and one accepted draft
// would not. The refusal names draft_count, before the block count is compared.
RT_TEST(rejects_drafts_whose_positions_overflow_uint32) {
    Fixture f = base_recurrent();
    f.drafts.assign(2, 3);
    f.seqs[0].context_len = 0xFFFFFFFFu - 4;  // + query 3 = 2^32 - 2
    f.seqs[0].first_position = f.seqs[0].context_len;
    f.seqs[0].draft_count = 2;
    bool named = false;
    try {
        validate(f);
    } catch (const rt::Failure& e) {
        named = e.status == RT_INVALID_ARGUMENT &&
                std::string(e.what()).find("seqs[0].draft_count: context_len + query_len + draft_count = 4294967296 "
                                           "overflows uint32 positions") != std::string::npos;
        if (!named) std::fprintf(stderr, "  got: %s\n", e.what());
    }
    CHECK(named);
}

RT_TEST(rejects_draft_range_out_of_bounds) {
    REJECTS(f.drafts.assign(4, 3); f.seqs[0].draft_offset = 2; f.seqs[0].draft_count = 3);
    REJECTS(f.drafts.assign(4, 3); f.seqs[0].draft_offset = 5);  // empty range past end
    REJECTS(f.drafts.assign(4, 3); f.seqs[0].draft_offset = 0xFFFFFFFFu; f.seqs[0].draft_count = 1);
}

RT_TEST(rejects_sampling_kind) {
    REJECTS(f.seqs[0].sample.kind = 2);
}

RT_TEST(rejects_seeded_temperature) {
    const float bad[] = {0.0f, -0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::nanf("")};
    for (float t : bad) REJECTS(f.seqs[0].sample = rt_sample_spec({RT_SAMPLE_SEEDED, t, 1.0f, 0, 1}));
}

RT_TEST(rejects_seeded_top_p) {
    const float bad[] = {0.0f, -0.5f, 1.0001f, std::numeric_limits<float>::infinity(), std::nanf("")};
    for (float p : bad) REJECTS(f.seqs[0].sample = rt_sample_spec({RT_SAMPLE_SEEDED, 1.0f, p, 0, 1}));
}

// ---------------------------------------------------------------- snapshots

RT_TEST(rejects_missing_snapshot_in_with_context) {
    REJECTS(f.seqs[0].snapshot_in = rt_snapshot_ref({0, 0}));
}

RT_TEST(rejects_snapshot_in_without_context) {
    REJECTS(f.seqs[2].snapshot_in = rt_snapshot_ref({4, 1}));
}

RT_TEST(rejects_none_snapshot_with_index) {
    REJECTS(f.seqs[2].snapshot_in = rt_snapshot_ref({5, 0}));
}

RT_TEST(rejects_missing_snapshot_out) {
    REJECTS(f.seqs[1].snapshot_out = rt_snapshot_ref({2, 0}));
}

RT_TEST(rejects_snapshot_index_out_of_range) {
    REJECTS(f.seqs[0].snapshot_in.index = kPool.snapshot_count);
    REJECTS(f.seqs[0].snapshot_out.index = kPool.snapshot_count);
}

RT_TEST(rejects_duplicate_snapshot_out) {
    REJECTS(f.seqs[2].snapshot_out = f.seqs[0].snapshot_out);
    REJECTS(f.seqs[2].snapshot_out = rt_snapshot_ref({1, 7}));  // same slot, other generation
}

RT_TEST(rejects_snapshot_out_aliasing_snapshot_in) {
    REJECTS(f.seqs[2].snapshot_out = rt_snapshot_ref({0, 1}));
    REJECTS(f.seqs[0].snapshot_out = rt_snapshot_ref({0, 2}));  // own input slot
}

RT_TEST(rejects_snapshots_without_recurrent_layers) {
    REJECTS_ATTN(f.seqs[0].snapshot_in = rt_snapshot_ref({0, 1}));
    REJECTS_ATTN(f.seqs[0].snapshot_out = rt_snapshot_ref({1, 1}));
    REJECTS_ATTN(f.seqs[0].snapshot_out = rt_snapshot_ref({1, 0}));  // index alone
}

// ---------------------------------------------------------------- written-page ownership

RT_TEST(rejects_written_page_shared_with_reader) {
    // seq1 writes page 2, which seq0 reads as prefix.
    REJECTS(f.table[5] = rt_page_ref({2, 1}));
}

RT_TEST(rejects_written_page_shared_with_writer) {
    // seq2 writes page 3, which seq0 also writes.
    REJECTS(f.table[6] = rt_page_ref({3, 1}));
}

RT_TEST(rejects_written_page_twice_in_own_table) {
    REJECTS(f.table[7] = rt_page_ref({5, 1}));  // seq2 writes page 5 at two slots
    REJECTS(f.table[0] = rt_page_ref({3, 1}));  // seq0 reads and writes page 3
}

RT_TEST(rejects_overlapping_ranges_covering_written_slot) {
    // seq1's range moved to [1, 4) with its own written page at slot 3: the only
    // conflict is that its prefix covers seq0's written slot 2 (page 3).
    REJECTS(f.seqs[1].block_offset = 1; f.table[3] = rt_page_ref({4, 1}));
}

RT_TEST(accepts_shared_read_pages_in_any_order) {
    // Read-only pages may appear in several tables. (Overlapping table *ranges*
    // always conflict: every sequence writes its last block.)
    Fixture f = base_recurrent();
    f.table[3] = {2, 1};
    f.table[4] = {1, 1};  // reversed read order is still read-only sharing
    validate(f);
}

// ---------------------------------------------------------------- written_block_slots

RT_TEST(written_slots_prefill) {
    Fixture f = base_recurrent();
    OwnedPlan p = f.owned();
    CHECK(written_block_slots(p, 2, 4) == std::vector<uint32_t>({6, 7}));
    CHECK(written_block_slots(p, 0, 4) == std::vector<uint32_t>({2}));
}

RT_TEST(written_slots_decode_across_page_boundary) {
    // context 3, query 2, page_tokens 4: positions 3 and 4 straddle blocks 0 and 1.
    Fixture f;
    f.seqs.push_back(make_seq(1, 2, 3, 5, 2));
    f.tokens = {1, 2};
    f.cu = {0, 2};
    f.table.assign(7, {9, 1});
    f.table[5] = {1, 1};
    f.table[6] = {2, 1};
    validate(f, kAttnOnly);
    CHECK(written_block_slots(f.owned(), 0, 4) == std::vector<uint32_t>({5, 6}));
    // Decode exactly at a boundary: context 4, query 1 -> only block 1 written.
    f.seqs[0] = make_seq(1, 1, 4, 5, 2);
    f.tokens = {1};
    f.cu = {0, 1};
    validate(f, kAttnOnly);
    CHECK(written_block_slots(f.owned(), 0, 4) == std::vector<uint32_t>({6}));
}

RT_TEST(written_slots_page_tokens_one) {
    Fixture f;
    f.seqs.push_back(make_seq(1, 2, 3, 0, 5));
    f.tokens = {1, 2};
    f.cu = {0, 2};
    f.table = {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}};
    validate(f, kAttnOnly, PoolShape{1, 8, 0});
    CHECK(written_block_slots(f.owned(), 0, 1) == std::vector<uint32_t>({3, 4}));
}

RT_TEST(written_slots_rejects_bad_args) {
    OwnedPlan p = base_recurrent().owned();
    CHECK_FAILS(written_block_slots(p, 3, 4), RT_INVALID_ARGUMENT);
    CHECK_FAILS(written_block_slots(p, 0, 0), RT_INVALID_ARGUMENT);
}

// ---------------------------------------------------------------- canonical_bytes

RT_TEST(canonical_identical_for_copies) {
    Fixture f = base_recurrent();
    std::vector<uint8_t> a = canonical_bytes(f.owned());
    std::vector<uint8_t> b = canonical_bytes(f.owned());
    CHECK(a == b);
    CHECK(a.size() >= 10 && std::memcmp(a.data(), "rt-plan-v1", 10) == 0);
    // prefix + mode + plan_id + 6 length prefixes + 3*96 + 9*4 + 4*4 + 8*8 + 0
    CHECK(a.size() == 10 + 4 + 8 + 6 * 8 + 3 * 96 + 9 * 4 + 4 * 4 + 8 * 8);
    // Little-endian mode then plan_id.
    CHECK(a[10] == 1 && a[11] == 0 && a[12] == 0 && a[13] == 0);
    CHECK(a[14] == 42 && a[15] == 0);
}

RT_TEST(canonical_changes_with_every_field) {
    const Fixture base = base_recurrent();
    const std::vector<uint8_t> ref = canonical_bytes(base.owned());
    std::vector<std::pair<const char*, std::function<void(OwnedPlan&)>>> muts = {
        {"mode", [](OwnedPlan& p) { p.mode = RT_MODE_FAST; }},
        {"plan_id", [](OwnedPlan& p) { p.plan_id ^= 1ull << 63; }},
        {"seq_id", [](OwnedPlan& p) { p.seqs[1].seq_id++; }},
        {"query_len", [](OwnedPlan& p) { p.seqs[1].query_len++; }},
        {"context_len", [](OwnedPlan& p) { p.seqs[1].context_len++; }},
        {"first_position", [](OwnedPlan& p) { p.seqs[1].first_position++; }},
        {"block_offset", [](OwnedPlan& p) { p.seqs[1].block_offset++; }},
        {"block_count", [](OwnedPlan& p) { p.seqs[1].block_count++; }},
        {"flags", [](OwnedPlan& p) { p.seqs[1].flags = 1; }},
        {"snapshot_in.index", [](OwnedPlan& p) { p.seqs[1].snapshot_in.index++; }},
        {"snapshot_in.generation", [](OwnedPlan& p) { p.seqs[1].snapshot_in.generation++; }},
        {"snapshot_out.index", [](OwnedPlan& p) { p.seqs[1].snapshot_out.index++; }},
        {"snapshot_out.generation", [](OwnedPlan& p) { p.seqs[1].snapshot_out.generation++; }},
        {"sample.kind", [](OwnedPlan& p) { p.seqs[1].sample.kind = 1; }},
        {"sample.temperature +0/-0", [](OwnedPlan& p) { p.seqs[1].sample.temperature = -0.0f; }},
        {"sample.temperature 1 ulp",
         [](OwnedPlan& p) { p.seqs[0].sample.temperature = std::nextafter(0.0f, 1.0f); }},
        {"sample.top_p", [](OwnedPlan& p) { p.seqs[1].sample.top_p = std::nextafter(0.0f, -1.0f); }},
        {"sample.top_k", [](OwnedPlan& p) { p.seqs[1].sample.top_k = 1; }},
        {"sample.seed", [](OwnedPlan& p) { p.seqs[1].sample.seed = 1ull << 40; }},
        {"draft_offset", [](OwnedPlan& p) { p.seqs[1].draft_offset = 1; }},
        {"draft_count", [](OwnedPlan& p) { p.seqs[1].draft_count = 1; }},
        {"emit_logits", [](OwnedPlan& p) { p.seqs[1].emit_logits = 1; }},
        {"reserved", [](OwnedPlan& p) { p.seqs[1].reserved = 1; }},
        {"token value", [](OwnedPlan& p) { p.tokens[8]++; }},
        {"token count", [](OwnedPlan& p) { p.tokens.push_back(0); }},
        {"cu_seqlens", [](OwnedPlan& p) { p.cu_seqlens[1]++; }},
        {"page index", [](OwnedPlan& p) { p.block_table[3].index++; }},
        {"page generation", [](OwnedPlan& p) { p.block_table[3].generation++; }},
        {"block_table length", [](OwnedPlan& p) { p.block_table.push_back({0, 1}); }},
        {"draft token", [](OwnedPlan& p) { p.draft_tokens.push_back(0); }},
        {"seq order", [](OwnedPlan& p) { std::swap(p.seqs[0], p.seqs[1]); }},
    };
    for (auto& [name, mut] : muts) {
        OwnedPlan p = base.owned();
        mut(p);
        if (canonical_bytes(p) == ref) {
            std::fprintf(stderr, "  canonical_bytes unchanged by %s\n", name);
            ++rt_test::failures();
        }
    }
    // Vector boundaries are length-prefixed: moving a token between vectors changes bytes.
    OwnedPlan a = base.owned();
    OwnedPlan b = base.owned();
    a.draft_tokens = {5};
    b.tokens.push_back(5);
    CHECK(canonical_bytes(a) != canonical_bytes(b));
}

RT_TEST(rejects_embed_spans) {
    // The engine takes token ids only; the three fields keep their place in the plan and its digest.
    Fixture f = base_recurrent();
    f.seqs[0].embed_count = 1;
    CHECK_FAILS(validate(f), RT_INVALID_ARGUMENT);
    f = base_recurrent();
    f.seqs[0].embed_offset = 1;
    CHECK_FAILS(validate(f), RT_INVALID_ARGUMENT);
    f = base_recurrent();
    rt_step_plan p = f.raw();
    p.embed_span_count = 1;
    CHECK_FAILS(copy_plan(p), RT_INVALID_ARGUMENT);
}

RT_TEST_MAIN()

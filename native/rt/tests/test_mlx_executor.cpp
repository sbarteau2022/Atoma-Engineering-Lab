// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/test_mlx_executor.cpp
// (copy of sandbox/mlx-executor, unchanged apart from this header).
// Intake IR-A-MLX-01 (ONE_MIND.md 4.6).
// Compares the MLX executor (v0, fresh-prefill only) against the CPU
// reference executor at toy scale. Not bit-identical by design (softmax and
// matmul accumulation order differ); checks a stated tolerance instead.
#include "rt_test.h"
#include "../rt_executor.h"
#include "../rt_mlx_executor.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace rt;

namespace {

constexpr uint32_t kPageTokens = 8;

// No sliding window, no kv_source sharing: the MLX executor v0 scope.
const rt_layer_desc kLayers[] = {
    rt_attn_layer(4, 2, 8, 6),
    rt_state_layer(20),
    rt_attn_layer(2, 2, 8, 0),
    rt_state_layer(12, RT_LAYER_MAMBA2),
};

rt_model_desc toy_model() {
    rt_model_desc m{};
    m.abi_version = RT_ABI_VERSION;
    m.layer_count = 4;
    m.layers = kLayers;
    m.hidden_size = 32;
    m.vocab_size = 48;
    m.recurrent_state_bytes = 20 + 12;
    m.dtype = RT_DTYPE_F32;
    return m;
}

struct Harness {
    rt_model_desc md;
    std::unique_ptr<Executor> ex;
    PagePool pages;
    SnapshotStore snaps;
    EmbedPool embeds;
    Harness(const rt_model_desc& m, std::unique_ptr<Executor> e)
        : md(m), ex(std::move(e)), pages(32, 0, ex->page_floats()), snaps(8, ex->snapshot_floats()),
          embeds(0, 0, m.hidden_size) {}
};

OwnedPlan build_plan(const Harness& h, const std::vector<std::vector<uint32_t>>& seqs_tokens,
                     const std::vector<uint64_t>& ids, const std::vector<rt_snapshot_ref>& snap_out) {
    OwnedPlan p;
    p.mode = RT_MODE_FAST;
    p.plan_id = 1;
    p.cu_seqlens.push_back(0);
    for (size_t i = 0; i < seqs_tokens.size(); ++i) {
        rt_seq_plan sp{};
        sp.seq_id = ids[i];
        sp.query_len = uint32_t(seqs_tokens[i].size());
        sp.context_len = 0;
        sp.first_position = 0;
        sp.block_offset = uint32_t(p.block_table.size());
        sp.block_count = uint32_t(ceil_div(uint64_t(sp.query_len), kPageTokens));
        sp.snapshot_out = snap_out[i];
        sp.emit_logits = 1;
        for (uint32_t b = 0; b < sp.block_count; ++b) {
            auto pg = const_cast<Harness&>(h).pages.alloc(1);
            p.block_table.push_back(pg[0]);
        }
        p.seqs.push_back(sp);
        p.tokens.insert(p.tokens.end(), seqs_tokens[i].begin(), seqs_tokens[i].end());
        p.cu_seqlens.push_back(uint32_t(p.tokens.size()));
    }
    PoolShape ps;
    ps.page_tokens = kPageTokens;
    ps.page_count = h.pages.page_count();
    ps.snapshot_count = h.snaps.count();
    validate_plan(p, model_shape(h.md), ps);
    return p;
}

}  // namespace

RT_TEST(mlx_matches_reference_within_tolerance) {
    rt_model_desc m = toy_model();
    Harness ref(m, make_reference_executor(m, kPageTokens));
    Harness mlx(m, make_mlx_executor(m, kPageTokens));

    const std::vector<std::vector<uint32_t>> toks = {
        {5, 17, 3, 3, 9, 40, 1, 0, 42, 11},
        {7, 8, 9, 2},
    };
    auto snr = ref.snaps.alloc(2);
    auto snm = mlx.snaps.alloc(2);
    OwnedPlan pr = build_plan(ref, toks, {1, 2}, {snr[0], snr[1]});
    OwnedPlan pm = build_plan(mlx, toks, {1, 2}, {snm[0], snm[1]});

    ExecOutput or_, om;
    ref.ex->execute(pr, ref.pages, ref.snaps, ref.embeds, or_);
    mlx.ex->execute(pm, mlx.pages, mlx.snaps, mlx.embeds, om);

    CHECK(or_.seqs.size() == om.seqs.size());
    for (size_t i = 0; i < or_.seqs.size(); ++i) {
        CHECK(or_.seqs[i].status == RT_OK);
        CHECK(om.seqs[i].status == RT_OK);
        CHECK(or_.seqs[i].logits.size() == om.seqs[i].logits.size());
        double max_abs = 0.0;
        for (size_t v = 0; v < or_.seqs[i].logits.size(); ++v)
            max_abs = std::max(max_abs, double(std::fabs(or_.seqs[i].logits[v] - om.seqs[i].logits[v])));
        CHECK(max_abs < 1e-2);  // COMPONENT-TESTED tolerance, not bit-identical
        uint32_t ref_best = 0, mlx_best = 0;
        for (size_t v = 1; v < or_.seqs[i].logits.size(); ++v) {
            if (or_.seqs[i].logits[v] > or_.seqs[i].logits[ref_best]) ref_best = uint32_t(v);
            if (om.seqs[i].logits[v] > om.seqs[i].logits[mlx_best]) mlx_best = uint32_t(v);
        }
        CHECK(ref_best == mlx_best);  // greedy argmax agrees
    }
}

RT_TEST(mlx_rejects_continuation_and_sliding_and_kv_sharing) {
    rt_model_desc m = toy_model();
    auto ex = make_mlx_executor(m, kPageTokens);
    Harness h(m, std::move(ex));
    auto sn = h.snaps.alloc(1);
    OwnedPlan p = build_plan(h, {{1, 2, 3}}, {1}, {sn[0]});
    const_cast<rt_seq_plan&>(p.seqs[0]).context_len = 3;  // pretend continuation
    ExecOutput o;
    h.ex->execute(p, h.pages, h.snaps, h.embeds, o);
    CHECK(o.seqs[0].status == RT_UNSUPPORTED);

    const rt_layer_desc sliding[] = {rt_attn_layer(2, 2, 8, 0, 4)};
    rt_model_desc sm = m;
    sm.layer_count = 1;
    sm.layers = sliding;
    sm.recurrent_state_bytes = 0;
    CHECK_FAILS(make_mlx_executor(sm, kPageTokens), RT_UNSUPPORTED);

    rt_layer_desc shared[] = {rt_attn_layer(4, 2, 8, 6), rt_attn_layer(4, 2, 8, 6)};
    shared[1].kv_source = 0;
    rt_model_desc km = m;
    km.layer_count = 2;
    km.layers = shared;
    km.recurrent_state_bytes = 0;
    CHECK_FAILS(make_mlx_executor(km, kPageTokens), RT_UNSUPPORTED);
}


// C1/C2 host writeback contract: host_row addresses rows of the resident pool array in place, per row (P0 page /
// snapshot slot), refuses out-of-range indices and refuses a pool whose array was taken out.
static float bf16_to_f32_bits(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

RT_TEST(pool_host_row_writes_in_place_per_row_and_refuses_bad_access) {
    for (bool bf16 : {true, false}) {
        PagePool pp(4, 0, 16, bf16);
        auto pg = pp.alloc(2);
        void* row = pp.host_row(pg[1].index);
        for (int i = 0; i < 16; ++i) {
            if (bf16) static_cast<uint16_t*>(row)[i] = uint16_t(0x3f80 + i);
            else static_cast<float*>(row)[i] = 1.0f + float(i);
        }
        float got[16], other[16];
        pp.read_floats(pg[1], got, 16);
        pp.read_floats(pg[0], other, 16);
        for (int i = 0; i < 16; ++i) {
            CHECK(got[i] == (bf16 ? bf16_to_f32_bits(uint16_t(0x3f80 + i)) : 1.0f + float(i)));
            CHECK(other[i] == 0.0f);  // neighbouring page untouched
        }
        CHECK_FAILS(pp.host_row(4), RT_INVALID_ARGUMENT);
        auto taken = pp.take_device_array();  // placeholder left behind: not the resident array
        CHECK_FAILS(pp.host_row(pg[0].index), RT_INVALID_ARGUMENT);
        pp.set_device_array(std::move(taken));
        CHECK(pp.host_row(pg[0].index) != nullptr);

        SnapshotStore ss(3, 8, bf16);
        auto sn = ss.alloc(1);
        void* srow = ss.host_row(sn[0].index);
        for (int i = 0; i < 8; ++i) {
            if (bf16) static_cast<uint16_t*>(srow)[i] = uint16_t(0x4000 + i);
            else static_cast<float*>(srow)[i] = 2.0f + float(i);
        }
        float sg[8];
        ss.read_floats(sn[0], sg, 8);
        for (int i = 0; i < 8; ++i) CHECK(sg[i] == (bf16 ? bf16_to_f32_bits(uint16_t(0x4000 + i)) : 2.0f + float(i)));
        CHECK_FAILS(ss.host_row(3), RT_INVALID_ARGUMENT);
        auto staken = ss.take_device_array();
        CHECK_FAILS(ss.host_row(sn[0].index), RT_INVALID_ARGUMENT);
        ss.set_device_array(std::move(staken));
    }
}

RT_TEST_MAIN()

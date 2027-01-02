// Provenance: written in Atoma-Engineering-Lab for packet T-S1a (ONE_MIND.md 3.4.5.2). No source counterpart.
//
// The persistent step program against the step built lazily, through the engine and the real-weight MLX
// executor. A small checkpoint is written here (a gated-delta layer, then an attention layer, each with a dense
// feed-forward, 8-bit affine weights) and opened by rt_engine_create_mlx_conv exactly as a real checkpoint is.
// The checkpoint's numbers are random: what is tested is that one engine with the program on and one with it off
// emit the same tokens and leave the same recurrent state, bit for bit, and that the program is traced once per
// key and replayed after. It says nothing about any model's output quality.
//
// On Linux this runs on MLX's CPU library with the gather attention read (the paged kernel is Metal-only); the
// M1 runs it again with Metal and the paged read (MC-T-S1a step 1).
#include "rt_abi.h"
#include "rt_mlx_device.h"
#include "rt_mlx_copy.h"
#include "rt_step_driver.h"
#include "rt_testing.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

// The sequences of these tests that run their single-token steps alone, through the program. Sequences 3 and 4 share
// a plan: on Metal (paged read for rows, gather read here) they run alone too; off Metal the rows pass takes the
// gather read (packet RES), so they run as rows of one pass and the program serves sequences 1 and 2 only.
static constexpr uint64_t kProgramSeqs = rt::kMlxMetal ? 4 : 2;

namespace {

namespace mx = mlx::core;
using namespace rt_drive;

constexpr uint32_t kHidden = 64, kVocab = 128, kWidth = 128;
constexpr uint32_t kHk = 2, kHv = 2, kDk = 32, kDv = 32, kConv = 4;
constexpr uint32_t kCd = 2 * kHk * kDk + kHv * kDv;  // 192 conv channels
constexpr uint64_t kStateBytes =
    4ull * (uint64_t(kHv) * kDv * kDk + uint64_t(kConv - 1) * kCd);  // 10496, the executor's own formula
constexpr uint32_t kPageTokens = 16;

Model gd_then_attention() {
    Model m;
    m.name = "gated-delta-then-attention";
    m.layers = {state(kStateBytes, RT_LAYER_GATED_DELTA), with_half_split(attn(4, 2, 16), false)};
    m.hidden = kHidden;
    m.vocab = kVocab;
    return m;
}

// Writes the checkpoint the model above reads, under prefix "language_model.", into one shard; returns its path.
std::string write_checkpoint(uint64_t seed) {
    std::unordered_map<std::string, mx::array> t;
    uint64_t n = seed;
    auto normal = [&n](mx::Shape s, float scale) { return mx::multiply(mx::random::normal(s, mx::float32, mx::random::key(++n)), mx::array(scale)); };
    auto qlinear = [&](const std::string& name, int out, int in, float scale) {
        const std::vector<mx::array> q = mx::quantize(normal({out, in}, scale), 64, 8);
        t.emplace(name + ".weight", q[0]);
        t.emplace(name + ".scales", mx::astype(q[1], mx::bfloat16));
        t.emplace(name + ".biases", mx::astype(q[2], mx::bfloat16));
    };
    auto norm = [&](const std::string& name, int d) {
        t.emplace(name, mx::astype(mx::add(mx::array(1.0f), normal({d}, 0.05f)), mx::bfloat16));
    };
    const std::string p = "language_model.model.";
    qlinear(p + "embed_tokens", kVocab, kHidden, 1.0f);
    norm(p + "norm.weight", kHidden);
    for (int i = 0; i < 2; ++i) {
        const std::string l = p + "layers." + std::to_string(i) + ".";
        norm(l + "input_layernorm.weight", kHidden);
        norm(l + "post_attention_layernorm.weight", kHidden);
        if (i == 0) {
            qlinear(l + "linear_attn.in_proj_qkv", kCd, kHidden, 0.2f);
            qlinear(l + "linear_attn.in_proj_z", kHv * kDv, kHidden, 0.2f);
            qlinear(l + "linear_attn.in_proj_a", kHv, kHidden, 0.2f);
            qlinear(l + "linear_attn.in_proj_b", kHv, kHidden, 0.2f);
            qlinear(l + "linear_attn.out_proj", kHidden, kHv * kDv, 0.2f);
            t.emplace(l + "linear_attn.conv1d.weight", mx::astype(normal({int(kCd), int(kConv), 1}, 0.3f), mx::bfloat16));
            t.emplace(l + "linear_attn.dt_bias", normal({int(kHv)}, 0.5f));
            t.emplace(l + "linear_attn.A_log", normal({int(kHv)}, 0.5f));
            norm(l + "linear_attn.norm.weight", kDv);
        } else {
            qlinear(l + "self_attn.q_proj", 4 * 16, kHidden, 0.2f);
            qlinear(l + "self_attn.k_proj", 2 * 16, kHidden, 0.2f);
            qlinear(l + "self_attn.v_proj", 2 * 16, kHidden, 0.2f);
            qlinear(l + "self_attn.o_proj", kHidden, 4 * 16, 0.2f);
        }
        qlinear(l + "mlp.gate_proj", kWidth, kHidden, 0.2f);
        qlinear(l + "mlp.up_proj", kWidth, kHidden, 0.2f);
        qlinear(l + "mlp.down_proj", kHidden, kWidth, 0.2f);
    }
    char path[] = "/tmp/rt-step-program-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        std::fprintf(stderr, "test: mkstemp failed\n");
        std::exit(2);
    }
    close(fd);
    const std::string file = std::string(path) + ".safetensors";
    std::rename(path, file.c_str());
    mx::save_safetensors(file, t);
    return file;
}

// Everything rt_engine_create_mlx_conv reads, held for the engine's construction.
struct Open {
    Model model = gd_then_attention();
    rt_model_desc m{};
    std::string shard;
    const char* shards[1]{};
    rt_weights_desc w{};
    rt_weight_conventions cv{};
    rt_mlx_settings st{};
    rt_pool_desc pool{};

    explicit Open(const std::string& path) : shard(path) {
        m = model.desc();
        m.dtype = RT_DTYPE_BF16;
        m.weights_manifest = "the checkpoint written by this test";
        shards[0] = shard.c_str();
        w.abi_version = RT_ABI_VERSION;
        w.tensor_naming = RT_TENSORS_SAFETENSORS_V1;
        w.shard_count = 1;
        w.shards = shards;
        w.prefix = "language_model.";
        w.quant_group_size = 64;
        w.quant_bits = 8;
        w.norm_eps = 1e-6f;
        w.tie_embeddings = 1;
        w.gd_key_heads = kHk;
        w.gd_value_heads = kHv;
        w.gd_key_dim = kDk;
        w.gd_value_dim = kDv;
        w.gd_conv_kernel = kConv;
        cv.abi_version = RT_ABI_VERSION;
        cv.ffn_activation = RT_ACT_SILU;
        cv.gd_conv_activation = RT_ACT_SILU;
        cv.gd_gate_activation = RT_ACT_SILU;
        cv.gd_conv_layout = RT_CONV_LAYOUT_CHANNEL_KERNEL;
        cv.gd_l2_eps = 1e-6f;
        st.abi_version = RT_ABI_VERSION;
        st.attn_read = RT_MLX_ATTN_GATHER_SDPA;  // the paged read is a Metal kernel
        st.moe_path = RT_MLX_MOE_DECODE_FAST;
        pool.page_tokens = kPageTokens;
        pool.page_count = 64;
        pool.snapshot_count = 16;
        pool.max_in_flight = 1;
        pool.executor = RT_EXECUTOR_MLX;
    }
    Driver::EngineFactory factory() {
        return [this](rt_complete_fn cb, void* ctx, rt_error* err) {
            return rt_engine_create_mlx_conv(&m, &w, &cv, &st, &pool, cb, ctx, err);
        };
    }
};

struct Counts {
    uint32_t mode = 0;
    uint64_t programs = 0, steps = 0, traces = 0, stacked = 0;
};
Counts counts(rt_engine* e) {
    Counts c;
    rt_error err{};
    if (rt_engine_step_program_get(e, &c.mode, &c.programs, &c.steps, &c.traces, &c.stacked, &err) != RT_OK)
        die("rt_engine_step_program_get", err);
    return c;
}

struct Outcome {
    std::vector<std::vector<uint32_t>> emitted;
    std::vector<std::vector<uint8_t>> state;  // each sequence's recurrent state after its last step
};

// Runs each group of sequences to the end before the next group starts. A group of two shares its steps' plans;
// with the paged read their single-token steps go through the rows pass, which the program does not take, and with
// the gather read (this file, on Linux) each still runs alone.
Outcome run(Open& o, Driver& d, const std::vector<std::vector<uint64_t>>& groups, uint32_t prompt_len,
            uint32_t decode_steps) {
    Outcome out;
    uint64_t plan_id = 0;
    for (const std::vector<uint64_t>& g : groups) {
        std::vector<Seq> seqs;
        for (uint64_t id : g) {
            Seq s;
            s.id = id;
            s.next = prompt(id * 7919, prompt_len, kVocab);
            s.sample.kind = RT_SAMPLE_GREEDY;
            seqs.push_back(s);
        }
        StepBuf b;
        for (uint32_t step = 0; step <= decode_steps; ++step) {
            d.build(b, seqs, ++plan_id, 0);
            d.run(b, rt_collect);
            d.advance(b, seqs);
        }
        for (Seq& s : seqs) {
            out.emitted.push_back(s.emitted);
            std::vector<uint8_t> bytes(kStateBytes);
            rt_error err{};
            if (rt_snapshot_read_raw(d.engine(), s.snap, bytes.data(), bytes.size(), &err) != RT_OK)
                die("rt_snapshot_read_raw", err);
            out.state.push_back(std::move(bytes));
        }
    }
    (void)o;
    return out;
}

// How many of the state's floats differ between two runs of a sequence, and the first of them.
size_t state_difference(const std::vector<uint8_t>& x, const std::vector<uint8_t>& y, size_t i) {
    const float* fa = reinterpret_cast<const float*>(x.data());
    const float* fb = reinterpret_cast<const float*>(y.data());
    size_t first = 0, count = 0;
    for (size_t f = 0; f < kStateBytes / 4; ++f)
        if (std::memcmp(fa + f, fb + f, 4) != 0 && count++ == 0) first = f;
    if (count)
        std::fprintf(stderr, "  sequence %zu: %zu of %llu floats differ, first at %zu (%a vs %a)\n", i, count,
                     (unsigned long long)(kStateBytes / 4), first, double(fa[first]), double(fb[first]));
    return count;
}

Outcome run_mode(const std::string& shard, uint32_t mode, const std::vector<std::vector<uint64_t>>& groups,
                 uint32_t prompt_len, uint32_t steps, Counts& c, uint32_t math = RT_MATH_LIBRARY,
                 uint64_t* pinned_nodes = nullptr) {
    Open o(shard);
    Driver d(o.model, kPageTokens, o.factory());
    rt_error err{};
    if (rt_engine_set_step_program(d.engine(), mode, &err) != RT_OK) die("rt_engine_set_step_program", err);
    if (rt_engine_set_math(d.engine(), math, &err) != RT_OK) die("rt_engine_set_math", err);
    Outcome out = run(o, d, groups, prompt_len, steps);
    c = counts(d.engine());
    uint32_t got = 99;
    uint64_t nodes = 0;
    if (rt_engine_math_get(d.engine(), &got, &nodes, &err) != RT_OK) die("rt_engine_math_get", err);
    if (got != math) die("rt_engine_math_get: mode", err);
    if (pinned_nodes) *pinned_nodes = nodes;
    return out;
}

// What the program guarantees, and what it does not (CI run of 40fd6ab, 2026-12-19). A program run replays itself
// bit for bit, and stacking the projections changes no bit of it. Against the lazy step the tokens are the same, but
// the bits of the state are the same only where MLX computes a fused kernel the way it computes the separate ops:
// on the Linux CPU library a fused kernel is C++ compiled on the host (g++ -O3, the host's libm for exp), while a
// separate op is the library's own vectorized kernel, so the last bits of exp and of what follows can differ by host
// (they matched on the cloud's Ubuntu 24.04 and differed on CI's 26.04). There the state difference is printed, not
// asserted; on Apple (Metal) it is asserted, and R-033 of packet MC-T-S1a measures it on the served model.
RT_TEST(the_program_replays_itself_and_keeps_the_lazy_tokens) {
    const std::string shard = write_checkpoint(11);
    // Sequence 1 alone, then sequence 2 alone with another prompt of the same length (every key it needs is
    // already traced), then sequences 3 and 4 in the same plans. 20 decode steps from a 7-token prompt cross a
    // page.
    const std::vector<std::vector<uint64_t>> groups = {{1}, {2}, {3, 4}};
    const uint32_t prompt_len = 7, steps = 20;

    Counts ca, cb, cc, cd;
    const Outcome a = run_mode(shard, RT_STEP_PROGRAM_OFF, groups, prompt_len, steps, ca);
    const Outcome b = run_mode(shard, RT_STEP_PROGRAM_COMPILED, groups, prompt_len, steps, cb);
    const Outcome b2 = run_mode(shard, RT_STEP_PROGRAM_COMPILED, groups, prompt_len, steps, cc);
    const Outcome f = run_mode(shard, RT_STEP_PROGRAM_FUSED, groups, prompt_len, steps, cd);
    CHECK(ca.mode == RT_STEP_PROGRAM_OFF && ca.programs == 0 && ca.steps == 0 && ca.traces == 0 && ca.stacked == 0);

    CHECK(a.emitted.size() == 4 && b.emitted.size() == 4 && b2.emitted.size() == 4 && f.emitted.size() == 4);
    size_t lazy_diff = 0;
    for (size_t i = 0; i < 4 && i < a.emitted.size() && i < b.emitted.size() && i < b2.emitted.size() &&
                       i < f.emitted.size();
         ++i) {
        CHECK(a.emitted[i].size() == steps + 1);
        CHECK(a.emitted[i] == b.emitted[i]);    // the program keeps the lazy step's tokens
        CHECK(b.emitted[i] == b2.emitted[i]);   // and replays itself
        CHECK(b.state[i] == b2.state[i]);
        CHECK(b.emitted[i] == f.emitted[i]);    // stacking the projections changes no bit
        CHECK(b.state[i] == f.state[i]);
        if (b.state[i] != f.state[i]) state_difference(b.state[i], f.state[i], i);
        lazy_diff += state_difference(a.state[i], b.state[i], i);
    }
#if defined(__APPLE__)
    CHECK(lazy_diff == 0);
#else
    std::fprintf(stderr, "  program vs lazy step on this host: %zu state floats differ (not asserted off Apple)\n",
                 lazy_diff);
#endif
    // The tokens are not all one value: the comparison has something to tell apart.
    bool varied = false;
    for (uint32_t t : a.emitted[0]) varied = varied || t != a.emitted[0][0];
    CHECK(varied);
    CHECK(a.emitted[0] != a.emitted[1]);

    // Every sequence that ran alone ran its 20 single-token steps through the program (kProgramSeqs). The gather
    // read keys each context length, so sequence 1 traced 20 keys and the others replayed all of them.
    for (const Counts* c : {&cb, &cc, &cd}) {
        CHECK(c->steps == kProgramSeqs * steps);
        CHECK(c->programs == steps);
        CHECK(c->traces == steps);
    }
    CHECK(cb.mode == RT_STEP_PROGRAM_COMPILED && cb.stacked == 0);
    // The model has one attention layer (q|k|v), one gated-delta layer (its four input projections) and a dense
    // feed-forward in each (gate|up): four groups.
    CHECK(cd.mode == RT_STEP_PROGRAM_FUSED && cd.stacked == 4);
    std::fprintf(stderr, "  step program: programs=%llu steps=%llu traces=%llu stacked=%llu\n",
                 (unsigned long long)cd.programs, (unsigned long long)cd.steps, (unsigned long long)cd.traces,
                 (unsigned long long)cd.stacked);
    std::remove(shard.c_str());
}

// What the last step added to a snapshot's state (packet STATE-ADD), empty when the engine does not say.
std::vector<uint8_t> added_to(rt_engine* e, rt_snapshot_ref snap) {
    rt_state_lease* lease = nullptr;
    uint32_t parts = 0;
    rt_error err{};
    if (rt_snapshot_update_lease(e, snap, &lease, &parts, &err) != RT_OK) die("rt_snapshot_update_lease", err);
    std::vector<uint8_t> out;
    if (!lease) return out;
    std::vector<const void*> data(parts);
    std::vector<uint64_t> bytes(parts);
    if (rt_state_lease_read(lease, data.data(), bytes.data(), parts, &err) != RT_OK) die("rt_state_lease_read", err);
    for (uint32_t i = 0; i < parts; ++i) {
        const auto* b = static_cast<const uint8_t*>(data[i]);
        out.insert(out.end(), b, b + bytes[i]);
    }
    rt_state_lease_free(lease);
    return out;
}

std::vector<float> state_of(rt_engine* e, rt_snapshot_ref snap) {
    std::vector<float> out(kStateBytes / 4);
    rt_error err{};
    if (rt_snapshot_read_raw(e, snap, out.data(), kStateBytes, &err) != RT_OK) die("rt_snapshot_read_raw", err);
    return out;
}

// The largest distance between a step's state and the state made again from the state before it and what the step says
// it added: the convolution's window moved on by the new row, and the recurrence S = g S, S += beta (v - S k) k'.
float distance_to_rebuilt(const std::vector<float>& before, const std::vector<uint8_t>& added,
                          const std::vector<float>& after) {
    constexpr size_t kSt = size_t(kHv) * kDv * kDk, kK = kHk * kDk, kV = kHv * kDv;
    CHECK(added.size() == 2 * (kCd + kK + kV + kHv) + 4 * kHv);  // bfloat16, but for g
    size_t at = 0;
    const auto next = [&](size_t bytes) {
        uint32_t bits = 0;
        std::memcpy(&bits, added.data() + at, bytes);
        at += bytes;
        if (bytes == 2) bits <<= 16;  // bfloat16
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    std::vector<float> want(before);
    std::copy(before.begin() + kSt + kCd, before.end(), want.begin() + kSt);
    for (size_t i = 0; i < kCd; ++i) want[kSt + (kConv - 2) * kCd + i] = next(2);
    std::vector<float> k(kK), v(kV), g(kHv), beta(kHv);
    for (float& x : k) x = next(2);
    for (float& x : v) x = next(2);
    for (float& x : g) x = next(4);
    for (float& x : beta) x = next(2);
    CHECK(at == added.size());
    for (size_t h = 0; h < kHv; ++h)
        for (size_t d = 0; d < kDv; ++d) {
            float* row = &want[(h * kDv + d) * kDk];
            const float* key = &k[(h * kHk / kHv) * kDk];
            float seen = 0;
            for (size_t j = 0; j < kDk; ++j) seen += (row[j] *= g[h]) * key[j];
            for (size_t j = 0; j < kDk; ++j) row[j] += beta[h] * (v[h * kDv + d] - seen) * key[j];
        }
    for (size_t i = kSt; i < want.size(); ++i) CHECK(want[i] == after[i]);
    float most = 0;
    for (size_t i = 0; i < kSt; ++i) most = std::max(most, std::abs(want[i] - after[i]));
    return most;
}

// Packet STATE-ADD. A step of one token says what it added to the state, and that with the state before it is the state
// after it: in a pass of its own, as a row of a pass, and through the step program. A prompt does not say.
RT_TEST(a_step_of_one_token_says_what_it_added_to_the_state) {
    const std::string shard = write_checkpoint(11);
    std::vector<std::vector<std::vector<uint8_t>>> all;  // by run, then step, sequence 1's
    for (const auto& [mode, ids] : std::vector<std::pair<uint32_t, std::vector<uint64_t>>>{
             {RT_STEP_PROGRAM_OFF, {1}}, {RT_STEP_PROGRAM_OFF, {1, 2}}, {RT_STEP_PROGRAM_COMPILED, {1}}}) {
        Open o(shard);
        Driver d(o.model, kPageTokens, o.factory());
        rt_error err{};
        if (rt_engine_set_step_program(d.engine(), mode, &err) != RT_OK) die("rt_engine_set_step_program", err);
        std::vector<Seq> seqs;
        for (uint64_t id : ids) {
            Seq s;
            s.id = id;
            s.next = prompt(id * 7919, 7, kVocab);
            s.sample.kind = RT_SAMPLE_GREEDY;
            seqs.push_back(s);
        }
        StepBuf b;
        d.build(b, seqs, 1, 0);
        d.run(b, rt_collect);
        d.advance(b, seqs);
        for (const Seq& s : seqs) CHECK(added_to(d.engine(), s.snap).empty());
        all.emplace_back();
        for (uint64_t step = 0; step < 12; ++step) {
            std::vector<std::vector<float>> before;
            for (const Seq& s : seqs) before.push_back(state_of(d.engine(), s.snap));
            d.build(b, seqs, step + 2, 0);
            d.run(b, rt_collect);
            d.advance(b, seqs);
            for (size_t i = 0; i < seqs.size(); ++i) {
                const std::vector<uint8_t> added = added_to(d.engine(), seqs[i].snap);
                CHECK(!added.empty() && added.size() < kStateBytes / 8);
                if (added.empty()) return;
                const float off = distance_to_rebuilt(before[i], added, state_of(d.engine(), seqs[i].snap));
                CHECK(off < 1e-3f);
                CHECK(added == added_to(d.engine(), seqs[i].snap));  // reading the state took nothing
                if (i == 0) all.back().push_back(added);
            }
        }
    }
    CHECK(all[0] == all[1]);  // alone, and as a row
#if defined(__APPLE__)
    CHECK(all[0] == all[2]);  // off Apple a fused kernel's last bits differ by host, as above
#endif
    CHECK(all[0][0] != all[0][1]);
    std::remove(shard.c_str());
}

// Packet T-S1c (ONE_MIND.md 3.4.5.3): with the pinned math the ops whose bits the CPU library's fused kernels
// changed (silu, swiglu, the sigmoid gate, the gated-delta gates) are custom nodes that compile does not fuse, so the
// program and the lazy step run the same code for them. Prediction H-PM-2: their states are then bit-equal on
// every host, where the library math's are only on Apple. Against the library math the pinned run is a different
// computation (closer to the exact graph, test_mlx_pmath): its tokens are reported, not asserted.
RT_TEST(pinned_math_makes_the_program_and_the_lazy_step_bit_equal) {
    const std::string shard = write_checkpoint(11);
    const std::vector<std::vector<uint64_t>> groups = {{1}, {2}, {3, 4}};
    const uint32_t prompt_len = 7, steps = 20;
    Counts cl, ca, cb, cf;
    uint64_t na = 0, nb = 0, nf = 0, nl = 0;
    const Outcome lib = run_mode(shard, RT_STEP_PROGRAM_OFF, groups, prompt_len, steps, cl, RT_MATH_LIBRARY, &nl);
    const Outcome a = run_mode(shard, RT_STEP_PROGRAM_OFF, groups, prompt_len, steps, ca, RT_MATH_PINNED, &na);
    const Outcome b = run_mode(shard, RT_STEP_PROGRAM_COMPILED, groups, prompt_len, steps, cb, RT_MATH_PINNED, &nb);
    const Outcome f = run_mode(shard, RT_STEP_PROGRAM_FUSED, groups, prompt_len, steps, cf, RT_MATH_PINNED, &nf);
    CHECK(nl == 0);
    CHECK(na > 0 && nb > 0 && nf > 0);
    CHECK(cb.steps == kProgramSeqs * steps && cf.steps == kProgramSeqs * steps);
    size_t lazy_diff = 0, tokens_vs_library = 0, state_vs_library = 0;
    CHECK(a.emitted.size() == 4 && b.emitted.size() == 4 && f.emitted.size() == 4 && lib.emitted.size() == 4);
    for (size_t i = 0; i < 4 && i < a.emitted.size() && i < b.emitted.size() && i < f.emitted.size() &&
                       i < lib.emitted.size();
         ++i) {
        CHECK(a.emitted[i] == b.emitted[i]);
        CHECK(b.emitted[i] == f.emitted[i]);
        CHECK(b.state[i] == f.state[i]);
        lazy_diff += state_difference(a.state[i], b.state[i], i);
        for (size_t t = 0; t < a.emitted[i].size() && t < lib.emitted[i].size(); ++t)
            tokens_vs_library += a.emitted[i][t] != lib.emitted[i][t];
        state_vs_library += a.state[i] != lib.state[i];
    }
    CHECK(lazy_diff == 0);
    std::fprintf(stderr, "  pinned: program vs lazy %zu state floats differ; pinned nodes lazy=%llu compiled=%llu "
                         "fused=%llu; vs library math: %zu of %u tokens differ, %zu of 4 states differ\n",
                 lazy_diff, (unsigned long long)na, (unsigned long long)nb, (unsigned long long)nf, tokens_vs_library,
                 4 * (steps + 1), state_vs_library);
    std::remove(shard.c_str());
}

// Packet T-S1d (ONE_MIND.md 3.4.5.4): with RT_MATH_EXACT every quantized product of the step is the exact kernel,
// whose sums are integer sums. The lazy step, the compiled program and the fused program (stacked weights, where the
// library kernel changed 74 to 82 replies on Metal) give the same tokens and the same state bits.
RT_TEST(exact_math_makes_lazy_compiled_and_fused_bit_equal) {
    const std::string shard = write_checkpoint(13);
    const std::vector<std::vector<uint64_t>> groups = {{1}, {2}, {3, 4}};
    const uint32_t prompt_len = 7, steps = 20;
    Counts ca, cb, cf, cp;
    uint64_t na = 0, nb = 0, nf = 0, np = 0;
    const Outcome p = run_mode(shard, RT_STEP_PROGRAM_OFF, groups, prompt_len, steps, cp, RT_MATH_PINNED, &np);
    const Outcome a = run_mode(shard, RT_STEP_PROGRAM_OFF, groups, prompt_len, steps, ca, RT_MATH_EXACT, &na);
    const Outcome b = run_mode(shard, RT_STEP_PROGRAM_COMPILED, groups, prompt_len, steps, cb, RT_MATH_EXACT, &nb);
    const Outcome f = run_mode(shard, RT_STEP_PROGRAM_FUSED, groups, prompt_len, steps, cf, RT_MATH_EXACT, &nf);
    CHECK(na > np && nb > 0 && nf > 0);
    CHECK(a.emitted.size() == 4 && b.emitted.size() == 4 && f.emitted.size() == 4 && p.emitted.size() == 4);
    size_t tokens_vs_pinned = 0;
    for (size_t i = 0; i < 4 && i < a.emitted.size() && i < b.emitted.size() && i < f.emitted.size() &&
                       i < p.emitted.size();
         ++i) {
        CHECK(a.emitted[i] == b.emitted[i]);
        CHECK(a.emitted[i] == f.emitted[i]);
        CHECK(state_difference(a.state[i], b.state[i], i) == 0);
        CHECK(state_difference(a.state[i], f.state[i], i) == 0);
        for (size_t t = 0; t < a.emitted[i].size() && t < p.emitted[i].size(); ++t)
            tokens_vs_pinned += a.emitted[i][t] != p.emitted[i][t];
    }
    std::fprintf(stderr, "  exact: lazy = compiled = fused in tokens and state; exact nodes lazy=%llu; vs pinned "
                         "library products: %zu of %u tokens differ\n",
                 (unsigned long long)na, tokens_vs_pinned, 4 * (steps + 1));
    std::remove(shard.c_str());
}

// The per-step profile (`--step-profile`, ONE_MIND.md 3.4.5.5 H-FX-5) splits a step's eval into the host's encode
// (async_eval) and the wait after it. It only times: with it on, the tokens and the state are those of a run without
// it, with the overlapped step on and off.
RT_TEST(the_step_profile_changes_no_token_or_state_byte) {
    const std::string shard = write_checkpoint(13);
    const std::vector<std::vector<uint64_t>> groups = {{1}, {2}, {3, 4}, {5, 6}};
    auto go = [&](uint32_t profile, uint32_t overlap) {
        Open o(shard);
        o.st.profile = profile;
        Driver d(o.model, kPageTokens, o.factory());
        rt_error err{};
        if (rt_engine_set_overlap(d.engine(), overlap, &err) != RT_OK) die("rt_engine_set_overlap", err);
        return run(o, d, groups, 5, 6);
    };
    for (uint32_t overlap : {0u, 1u}) {
        const Outcome plain = go(0, overlap), timed = go(1, overlap);
        CHECK(plain.emitted == timed.emitted);
        CHECK(plain.state == timed.state);
    }
}

RT_TEST(fresh_prefill_pipeline_preserves_outputs_and_requires_explicit_opt_in) {
    if (std::string(rt::kMlxBackendName) == "mlx-cuda") return;
    const std::string shard = write_checkpoint(29);
    auto go = [&](bool pipe, bool hold, uint32_t prompt_len, uint64_t expected) {
        Open o(shard);
        Driver d(o.model, kPageTokens, o.factory());
        rt_error err{};
        auto* e = d.engine();
        CHECK(rt_engine_enable_prefill_pipeline(e, &err) == RT_UNSUPPORTED);
        CHECK(rt_engine_set_overlap(e, 1, &err) == RT_OK);
        CHECK(rt_engine_set_state_residency(e, 1, &err) == RT_OK);
        if (pipe) CHECK(rt_engine_enable_prefill_pipeline(e, &err) == RT_OK);
        if (hold) CHECK(rt_engine_hold_ahead(e, 1, &err) == RT_OK);
        auto outcome = run(o, d, {{1}, {2, 3, 4}, {5, 6}}, prompt_len, 2);
        uint64_t count = 99;
        CHECK(rt_engine_prefill_pipelined(e, &count, &err) == RT_OK);
        CHECK(count == expected);
        CHECK(rt_engine_enable_prefill_pipeline(e, &err) == RT_BUSY);
        return outcome;
    };
    for (uint32_t len : {1u, 5u, 64u, 65u}) {
        auto baseline = go(false, false, len, 0);
        auto piped = go(true, false, len, len >= 2 && len <= 64 ? 3 : 0);
        CHECK(baseline.emitted == piped.emitted && baseline.state == piped.state);
    }
    go(true, true, 5, 0);
    std::remove(shard.c_str());
}

RT_TEST(fresh_prefill_preserves_each_cache_row_and_falls_back_as_a_whole) {
    if (std::string(rt::kMlxBackendName) == "mlx-cuda") return;
    const std::string shard = write_checkpoint(30);
    auto compare = [&](std::vector<uint32_t> lengths, bool logits, uint64_t expected) {
        auto serve = [&](bool pipe) {
            Open o(shard);
            Driver d(o.model, kPageTokens, o.factory());
            rt_error err{};
            auto* e = d.engine();
            CHECK(rt_engine_set_overlap(e, 1, &err) == RT_OK);
            if (pipe) CHECK(rt_engine_enable_prefill_pipeline(e, &err) == RT_OK);
            std::vector<Seq> seqs;
            for (uint32_t len : lengths) {
                Seq s;
                s.id = seqs.size() + 1;
                s.next = prompt(s.id * 7919, len, kVocab);
                s.sample.kind = RT_SAMPLE_GREEDY;
                seqs.push_back(s);
            }
            StepBuf b;
            d.build(b, seqs, 1, logits);
            d.run(b, rt_collect);
            d.advance(b, seqs);
            uint64_t count = 99;
            CHECK(rt_engine_prefill_pipelined(e, &count, &err) == RT_OK);
            CHECK(count == (pipe ? expected : 0));
            const auto bytes = rt_page_row_bytes(e);
            CHECK(bytes > 0);
            std::vector<uint8_t> kv;
            for (const auto& s : seqs) {
                for (uint32_t i = 0; i < s.context_len; ++i) {
                    kv.resize(kv.size() + bytes);
                    CHECK(rt_page_row(e, s.pages[i / kPageTokens], nullptr, i % kPageTokens,
                                      kv.data() + kv.size() - bytes, bytes, &err) == RT_OK);
                }
            }
            return std::make_pair(std::move(kv), std::make_pair(b.rtokens, b.rlogits));
        };
        CHECK(serve(false) == serve(true));
    };
    compare({2, 3, 16, 17, 4, 32, 63, 64}, false, 7);
    compare({4, 1, 5}, false, 0);
    compare({4, 65, 5}, false, 0);
    compare({4, 5, 6}, true, 0);
    compare(std::vector<uint32_t>(9, 2), false, 0);
    std::remove(shard.c_str());
}

// This tiny checkpoint uses gather attention. Its multi-row arm runs off Metal.
// Keep prior snapshots allocated as om-drive does. Freeing them on each advance
// invalidates every held pass and would never test a successful handoff.
RT_TEST(profiled_rows_follow_a_reordered_pass_then_abandon_it_on_pool_change) {
    if (rt::kMlxMetal) return;
    const std::string shard = write_checkpoint(21);
    Open o(shard);
    Driver plain(o.model, kPageTokens, o.factory());
    const Outcome want = run(o, plain, {{1, 2}}, 5, 5);
    o.st.profile = 1;
    Driver d(o.model, kPageTokens, o.factory());
    rt_error err{};
    CHECK(rt_engine_set_overlap(d.engine(), 1, &err) == RT_OK);
    std::vector<Seq> seqs(2);
    for (size_t i = 0; i < 2; ++i) {
        seqs[i].id = i + 1;
        seqs[i].next = prompt((i + 1) * 7919, 5, kVocab);
        seqs[i].sample.kind = RT_SAMPLE_GREEDY;
    }
    StepBuf b;
    // Nonconsecutive IDs make a guessed producer (plan - 1) visibly wrong.
    for (uint64_t step = 0; step <= 5; ++step) {
        if (step == 2) std::swap(seqs[0], seqs[1]);
        d.build(b, seqs, 100 + 3 * step, 0);
        d.run(b, rt_collect);
        // Step 3 frees the previous snapshots, invalidating its queued successor.
        if (step != 3)
            for (Seq& s : seqs) s.snap = {};
        d.advance(b, seqs);
    }
    rt_overlap_stats stats{};
    CHECK(rt_engine_overlap_get(d.engine(), &stats, &err) == RT_OK);
    CHECK(stats.used == 6 && stats.dropped == 2 && stats.held == 2);
    for (const Seq& s : seqs) {
        CHECK(s.emitted == want.emitted[s.id - 1]);
        std::vector<uint8_t> bytes(kStateBytes);
        CHECK(rt_snapshot_read_raw(d.engine(), s.snap, bytes.data(), bytes.size(), &err) == RT_OK);
        CHECK(bytes == want.state[s.id - 1]);
    }
}

RT_TEST(small_kv_and_state_writes_preserve_strides_and_byte_order) {
#if defined(RT_MLX_DEVICE_CPU) && defined(__linux__)
    CHECK(rt::rt_serial_kv(1, 8192));
#else
    CHECK(!rt::rt_serial_kv(1, 8192));
#endif
    CHECK(!rt::rt_serial_kv(1, 8193));
    CHECK(!rt::rt_serial_kv(2, 1));
    auto a = mx::reshape(mx::arange(24), {2, 3, 4});
    auto b = mx::transpose(a, {0, 2, 1});
    mx::eval(a, b);
    std::vector<uint8_t> actual{77};
    rt::rt_append_bytes_at(a, {1, 1}, actual);
    rt::rt_append_bytes_at(b, {0}, actual);
    rt::rt_append_bytes_at(a, {1, 2, 3}, actual);
    const int32_t expected[] = {16, 17, 18, 19, 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 23};
    CHECK(actual.size() == 1 + sizeof(expected));
    CHECK(actual[0] == 77 && !std::memcmp(actual.data() + 1, expected, sizeof(expected)));
}

RT_TEST(holding_a_successor_consumes_the_current_pass_and_rearms) {
    if (rt::kMlxMetal) return;
    const std::string shard = write_checkpoint(23);
    Open o(shard);
    Driver plain(o.model, kPageTokens, o.factory());
    const Outcome want = run(o, plain, {{1, 2}}, 5, 5);
    Driver d(o.model, kPageTokens, o.factory());
    rt_error err{};
    CHECK(rt_engine_set_overlap(d.engine(), 1, &err) == RT_OK);
    std::vector<Seq> seqs(2);
    for (size_t i = 0; i < seqs.size(); ++i) {
        seqs[i].id = i + 1;
        seqs[i].next = prompt((i + 1) * 7919, 5, kVocab);
        seqs[i].sample.kind = RT_SAMPLE_GREEDY;
    }
    StepBuf b;
    for (uint64_t step = 0; step <= 5; ++step) {
        const bool hold = step == 2 || step == 5;
        CHECK(rt_engine_hold_ahead(d.engine(), hold, &err) == RT_OK);
        d.build(b, seqs, 1 + step, 0);
        d.run(b, rt_collect);
        for (Seq& s : seqs) s.snap = {};
        d.advance(b, seqs);
        rt_overlap_stats stats{};
        CHECK(rt_engine_overlap_get(d.engine(), &stats, &err) == RT_OK);
        CHECK(stats.held == (step == 0 || hold ? 0u : 2u));
        CHECK(stats.dropped == 0);
        CHECK(stats.enqueued == stats.used + stats.held);
        if (step == 5) CHECK(stats.used == 6);
    }
    for (const Seq& s : seqs) {
        CHECK(s.emitted == want.emitted[s.id - 1]);
        std::vector<uint8_t> bytes(kStateBytes);
        CHECK(rt_snapshot_read_raw(d.engine(), s.snap, bytes.data(), bytes.size(), &err) == RT_OK);
        CHECK(bytes == want.state[s.id - 1]);
    }
}

// Packet OWN-STATE. A state is read three ways: from the arrays the last step left, from a copy of its row in the store
// (a prompt that comes back: here every state is taken out and put back after each step, so its row is all there is),
// and, with residency off, from the store itself. One sequence alone and two in one pass; the same tokens and states.
RT_TEST(a_state_read_back_from_the_store_gives_the_same_bits) {
    const std::string shard = write_checkpoint(17);
    enum Way { HELD, PUT_BACK, OFF };
    auto go = [&](Way way) {
        Open o(shard);
        Driver d(o.model, kPageTokens, o.factory());
        rt_error err{};
        if (rt_engine_set_state_residency(d.engine(), way != OFF, &err) != RT_OK) die("set_state_residency", err);
        Outcome out;
        uint64_t plan_id = 0;
        for (const std::vector<uint64_t>& g : std::vector<std::vector<uint64_t>>{{1}, {2, 3}}) {
            std::vector<Seq> seqs;
            for (uint64_t id : g) {
                Seq s;
                s.id = id;
                s.next = prompt(id * 7919, 7, kVocab);
                s.sample.kind = RT_SAMPLE_GREEDY;
                seqs.push_back(s);
            }
            StepBuf b;
            for (uint32_t step = 0; step <= 12; ++step) {
                d.build(b, seqs, ++plan_id, 0);
                d.run(b, rt_collect);
                d.advance(b, seqs);
                for (Seq& s : seqs) {
                    if (step < 12 && way != PUT_BACK) continue;
                    std::vector<uint8_t> bytes(kStateBytes);
                    if (rt_snapshot_read_raw(d.engine(), s.snap, bytes.data(), bytes.size(), &err) != RT_OK)
                        die("rt_snapshot_read_raw", err);
                    if (rt_snapshot_write_raw(d.engine(), s.snap, bytes.data(), bytes.size(), &err) != RT_OK)
                        die("rt_snapshot_write_raw", err);
                    if (step == 12) out.state.push_back(std::move(bytes));
                }
            }
            for (Seq& s : seqs) out.emitted.push_back(s.emitted);
        }
        return out;
    };
    const Outcome held = go(HELD), back = go(PUT_BACK), off = go(OFF);
    CHECK(held.emitted.size() == 3 && held.state.size() == 3);
    CHECK(back.emitted == held.emitted);
    CHECK(back.state == held.state);
    CHECK(off.emitted == held.emitted);
    CHECK(off.state == held.state);
    CHECK(held.state[0] != held.state[1]);  // the comparison has something to tell apart
    std::remove(shard.c_str());
}

// ESY-12 (evidence/crate-audit/om-engine-sys/PREREG-FIX.txt). While the gate is shut, whatever the executor enqueues
// ahead does not end. No call a caller makes may wait for it, neither when it is only held nor when a step has taken it.
std::mutex g_gate_mu;
std::condition_variable g_gate_cv;
bool g_gate_shut = false;
void at_gate() {
    std::unique_lock<std::mutex> lk(g_gate_mu);
    g_gate_cv.wait(lk, [] { return !g_gate_shut; });
}
void gate(bool shut) {
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_gate_shut = shut;
    }
    g_gate_cv.notify_all();
    if (shut) rt_testing_in_ahead(at_gate);
    else rt_testing_in_ahead(nullptr);
}
// The status of `call`, or -1000 when it was still waiting after 5 s (the gate is then opened to let it go).
int32_t at_once(const std::function<int32_t()>& call) {
    std::future<int32_t> f = std::async(std::launch::async, call);
    if (f.wait_for(std::chrono::seconds(5)) == std::future_status::ready) return f.get();
    gate(false);
    f.get();
    return -1000;
}

RT_TEST(a_hung_pass_ahead_holds_up_no_call) {
    if (rt::kMlxMetal || std::string(rt::kMlxBackendName) == "mlx-cuda") return;  // the gate is a task of a CPU stream
    const std::string shard = write_checkpoint(11);
    for (const size_t streams : {size_t(1), size_t(2)}) {
        // Without the overlap: the tokens to expect.
        Open o(shard);
        Driver plain(o.model, kPageTokens, o.factory()), d(o.model, kPageTokens, o.factory());
        std::vector<uint64_t> ids;
        for (size_t i = 0; i < streams; ++i) ids.push_back(i + 1);
        const std::vector<std::vector<uint32_t>> want = run(o, plain, {ids}, 5, 3).emitted;

        rt_engine* e = d.engine();
        rt_error err{};
        CHECK(rt_engine_set_overlap(e, 1, &err) == RT_OK);
        auto stats = [&] {
            rt_overlap_stats s{};
            CHECK(at_once([&] { rt_error x{}; return rt_engine_overlap_get(e, &s, &x); }) == RT_OK);
            CHECK(s.enqueued == s.used + s.dropped + s.held);
            return s;
        };
        auto idle = [&] { return at_once([&] { rt_error x{}; return rt_engine_idle(e, &x); }); };
        auto until_idle = [&] {
            for (int i = 0; i < 5000 && idle() == RT_NOT_READY; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return idle();
        };
        rt_page_ref spare[4]{};
        rt_snapshot_ref spare_snap[2]{};
        CHECK(rt_page_alloc(e, 4, spare, &err) == RT_OK);
        CHECK(rt_snapshot_alloc(e, 2, spare_snap, &err) == RT_OK);
        std::vector<uint8_t> page(2 * 2 * kPageTokens * 2 * 16), snap(kStateBytes);

        std::vector<Seq> seqs(streams);
        for (size_t i = 0; i < streams; ++i) {
            seqs[i].id = ids[i];
            seqs[i].next = prompt(ids[i] * 7919, 5, kVocab);
            seqs[i].sample.kind = RT_SAMPLE_GREEDY;
        }
        // As Driver::advance, but no snapshot is freed: that would give up the pass held.
        auto advance = [&](StepBuf& b) {
            for (size_t i = 0; i < streams; ++i) {
                CHECK(b.rseqs[i].status == RT_OK && b.rseqs[i].token_count == 1);
                seqs[i].context_len += uint32_t(seqs[i].next.size());
                seqs[i].snap = b.snap_out[i];
                const uint32_t tok = b.rtokens[b.rseqs[i].token_offset];
                seqs[i].emitted.push_back(tok);
                seqs[i].next.assign(1, tok);
            }
        };
        StepBuf b;
        d.build(b, seqs, 1, 0);  // the prompt: enqueues nothing ahead
        d.run(b, rt_collect);
        advance(b);
        CHECK(idle() == RT_OK);

        gate(true);
        d.build(b, seqs, 2, 0);
        d.run(b, rt_collect);
        advance(b);
        CHECK(stats().held == streams);
        CHECK(idle() == RT_NOT_READY);

        // A step has taken the hung pass. Nothing that is not that step's own waits for it.
        d.build(b, seqs, 3, 0);
        uint64_t ticket = 0;
        CHECK(rt_submit(e, &b.plan, &ticket, &err) == RT_OK);
        while (stats().used != streams) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(at_once([&] { rt_error x{}; return rt_engine_end_sequence(e, 99, &x); }) == RT_OK);
        CHECK(at_once([&] { rt_error x{}; return rt_engine_end_sequence(e, 1, &x); }) == RT_BUSY);
        CHECK(at_once([&] { rt_error x{}; return rt_page_free(e, &spare[0], 1, &x); }) == RT_OK);
        CHECK(at_once([&] { rt_error x{}; return rt_snapshot_free(e, &spare_snap[0], 1, &x); }) == RT_OK);
        CHECK(idle() == RT_NOT_READY);
        CHECK(rt_collect(e, ticket, &b.result, &err) == RT_NOT_READY);
        gate(false);
        CHECK(wait_done(d.waiter(), ticket));
        CHECK(rt_collect(e, ticket, &b.result, &err) == RT_OK);
        advance(b);
        CHECK(until_idle() == RT_OK);

        // Held only: every call that gives the pass up comes back, and no later step uses it.
        const std::vector<std::function<int32_t()>> gives_up = {
            [&] { rt_error x{}; return rt_engine_end_sequence(e, 1, &x); },
            [&] { rt_error x{}; return rt_page_free(e, &spare[1], 1, &x); },
            [&] { rt_error x{}; return rt_page_copy(e, spare[2], spare[3], &x); },
            [&] { rt_error x{}; return rt_page_write_raw(e, spare[2], page.data(), page.size(), &x); },
            [&] { rt_error x{}; return rt_snapshot_write_raw(e, spare_snap[1], snap.data(), snap.size(), &x); },
            [&] { rt_error x{}; return rt_snapshot_free(e, &spare_snap[1], 1, &x); },
        };
        CHECK(rt_engine_end_sequence(e, 1, &err) == RT_OK);  // what the step above left held
        uint64_t plan_id = 3;
        for (const auto& call : gives_up) {
            const rt_overlap_stats before = stats();
            CHECK(before.held == 0);
            gate(true);
            d.build(b, seqs, ++plan_id, 0);
            d.run(b, rt_collect);
            CHECK(stats().held == streams);
            CHECK(at_once(call) == RT_OK);
            CHECK(stats().held == 0);
            CHECK(stats().dropped == before.dropped + streams);
            CHECK(idle() == RT_NOT_READY);
            gate(false);
            CHECK(until_idle() == RT_OK);
            CHECK(rt_snapshot_free(e, b.snap_out.data(), uint32_t(streams), &err) == RT_OK);
        }
        CHECK(stats().used == streams);
        d.build(b, seqs, ++plan_id, 0);
        d.run(b, rt_collect);
        CHECK(stats().used == streams);  // the plan the given-up passes were for has them no more
        advance(b);
        for (size_t i = 0; i < streams; ++i) CHECK(seqs[i].emitted == want[i]);
    }
    std::remove(shard.c_str());
}

// ESY-18. After step 2 the caller changes what step 3 reads; the pass ahead was built from what stood there before. Its
// answer must not reach step 3, whether it has ended by then or hangs until step 3 waits.
RT_TEST(a_pass_ahead_of_other_inputs_is_never_used) {
    if (rt::kMlxMetal || std::string(rt::kMlxBackendName) == "mlx-cuda") return;
    const std::string shard = write_checkpoint(11);
    enum Change { kNone, kSnapshot, kPage, kMovedPage, kToken };
    struct Ran {
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> state, page;
        rt_overlap_stats stats{};
    };
    auto go = [&](Change change, bool overlap, bool hung) {
        Open o(shard);
        o.pool.host_page_count = 2;
        Driver d(o.model, kPageTokens, o.factory());
        rt_engine* e = d.engine();
        rt_error err{};
        CHECK(rt_engine_set_overlap(e, overlap ? 1 : 0, &err) == RT_OK);
        std::vector<Seq> s(1);
        s[0].id = 1;
        s[0].next = prompt(3, 5, kVocab);
        s[0].sample.kind = RT_SAMPLE_GREEDY;
        StepBuf b;
        Ran r;
        // As Driver::advance, but no snapshot is freed: that would give up the pass held.
        auto advance = [&] {
            CHECK(b.rseqs[0].status == RT_OK && b.rseqs[0].token_count == 1);
            s[0].context_len += uint32_t(s[0].next.size());
            s[0].snap = b.snap_out[0];
            s[0].next.assign(1, b.rtokens[b.rseqs[0].token_offset]);
            r.tokens.push_back(s[0].next[0]);
        };
        d.build(b, s, 1, 0);
        d.run(b, rt_collect);
        advance();
        if (hung) gate(true);
        d.build(b, s, 2, 0);
        d.run(b, rt_collect);
        advance();
        std::vector<uint16_t> page(2 * 2 * kPageTokens * 16);
        for (size_t i = 0; i < page.size(); ++i) page[i] = i % 3 ? 0x4280 : 0xC280;  // 64 and -64 in bfloat16
        const std::vector<float> state(kStateBytes / 4, 1.5f);
        rt_host_ref host{};
        if (change == kMovedPage) {
            CHECK(rt_page_spill(e, s[0].pages[0], &host, &err) == RT_OK);
            CHECK(rt_page_restore(e, host, &s[0].pages[0], &err) == RT_OK);
        }
        if (change == kPage || change == kMovedPage)
            CHECK(rt_page_write_raw(e, s[0].pages[0], page.data(), page.size() * 2, &err) == RT_OK);
        if (change == kSnapshot) CHECK(rt_snapshot_write_raw(e, s[0].snap, state.data(), kStateBytes, &err) == RT_OK);
        if (change == kToken) s[0].next[0] ^= 1;
        d.build(b, s, 3, 0);
        uint64_t ticket = 0;
        CHECK(rt_submit(e, &b.plan, &ticket, &err) == RT_OK);
        if (hung) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            gate(false);
        }
        CHECK(wait_done(d.waiter(), ticket));
        CHECK(rt_collect(e, ticket, &b.result, &err) == RT_OK);
        advance();
        d.build(b, s, 4, 0);
        d.run(b, rt_collect);
        advance();
        r.state.resize(kStateBytes);
        CHECK(rt_snapshot_read_raw(e, s[0].snap, r.state.data(), kStateBytes, &err) == RT_OK);
        r.page.resize(page.size() * 2);
        CHECK(rt_page_read_raw(e, s[0].pages[0], r.page.data(), r.page.size(), &err) == RT_OK);
        CHECK(rt_engine_overlap_get(e, &r.stats, &err) == RT_OK);
        return r;
    };
    const Ran unchanged = go(kNone, false, false);
    for (const Change change : {kNone, kSnapshot, kPage, kMovedPage, kToken}) {
        const Ran want = go(change, false, false);
        // The change does reach the answer: a page only the tokens, because the state layer stands before attention.
        CHECK((change == kNone) == (want.state == unchanged.state && want.tokens == unchanged.tokens));
        for (const bool hung : {false, true}) {
            const Ran got = go(change, true, hung);
            CHECK(got.tokens == want.tokens);
            CHECK(got.state == want.state);
            CHECK(got.page == want.page);
            CHECK(got.stats.used == (change == kNone ? 2 : 1));  // step 4 takes the pass that step 3 enqueued
            CHECK(got.stats.dropped == (change == kNone ? 0 : 1));
        }
    }
    std::remove(shard.c_str());
}

// ESY-17, ESY-22: one engine's pass hangs. MLX's CPU library then holds up whoever clears its cache or sets its limit: no
// engine does the one, and one that is told to do the other waits alone. (With more than ten tasks open MLX holds up
// every evaluation of the process, and nothing here can help: the gate stands behind the hung pass's own work.)
RT_TEST(no_engine_waits_for_another_over_the_cache) {
    if (rt::kMlxMetal || std::string(rt::kMlxBackendName) == "mlx-cuda") return;
    const std::string shard = write_checkpoint(11);
    Open o(shard);
    Driver hung(o.model, kPageTokens, o.factory());
    auto other = std::make_unique<Driver>(o.model, kPageTokens, o.factory());
    rt_error err{};
    CHECK(rt_engine_set_overlap(hung.engine(), 1, &err) == RT_OK);
    CHECK(rt_engine_set_cache_limit(other->engine(), 1u << 20, &err) == RT_OK);  // the last bound goes with its engine
    std::vector<Seq> s(1);
    s[0].id = 1;
    s[0].next = prompt(3, 5, kVocab);
    s[0].sample.kind = RT_SAMPLE_GREEDY;
    const std::vector<Seq> fresh = s;
    auto token = [&](Driver& d) {
        std::vector<Seq> t = fresh;
        StepBuf c;
        d.build(c, t, 1, 0);
        d.run(c, rt_collect);
        return int32_t(c.rtokens[c.rseqs[0].token_offset]);
    };
    StepBuf b;
    hung.build(b, s, 1, 0);
    hung.run(b, rt_collect);
    hung.advance(b, s);
    gate(true);
    hung.build(b, s, 2, 0);
    hung.run(b, rt_collect);
    const int32_t want = token(*other);
    Driver third(o.model, kPageTokens, o.factory());
    std::thread waits([&] { rt_error x{}; rt_engine_set_cache_limit(third.engine(), 1u << 20, &x); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(at_once([&] { rt_memory_stats m{}; rt_error x{}; return rt_engine_memory_get(other->engine(), &m, &x); }) == RT_OK);
    CHECK(at_once([&] { other.reset(); return 0; }) == 0);
    CHECK(at_once([&] {
              Driver again(o.model, kPageTokens, o.factory());
              return token(again);
          }) == want);
    CHECK(rt_engine_idle(hung.engine(), &err) == RT_NOT_READY);  // it hung all the while
    gate(false);
    waits.join();
    std::remove(shard.c_str());
}

// ESY-14: MLX's dimensions are 32-bit signed. 2^31 positions made the reader's shape negative.
RT_TEST(more_positions_than_a_dimension_holds_are_refused) {
    constexpr uint32_t P = 1u << 20, ctx = 1u << 31;
    const std::string shard = write_checkpoint(11);
    Open o(shard);
    o.pool.page_tokens = P;
    o.pool.page_count = 2;
    Driver d(o.model, P, o.factory());
    rt_error err{};
    rt_page_ref pg[2]{};
    rt_snapshot_ref sn[1]{};
    CHECK(rt_page_alloc(d.engine(), 2, pg, &err) == RT_OK);
    CHECK(rt_snapshot_alloc(d.engine(), 1, sn, &err) == RT_OK);
    std::vector<Seq> seqs(1);
    seqs[0].id = 1;
    seqs[0].next = {1};
    seqs[0].sample.kind = RT_SAMPLE_GREEDY;
    seqs[0].context_len = ctx;
    seqs[0].pages.assign(ctx / P, pg[0]);
    seqs[0].pages.push_back(pg[1]);
    seqs[0].snap = sn[0];
    StepBuf b;
    d.build(b, seqs, 1, 0);
    d.run(b, rt_collect);
    CHECK(b.result.status == RT_INVALID_ARGUMENT);
    CHECK(last_step_failure().find("block_count * page_tokens") != std::string::npos);
    std::remove(shard.c_str());
}

RT_TEST(the_setting_is_refused_where_it_is_not_measured) {
    const std::string shard = write_checkpoint(12);
    rt_error err{};
    {
        Open o(shard);
        Driver d(o.model, kPageTokens, o.factory());
        CHECK(rt_engine_set_step_program(d.engine(), 3, &err) == RT_INVALID_ARGUMENT);
        CHECK(rt_engine_set_math(d.engine(), 3, &err) == RT_INVALID_ARGUMENT);
        CHECK(std::strstr(err.message, "mode") != nullptr);
        // With the overlapped step on, and the other way round.
        CHECK(rt_engine_set_overlap(d.engine(), 1, &err) == RT_OK);
        CHECK(rt_engine_set_content_check(d.engine(), 1, &err) != RT_OK);
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_BUSY);
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_FUSED, &err) == RT_BUSY);
        CHECK(rt_engine_set_overlap(d.engine(), 0, &err) == RT_OK);
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_OK);
        CHECK(rt_engine_set_overlap(d.engine(), 1, &err) == RT_BUSY);
        // Turning it off again before any plan is allowed.
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_OFF, &err) == RT_OK);
        // After a plan has been submitted.
        std::vector<Seq> seqs(1);
        seqs[0].id = 1;
        seqs[0].next = prompt(5, 3, kVocab);
        StepBuf b;
        d.build(b, seqs, 1, 0);
        d.run(b, rt_collect);
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_BUSY);
        CHECK(rt_engine_set_math(d.engine(), RT_MATH_PINNED, &err) == RT_BUSY);
    }
    {
        // The reference executor has no step program.
        Model m = gd_then_attention();
        Driver ref(m, kPageTokens, 64, 16);
        CHECK(rt_engine_set_step_program(ref.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_UNSUPPORTED);
        CHECK(std::strstr(err.message, "no step program") != nullptr);
        CHECK(rt_engine_set_math(ref.engine(), RT_MATH_PINNED, &err) == RT_UNSUPPORTED);
        CHECK(std::strstr(err.message, "no pinned math") != nullptr);
        CHECK(rt_engine_set_math(ref.engine(), RT_MATH_LIBRARY, &err) == RT_OK);
        CHECK(rt_engine_set_step_program(ref.engine(), RT_STEP_PROGRAM_OFF, &err) == RT_OK);
        Counts c = counts(ref.engine());
        CHECK(c.mode == RT_STEP_PROGRAM_OFF && c.programs == 0);
    }
    std::remove(shard.c_str());
}

}  // namespace

int main() { return rt_test::run_all(); }

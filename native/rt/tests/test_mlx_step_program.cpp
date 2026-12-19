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
#include "rt_step_driver.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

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
    uint64_t programs = 0, steps = 0, traces = 0;
};
Counts counts(rt_engine* e) {
    Counts c;
    rt_error err{};
    if (rt_engine_step_program_get(e, &c.mode, &c.programs, &c.steps, &c.traces, &err) != RT_OK)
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

RT_TEST(the_program_is_bit_equal_to_the_lazy_step) {
    const std::string shard = write_checkpoint(11);
    // Sequence 1 alone, then sequence 2 alone with another prompt of the same length (every key it needs is
    // already traced), then sequences 3 and 4 in the same plans. 20 decode steps from a 7-token prompt cross a
    // page.
    const std::vector<std::vector<uint64_t>> groups = {{1}, {2}, {3, 4}};
    const uint32_t prompt_len = 7, steps = 20;

    Open lazy_open(shard);
    Driver lazy(lazy_open.model, kPageTokens, lazy_open.factory());
    const Outcome a = run(lazy_open, lazy, groups, prompt_len, steps);
    const Counts ca = counts(lazy.engine());
    CHECK(ca.mode == RT_STEP_PROGRAM_OFF && ca.programs == 0 && ca.steps == 0 && ca.traces == 0);

    Open prog_open(shard);
    Driver prog(prog_open.model, kPageTokens, prog_open.factory());
    rt_error err{};
    CHECK(rt_engine_set_step_program(prog.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_OK);
    const Outcome b = run(prog_open, prog, groups, prompt_len, steps);
    const Counts cb = counts(prog.engine());

    CHECK(a.emitted.size() == 4 && b.emitted.size() == 4);
    for (size_t i = 0; i < a.emitted.size() && i < b.emitted.size(); ++i) {
        CHECK(a.emitted[i].size() == steps + 1);
        CHECK(a.emitted[i] == b.emitted[i]);
        CHECK(a.state[i] == b.state[i]);
        if (a.state[i] != b.state[i]) {
            // Which floats differ, and by how much: names the part of the state a difference sits in.
            const float* fa = reinterpret_cast<const float*>(a.state[i].data());
            const float* fb = reinterpret_cast<const float*>(b.state[i].data());
            size_t first = 0, count = 0;
            for (size_t f = 0; f < kStateBytes / 4; ++f)
                if (std::memcmp(fa + f, fb + f, 4) != 0) {
                    if (count++ == 0) first = f;
                }
            std::fprintf(stderr, "  sequence %zu: %zu of %llu floats differ, first at %zu (%a vs %a)\n", i, count,
                         (unsigned long long)(kStateBytes / 4), first, double(fa[first]), double(fb[first]));
        }
    }
    // The tokens are not all one value: the comparison has something to tell apart.
    bool varied = false;
    for (uint32_t t : a.emitted[0]) varied = varied || t != a.emitted[0][0];
    CHECK(varied);
    CHECK(a.emitted[0] != a.emitted[1]);

    // Every sequence ran its 20 single-token steps through the program (the gather read has no rows pass). That
    // read keys each context length, so sequence 1 traced 20 keys and sequences 2, 3 and 4 replayed all of them.
    CHECK(cb.mode == RT_STEP_PROGRAM_COMPILED);
    CHECK(cb.steps == 4ull * steps);
    CHECK(cb.programs == steps);
    CHECK(cb.traces == steps);
    std::fprintf(stderr, "  step program: programs=%llu steps=%llu traces=%llu\n", (unsigned long long)cb.programs,
                 (unsigned long long)cb.steps, (unsigned long long)cb.traces);
    std::remove(shard.c_str());
}

RT_TEST(the_setting_is_refused_where_it_is_not_measured) {
    const std::string shard = write_checkpoint(12);
    rt_error err{};
    {
        Open o(shard);
        Driver d(o.model, kPageTokens, o.factory());
        CHECK(rt_engine_set_step_program(d.engine(), 2, &err) == RT_INVALID_ARGUMENT);
        CHECK(std::strstr(err.message, "mode") != nullptr);
        // With the overlapped step on, and the other way round.
        CHECK(rt_engine_set_overlap(d.engine(), 1, &err) == RT_OK);
        CHECK(rt_engine_set_step_program(d.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_BUSY);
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
    }
    {
        // The reference executor has no step program.
        Model m = gd_then_attention();
        Driver ref(m, kPageTokens, 64, 16);
        CHECK(rt_engine_set_step_program(ref.engine(), RT_STEP_PROGRAM_COMPILED, &err) == RT_UNSUPPORTED);
        CHECK(std::strstr(err.message, "no step program") != nullptr);
        CHECK(rt_engine_set_step_program(ref.engine(), RT_STEP_PROGRAM_OFF, &err) == RT_OK);
        Counts c = counts(ref.engine());
        CHECK(c.mode == RT_STEP_PROGRAM_OFF && c.programs == 0);
    }
    std::remove(shard.c_str());
}

}  // namespace

int main() { return rt_test::run_all(); }

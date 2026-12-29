// Provenance: written in Atoma-Engineering-Lab for intake IR-A-MLX-01, stage I7 (ONE_MIND.md 4.6).
// No source counterpart.
//
// One test per refusal the real-weight MLX executor makes before it runs a
// step: its settings, the weights descriptor, the layer and feed-forward kinds
// it does not implement, and what it finds in a shard. Every refusal is
// produced by the executor's own code on a real refused input, and each must
// carry the status, name what was wrong, and have the one shape rt::Diag
// defines. The shards here hold one small tensor each: they exist to be
// refused, and no forward pass runs on them. The forward pass is proven only
// against the reference (PR-MLX-1), never here.
#include "rt_abi.h"
#include "rt_internal.h"
#include "rt_mlx_device.h"
#include "rt_mlx_model_executor.h"
#include "rt_step_driver.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace rt_drive;

// "<site>: <what> (<k>=<v>, ...)", one line.
bool diag_shaped(const std::string& s) {
    const size_t colon = s.find(": ");
    if (colon == std::string::npos || colon == 0) return false;
    if (s.find('\n') != std::string::npos) return false;
    const size_t open = s.rfind(" (");
    if (open != std::string::npos && s.find('=', open) != std::string::npos && s.back() != ')') return false;
    return true;
}

// Runs `fn`, which must throw rt::Failure with `status` and a Diag-shaped message containing every needle.
void refuses(const char* file, int line, const std::function<void()>& fn, int status,
             std::initializer_list<const char*> needles) {
    try {
        fn();
    } catch (const rt::Failure& e) {
        const std::string text = e.what();
        bool ok = e.status == status && diag_shaped(text);
        for (const char* n : needles) ok = ok && text.find(n) != std::string::npos;
        if (!ok) {
            std::fprintf(stderr, "  %s:%d: status %d (want %d), message: %s\n", file, line, e.status, status,
                         text.c_str());
            ++rt_test::failures();
        }
        return;
    }
    std::fprintf(stderr, "  %s:%d: nothing was refused\n", file, line);
    ++rt_test::failures();
}
#define REFUSES(fn, status, ...) refuses(__FILE__, __LINE__, fn, status, {__VA_ARGS__})

// One attention layer of the shape the executor implements, with a dense feed-forward.
Model small_model() {
    Model m;
    m.name = "one-attention-dense";
    m.layers = {with_half_split(attn(4, 2, 16), false)};
    m.hidden = 64;
    m.vocab = 128;
    return m;
}

struct Weights {
    std::vector<std::string> shard_text;
    std::vector<const char*> shards;
    rt_weights_desc w{};
    rt_weight_conventions cv{};  // packet MC-1: no gated-delta layer, SiLU, no offsets

    explicit Weights(std::vector<std::string> paths) : shard_text(std::move(paths)) {
        cv.abi_version = RT_ABI_VERSION;
        cv.ffn_activation = RT_ACT_SILU;
        for (const std::string& s : shard_text) shards.push_back(s.c_str());
        w.abi_version = RT_ABI_VERSION;
        w.tensor_naming = RT_TENSORS_SAFETENSORS_V1;
        w.shard_count = uint32_t(shards.size());
        w.shards = shards.data();
        w.prefix = "language_model.";
        w.quant_group_size = 64;
        w.quant_bits = 8;
        w.norm_eps = 1e-6f;
        w.tie_embeddings = 1;
    }
};

rt_model_desc with_manifest(const Model& m) {
    rt_model_desc d = m.desc();
    d.dtype = RT_DTYPE_BF16;
    d.weights_manifest = "the checkpoint directory";
    return d;
}

// A shard file holding one tensor of the given name.
std::string shard_with(const char* tensor) {
    char path[] = "/tmp/rt-mlx-refusal-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) rt::fail(RT_INTERNAL, "test: mkstemp failed");
    close(fd);
    std::string file = std::string(path) + ".safetensors";
    std::rename(path, file.c_str());
    std::unordered_map<std::string, mx::array> t;
    t.emplace(tensor, mx::zeros({2, 2}, mx::float32));
    mx::save_safetensors(file, t);
    return file;
}

// ---- settings -------------------------------------------------------------------------------------------------

// ESY-15: the library in the process is held to the digest the build states.
RT_TEST(another_library_than_the_built_one_is_refused) {
    const std::string dir = "/tmp/rt-library-" + std::to_string(getpid()), library = dir + "/libmlx.so", side = dir + "/side",
                      shaders = dir + "/mlx.metallib", other = dir + "/other", gone = dir + "/mlx_cpu.libs/new";
    const std::string abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad ";  // FIPS 180-4, "abc"
    CHECK(mkdir(dir.c_str(), 0700) == 0);
    for (const std::string& f : {library, side, shaders, other}) std::ofstream(f) << "abc";
    const std::string files = abc + "libmlx.so " + abc + "side ";  // as build.rs writes it
    auto why = [&](const std::vector<std::string>& loaded, const std::string& stated) {
        return rt::mlx_library_refusal(loaded, stated.c_str());
    };
    CHECK(why({library, side, other}, files).empty());
    CHECK(why({library, shaders}, files).find("was not made with") != std::string::npos);
    CHECK(why({library, shaders}, files + abc + "mlx.metallib ").empty());
    CHECK(why({library, gone}, files).find("was not made with") != std::string::npos);
    CHECK(why({other}, files).find("was not made with") != std::string::npos);
    std::ofstream(side) << "abcd";
    CHECK(why({library}, files).empty());  // not loaded
    CHECK(why({library, side}, files).find("built_with=ba7816bf") != std::string::npos);
    std::ofstream(library) << "abd";
    CHECK(why({library}, files).find("built_with=ba7816bf") != std::string::npos);
    std::remove(library.c_str());
    CHECK(why({library}, files).find("cannot be read") != std::string::npos);
    for (const std::string& f : {side, shaders, other}) std::remove(f.c_str());
    rmdir(dir.c_str());
}

RT_TEST(settings_default_is_valid) {
    const rt_mlx_settings st = rt::default_mlx_settings();
    rt::validate_mlx_settings(st);
    CHECK(st.attn_read == RT_MLX_ATTN_PAGED_DECODE);
    CHECK(st.moe_path == RT_MLX_MOE_DECODE_FAST);
    CHECK(st.profile == 0 && st.ignored_prefix_count == 0 && st.test_arm == RT_MLX_ARM_NONE);
}

RT_TEST(settings_refusals) {
    auto with = [](const std::function<void(rt_mlx_settings&)>& change) {
        return [change] {
            rt_mlx_settings st = rt::default_mlx_settings();
            change(st);
            rt::validate_mlx_settings(st);
        };
    };
    REFUSES(with([](rt_mlx_settings& s) { s.abi_version = RT_ABI_VERSION + 1; }), RT_INVALID_ARGUMENT, "abi_version",
            "got=");
    REFUSES(with([](rt_mlx_settings& s) { s.attn_read = 0; }), RT_INVALID_ARGUMENT, "attn_read", "got=0");
    REFUSES(with([](rt_mlx_settings& s) { s.attn_read = 3; }), RT_INVALID_ARGUMENT, "attn_read", "got=3");
    REFUSES(with([](rt_mlx_settings& s) { s.moe_path = 0; }), RT_INVALID_ARGUMENT, "moe_path", "got=0");
    REFUSES(with([](rt_mlx_settings& s) { s.moe_path = 9; }), RT_INVALID_ARGUMENT, "moe_path", "got=9");
    REFUSES(with([](rt_mlx_settings& s) { s.profile = 2; }), RT_INVALID_ARGUMENT, "profile", "got=2");
    REFUSES(with([](rt_mlx_settings& s) { s.test_arm = 1; }), RT_INVALID_ARGUMENT, "test_arm", "got=1");  // K-11 arm (a)
    REFUSES(with([](rt_mlx_settings& s) { s.test_arm = 5; }), RT_INVALID_ARGUMENT, "test_arm", "got=5");
    // The removed K-10 and K-11 (b) arms (DEL-2) are refused, not ignored.
    REFUSES(with([](rt_mlx_settings& s) { s.test_arm = 2; }), RT_INVALID_ARGUMENT, "test_arm", "got=2");
    REFUSES(with([](rt_mlx_settings& s) { s.test_arm = 3; }), RT_INVALID_ARGUMENT, "test_arm", "got=3");
    REFUSES(with([](rt_mlx_settings& s) { s.test_arm = 257; }), RT_INVALID_ARGUMENT, "test_arm", "got=257");
    REFUSES(with([](rt_mlx_settings& s) { s.gd_token = 2; }), RT_INVALID_ARGUMENT, "gd_token", "got=2");
    if (!rt::kMlxMetal)
        REFUSES(with([](rt_mlx_settings& s) { s.gd_token = RT_MLX_GD_ONE_TOKEN; }), RT_UNSUPPORTED, "gd_token", "Metal");
    REFUSES(with([](rt_mlx_settings& s) { s.ignored_prefix_count = 1; }), RT_INVALID_ARGUMENT, "ignored_prefixes",
            "NULL");
    static const char* const empty[] = {""};
    REFUSES(with([](rt_mlx_settings& s) {
                s.ignored_prefix_count = 1;
                s.ignored_prefixes = empty;
            }),
            RT_INVALID_ARGUMENT, "ignored_prefixes", "empty", "index=0");
    static const char* const null_entry[] = {nullptr};
    REFUSES(with([](rt_mlx_settings& s) {
                s.ignored_prefix_count = 1;
                s.ignored_prefixes = null_entry;
            }),
            RT_INVALID_ARGUMENT, "ignored_prefixes", "index=0");
}

// ---- the weights descriptor -----------------------------------------------------------------------------------

RT_TEST(weights_descriptor_refusals) {
    const Model model = small_model();
    const rt_model_desc m = with_manifest(model);
    auto with = [&m](const std::function<void(rt_weights_desc&)>& change) {
        return [&m, change] {
            Weights w({"a.safetensors"});
            change(w.w);
            rt::validate_weights(m, w.w);
        };
    };
    rt::validate_weights(m, Weights({"a.safetensors"}).w);  // the unchanged descriptor is accepted
    REFUSES(with([](rt_weights_desc& w) { w.abi_version = 0; }), RT_INVALID_ARGUMENT, "abi_version");
    REFUSES(with([](rt_weights_desc& w) { w.tensor_naming = 7; }), RT_UNSUPPORTED, "tensor_naming");
    REFUSES(with([](rt_weights_desc& w) { w.shard_count = 0; }), RT_INVALID_ARGUMENT, "shards");
    REFUSES(with([](rt_weights_desc& w) { w.prefix = nullptr; }), RT_INVALID_ARGUMENT, "prefix");
    REFUSES(with([](rt_weights_desc& w) { w.quant_bits = 7; }), RT_INVALID_ARGUMENT, "quantization");
    REFUSES(with([](rt_weights_desc& w) { w.quant_rule_count = 1; }), RT_INVALID_ARGUMENT, "quant_rules");
    REFUSES(with([](rt_weights_desc& w) { w.norm_eps = 0.0f; }), RT_INVALID_ARGUMENT, "norm_eps");
    REFUSES(with([](rt_weights_desc& w) { w.tie_embeddings = 2; }), RT_INVALID_ARGUMENT, "flag", "got=2");
    static const char* const empty_shard[] = {""};
    REFUSES(with([](rt_weights_desc& w) { w.shards = empty_shard; }), RT_INVALID_ARGUMENT, "shards", "index=0");
    REFUSES(([&model] {
                rt_model_desc no_manifest = model.desc();
                no_manifest.dtype = RT_DTYPE_BF16;
                rt::validate_weights(no_manifest, Weights({"a.safetensors"}).w);
            }),
            RT_INVALID_ARGUMENT, "weights_manifest");
}

// ---- model shapes the executor does not implement: refused by name --------------------------------------------

RT_TEST(unimplemented_shapes_are_refused_by_name) {
    auto with = [](const std::function<void(Model&)>& change) {
        return [change] {
            Model model = small_model();
            change(model);
            const rt_model_desc m = with_manifest(model);
            rt::validate_weights(m, Weights({"a.safetensors"}).w);
        };
    };
    REFUSES(with([](Model& m) { m.layers[0] = with_half_split(attn(4, 2, 16, 8), false); }), RT_UNSUPPORTED,
            "layer kind", "layer=0");
    REFUSES(with([](Model& m) { m.layers[0] = state(64, RT_LAYER_MAMBA2); }), RT_UNSUPPORTED, "layer kind", "layer=0");
    REFUSES(with([](Model& m) { m.layers[0] = mlp_only(RT_MLP_DENSE); }), RT_UNSUPPORTED, "layer kind", "layer=0");
    REFUSES(with([](Model& m) { m.layers[0].mlp_kind = RT_MLP_NONE; }), RT_UNSUPPORTED, "feed-forward kind",
            "layer=0");
    REFUSES(with([](Model& m) { m.layers[0] = with_rope_interleaved(attn(4, 2, 16), 16); }), RT_UNSUPPORTED, "RoPE",
            "layer=0");
    REFUSES(with([](Model& m) {
                m.layers.push_back(with_half_split(attn(4, 2, 16, 0, RT_MLP_DENSE, 0), false));
            }),
            RT_UNSUPPORTED, "K/V sharing", "layer=1");
    // MoE layers with no MoE geometry in the weights descriptor.
    REFUSES(with([](Model& m) { m.layers[0].mlp_kind = RT_MLP_MOE; }), RT_INVALID_ARGUMENT, "MoE geometry");
    // MoE layers with a usable geometry: refused, because no parity run covers the path.
    REFUSES(([] {
                Model model = small_model();
                model.layers[0].mlp_kind = RT_MLP_MOE;
                const rt_model_desc m = with_manifest(model);
                Weights w({"a.safetensors"});
                w.w.moe_experts = 8;
                w.w.moe_top_k = 2;
                w.w.moe_intermediate = 32;
                rt::validate_weights(m, w.w);
            }),
            RT_UNSUPPORTED, "MoE feed-forward", "no parity run", "moe_experts=8");
}

// Audit 2026-12-28, D3. Under this device's rows read (PAGED_DECODE on Metal) a model with a matrix the row kernel
// does not take is refused at construction, naming the matrix; until then the rows pass was turned off with no
// word and every sequence of a multi-stream step ran alone. The checkpoint is complete and loads: one attention
// layer the paged kernel has (4 query heads, 2 K/V heads, head dim 64), and a hidden width of 64, which gives every
// matrix that reads the hidden state 64 columns where the row kernel needs a multiple of 512. Off Metal the rows
// pass is MLX's own product and takes any matrix, and the paged read does not exist, so there is nothing to refuse.
std::string write_rows_refused_checkpoint() {
    constexpr int kH = 64, kQ = 4 * 64, kKv = 2 * 64, kW = 128, kV = 128;
    std::unordered_map<std::string, mx::array> t;
    uint64_t n = 41;
    auto normal = [&n](mx::Shape s, float scale) {
        return mx::multiply(mx::random::normal(s, mx::float32, mx::random::key(++n)), mx::array(scale));
    };
    auto qlinear = [&](const std::string& name, int out, int in) {
        const std::vector<mx::array> q = mx::quantize(normal({out, in}, 0.2f), 64, 8);
        t.emplace(name + ".weight", q[0]);
        t.emplace(name + ".scales", mx::astype(q[1], mx::bfloat16));
        t.emplace(name + ".biases", mx::astype(q[2], mx::bfloat16));
    };
    auto norm = [&](const std::string& name, int d) {
        t.emplace(name, mx::astype(mx::add(mx::array(1.0f), normal({d}, 0.05f)), mx::bfloat16));
    };
    const std::string p = "language_model.model.", l = p + "layers.0.";
    qlinear(p + "embed_tokens", kV, kH);
    norm(p + "norm.weight", kH);
    norm(l + "input_layernorm.weight", kH);
    norm(l + "post_attention_layernorm.weight", kH);
    qlinear(l + "self_attn.q_proj", kQ, kH);
    qlinear(l + "self_attn.k_proj", kKv, kH);
    qlinear(l + "self_attn.v_proj", kKv, kH);
    qlinear(l + "self_attn.o_proj", kH, kQ);
    qlinear(l + "mlp.gate_proj", kW, kH);
    qlinear(l + "mlp.up_proj", kW, kH);
    qlinear(l + "mlp.down_proj", kH, kW);
    char path[] = "/tmp/rt-mlx-rows-refused-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) rt::fail(RT_INTERNAL, "test: mkstemp failed");
    close(fd);
    std::string file = std::string(path) + ".safetensors";
    std::rename(path, file.c_str());
    mx::save_safetensors(file, t);
    return file;
}

RT_TEST(a_matrix_the_row_kernel_does_not_take_is_refused_by_name) {
    if (!rt::kMlxMetal) {
        std::printf("  (not Metal: the rows pass takes any matrix here, nothing to refuse)\n");
        return;
    }
    const std::string shard = write_rows_refused_checkpoint();
    REFUSES(([&shard] {
                Model model = small_model();
                model.layers = {with_half_split(attn(4, 2, 64), false)};
                const rt_model_desc m = with_manifest(model);
                Weights w({shard});
                (void)rt::make_mlx_model_executor(m, w.w, w.cv, rt::default_mlx_settings(), 16);
            }),
            RT_UNSUPPORTED, "rows pass of attn_read PAGED_DECODE does not take this model",
            "why=matrix embed_tokens (group=64, bits=8, scales_ndim=2, out=128, cols=64)");
    // The same checkpoint under the gather read loads: each sequence then runs alone by the setting, not in silence.
    rt_mlx_settings gather = rt::default_mlx_settings();
    gather.attn_read = RT_MLX_ATTN_GATHER_SDPA;
    {
        Model model = small_model();
        model.layers = {with_half_split(attn(4, 2, 64), false)};
        const rt_model_desc m = with_manifest(model);
        Weights w({shard});
        (void)rt::make_mlx_model_executor(m, w.w, w.cv, gather, 16);
    }
    std::remove(shard.c_str());
}

// ESY-14: the sizes of a gated-delta layer, each geometry too large in one product. 2 * key_heads * key_dim has none: with
// value_heads at least key_heads, value_heads * value_dim * key_dim is refused before it wraps.
RT_TEST(a_gated_delta_state_of_more_than_64_bits_is_refused) {
    struct Geometry { uint32_t key_heads, value_heads, key_dim, value_dim, kernel; const char* what; };
    const Geometry all[] = {
        {1, 1u << 31, 1u << 31, 1u << 31, 2, "gated-delta state"},           // value * key_dim
        {1u << 30, 1u << 30, 1, 1u << 30, 1u << 31, "gated-delta state"},    // (kernel - 1) * width
        {1, 1u << 30, 1u << 1, 1u << 31, 2, "gated-delta state"},            // the bytes
    };
    for (const Geometry& g : all)
        REFUSES(([&g] {
                    Model model = small_model();
                    model.layers.push_back(state(64, RT_LAYER_GATED_DELTA));
                    const rt_model_desc m = with_manifest(model);
                    Weights w({"a.safetensors"});
                    w.w.gd_key_heads = g.key_heads;
                    w.w.gd_value_heads = g.value_heads;
                    w.w.gd_key_dim = g.key_dim;
                    w.w.gd_value_dim = g.value_dim;
                    w.w.gd_conv_kernel = g.kernel;
                    rt::validate_weights(m, w.w);
                }),
                RT_INVALID_ARGUMENT, g.what, "64 bits");
}

// ---- sequence steps no parity run covers: refused by name -----------------------------------------------------

RT_TEST(unproven_steps_are_refused_by_name) {
    auto with = [](const std::function<void(rt_seq_plan&)>& change) {
        return [change] {
            rt_seq_plan s{};
            s.seq_id = 7;
            s.query_len = 1;
            s.sample.kind = RT_SAMPLE_GREEDY;
            change(s);
            rt::validate_mlx_step(s);
        };
    };
    with([](rt_seq_plan&) {})();  // a greedy step with no drafts is accepted
    with([](rt_seq_plan& s) { s.emit_logits = 1; })();
    REFUSES(with([](rt_seq_plan& s) { s.draft_count = 1; }), RT_UNSUPPORTED, "draft tokens", "no parity run",
            "seq_id=7", "draft_count=1");
    REFUSES(with([](rt_seq_plan& s) { s.sample.kind = RT_SAMPLE_SEEDED; }), RT_UNSUPPORTED, "only greedy",
            "no parity run", "seq_id=7", "kind=1");
}

// PR-VERIFY-M-1's arm lets through the drafts that gate asks for and no others.
RT_TEST(the_verify_arm_takes_only_the_gates_drafts) {
    auto step = [](uint32_t drafts, size_t seqs = 1, uint32_t query = 1, uint32_t context = 34, bool arm = true) {
        return [=] {
            rt_seq_plan s{};
            s.seq_id = 7;
            s.query_len = query;
            s.context_len = context;
            s.draft_count = drafts;
            s.sample.kind = RT_SAMPLE_GREEDY;
            rt::validate_mlx_step(s, arm, seqs);
        };
    };
    for (uint32_t d : {0u, 1u, 3u, 7u, 15u}) step(d)();
    step(0, 3, 64, 0)();  // without drafts the arm asks nothing more
    for (uint32_t d : {2u, 4u, 5u, 6u, 8u, 14u, 16u})
        REFUSES(step(d), RT_UNSUPPORTED, "draft tokens", "2, 4, 8 or 16 rows", "seq_id=7");
    REFUSES(step(3, 2), RT_UNSUPPORTED, "draft tokens", "one sequence", "sequences=2");
    REFUSES(step(3, 1, 2), RT_UNSUPPORTED, "draft tokens", "one token of its own", "query_len=2");
    REFUSES(step(3, 1, 1, 0), RT_UNSUPPORTED, "draft tokens", "follows a prefill", "context_len=0");
    REFUSES(step(3, 1, 1, 34, false), RT_UNSUPPORTED, "draft tokens", "hole U-1/G-INF-3 verify-equals-solo");
}

// ---- construction: what is found in the shards ----------------------------------------------------------------

std::function<void()> construct(const std::string& shard, const rt_mlx_settings& st, uint32_t page_tokens = 16,
                                float final_norm_offset = 0.0f) {
    return [shard, st, page_tokens, final_norm_offset] {
        const Model model = small_model();
        const rt_model_desc m = with_manifest(model);
        Weights w({shard});
        w.cv.norm_offset[RT_NORM_ROLE_FINAL] = final_norm_offset;
        (void)rt::make_mlx_model_executor(m, w.w, w.cv, st, page_tokens);
    };
}

RT_TEST(construction_refusals) {
    rt_mlx_settings gather = rt::default_mlx_settings();
    gather.attn_read = RT_MLX_ATTN_GATHER_SDPA;

    REFUSES(construct("/nonexistent/rt-mlx-refusal.safetensors", gather), RT_INVALID_ARGUMENT, "shard",
            "path=/nonexistent/rt-mlx-refusal.safetensors");
    REFUSES(construct("/nonexistent/x.safetensors", gather, 0), RT_INVALID_ARGUMENT, "page_tokens");

    // S8: a tensor outside the text prefix that no declared prefix covers.
    const std::string other = shard_with("vision_tower.patch_embed");
    REFUSES(construct(other, gather), RT_INVALID_ARGUMENT, "outside the text prefix",
            "tensor=vision_tower.patch_embed");

    // The same shard with the prefix declared: the load passes it by, and the first tensor the forward reads is
    // then missing, by name.
    static const char* const ignored[] = {"vision_tower."};
    rt_mlx_settings declared = gather;
    declared.ignored_prefix_count = 1;
    declared.ignored_prefixes = ignored;
    REFUSES(construct(other, declared), RT_INVALID_ARGUMENT, "lacks a tensor the forward reads", "tensor=language_model.");

    // A tensor under the text prefix with the wrong shape for what the forward reads there.
    const std::string wrong = shard_with("language_model.model.norm.weight");
    REFUSES(construct(wrong, gather), RT_INVALID_ARGUMENT, "tensor=language_model.");

    // Packet MC-1: a norm role with a stated offset whose tensor is not one-dimensional is refused by name, before
    // the offset could be added to it.
    REFUSES(construct(wrong, gather, 16, 1.0f), RT_INVALID_ARGUMENT, "not one-dimensional",
            "tensor=language_model.model.norm.weight", "offset=1");
    // An unknown activation code is refused before any shard is read.
    REFUSES(([] {
                // The model is held for the whole case: the descriptor points into its layer list.
                const Model model = small_model();
                const rt_model_desc m = with_manifest(model);
                Weights w({"/nonexistent/x.safetensors"});
                w.cv.ffn_activation = 7;
                (void)rt::make_mlx_model_executor(m, w.w, w.cv, rt::default_mlx_settings(), 16);
            }),
            RT_INVALID_ARGUMENT, "conventions.ffn_activation", "got=7");

    // Widths whose products pass an int are refused by name before any shard is read.
    auto wide = [](bool gated, uint32_t q, uint32_t d) {
        return [=] {
            Model model = small_model();
            model.layers = {with_half_split(attn(q, 2, d), false)};
            const rt_model_desc m = with_manifest(model);
            Weights w({"/nonexistent/x.safetensors"});
            w.w.attn_output_gate = gated;
            (void)rt::make_mlx_model_executor(m, w.w, w.cv, rt::default_mlx_settings(), 16);
        };
    };
    REFUSES(wide(false, 1u << 26, 32), RT_INVALID_ARGUMENT, "query width of layer 0", "got=2147483648");
    REFUSES(wide(true, 1u << 25, 32), RT_INVALID_ARGUMENT, "query width of layer 0", "got=2147483648");
    // 2^32: an int product would come out 0.
    REFUSES(wide(false, 1u << 27, 32), RT_INVALID_ARGUMENT, "query width of layer 0", "got=4294967296");

    // S5 at construction: PAGED_DECODE and a layer geometry the paged kernel does not have.
    REFUSES(([] {
                Model model = small_model();
                model.layers = {with_half_split(attn(3, 3, 6), false)};
                model.hidden = 18;
                const rt_model_desc m = with_manifest(model);
                Weights w({"/nonexistent/x.safetensors"});
                (void)rt::make_mlx_model_executor(m, w.w, w.cv, rt::default_mlx_settings(), 16);
            }),
            RT_UNSUPPORTED, "PAGED_DECODE has no kernel", "layer=0");

    std::remove(other.c_str());
    std::remove(wrong.c_str());
}

}  // namespace

int main() { return rt_test::run_all(); }

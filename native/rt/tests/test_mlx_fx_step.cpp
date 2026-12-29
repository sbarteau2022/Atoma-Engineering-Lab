// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-5a (ONE_MIND.md 3.4.5.5). No source
// counterpart.
//
// The served step under RT_MATH_FIXED, through the engine and the real-weight MLX executor, on MLX's CPU library.
// A small checkpoint is written here (a gated-delta layer, then a gated attention layer with q/k norms, head_dim 64
// and RoPE (10000, 64), each with a dense feed-forward, 8-bit affine weights) and opened by rt_engine_create_mlx_conv
// as a real checkpoint is. Its numbers are random: what is tested is
//   - that the served step repeats itself bit for bit: tokens, K/V rows and state bytes, in one engine and across two;
//   - that it equals an independent composition of the host twins (rt_fx.h, rt_fx_qmv.h, rt_fx_ops.h, rt_fx_attn.h,
//     rt_fx_gdn.h), written below without the engine or any MLX op past the embedding's dequantization (the boundary
//     both sides share): same tokens, same K/V words, same state bytes;
//   - that a prefill of N tokens in one plan equals the same N tokens fed one a plan;
//   - that every refusal FX-5a names fires.
// It says nothing about any model's output quality.
#include "rt_abi.h"
#include "rt_fx.h"
#include "rt_fx_attn.h"
#include "rt_fx_gdn.h"
#include "rt_fx_ops.h"
#include "rt_fx_qmv.h"
#include "rt_step_driver.h"
#include "tests/rt_test.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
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
constexpr uint64_t kStateBytes = 4ull * (uint64_t(kHv) * kDv * kDk + uint64_t(kConv - 1) * kCd);  // the float desc's
constexpr uint32_t kHq = 2, kHkv = 1, kD = 64;
constexpr uint32_t kPageTokens = 16;
// The FX snapshot row (the executor's layout): S int64 [Hv Dv Dk], S_e int32 [Hv], conv int32 [K-1, cd], conv_e [K-1].
constexpr uint64_t kFxStateBytes =
    8ull * kHv * kDv * kDk + 4ull * kHv + 4ull * (kConv - 1) * kCd + 4ull * (kConv - 1);
// The FX page: one attention layer's slot, K then V, rows of D mantissas and an exponent.
constexpr uint64_t kRowWords = kD + 1;
constexpr uint64_t kPageWords = 2ull * kPageTokens * kHkv * kRowWords;

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

struct Shape {
    uint32_t head_dim = kD;
    bool gated = true;
    bool tied = true;
    bool bad_embedding = false;  // one embedding row's scale is +inf (with an untied head, so the head loads)
};

Model gd_then_attention(const Shape& sh) {
    Model m;
    m.name = "fx-gated-delta-then-attention";
    m.layers = {state(kStateBytes, RT_LAYER_GATED_DELTA), with_half_split(attn(kHq, kHkv, sh.head_dim), false)};
    m.hidden = kHidden;
    m.vocab = kVocab;
    return m;
}

std::string write_checkpoint(uint64_t seed, const Shape& sh) {
    std::unordered_map<std::string, mx::array> t;
    uint64_t n = seed;
    auto normal = [&n](mx::Shape s, float scale) {
        return mx::multiply(mx::random::normal(s, mx::float32, mx::random::key(++n)), mx::array(scale));
    };
    auto qlinear = [&](const std::string& name, int out, int in, float scale) {
        const std::vector<mx::array> q = mx::quantize(normal({out, in}, scale), 64, 8);
        t.emplace(name + ".weight", q[0]);
        t.emplace(name + ".scales", mx::astype(q[1], mx::bfloat16));
        t.emplace(name + ".biases", mx::astype(q[2], mx::bfloat16));
    };
    auto norm = [&](const std::string& name, int d) {
        t.emplace(name, mx::astype(mx::add(mx::array(1.0f), normal({d}, 0.05f)), mx::bfloat16));
    };
    const int D = int(sh.head_dim);
    const std::string p = "language_model.model.";
    qlinear(p + "embed_tokens", kVocab, kHidden, 1.0f);
    if (sh.bad_embedding) {
        mx::array sc = mx::astype(t.at(p + "embed_tokens.scales"), mx::float32);
        sc = mx::slice_update(sc, mx::array({INFINITY}, {1, 1}), mx::Shape{5, 0}, mx::Shape{6, 1});
        t.insert_or_assign(p + "embed_tokens.scales", mx::astype(sc, mx::bfloat16));
    }
    if (!sh.tied) qlinear("language_model.lm_head", kVocab, kHidden, 0.5f);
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
            qlinear(l + "self_attn.q_proj", int(kHq) * D * (sh.gated ? 2 : 1), kHidden, 0.2f);
            qlinear(l + "self_attn.k_proj", int(kHkv) * D, kHidden, 0.2f);
            qlinear(l + "self_attn.v_proj", int(kHkv) * D, kHidden, 0.2f);
            qlinear(l + "self_attn.o_proj", kHidden, int(kHq) * D, 0.2f);
            norm(l + "self_attn.q_norm.weight", D);
            norm(l + "self_attn.k_norm.weight", D);
        }
        qlinear(l + "mlp.gate_proj", kWidth, kHidden, 0.2f);
        qlinear(l + "mlp.up_proj", kWidth, kHidden, 0.2f);
        qlinear(l + "mlp.down_proj", kHidden, kWidth, 0.2f);
    }
    char path[] = "/tmp/rt-fx-step-XXXXXX";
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
    Shape sh;
    Model model;
    rt_model_desc m{};
    std::string shard;
    const char* shards[1]{};
    rt_weights_desc w{};
    rt_weight_conventions cv{};
    rt_mlx_settings st{};
    rt_pool_desc pool{};

    Open(const std::string& path, uint32_t math, const Shape& s = Shape()) : sh(s), model(gd_then_attention(s)), shard(path) {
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
        w.tie_embeddings = s.tied ? 1 : 0;
        w.attn_output_gate = s.gated ? 1 : 0;
        w.attn_qk_norm = 1;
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
        st.attn_read = RT_MLX_ATTN_GATHER_SDPA;
        st.moe_path = RT_MLX_MOE_DECODE_FAST;
        st.math = math;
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

// ---- reading the engine ----------------------------------------------------------------------------------------

std::vector<uint8_t> state_bytes(rt_engine* e, rt_snapshot_ref snap) {
    std::vector<uint8_t> b(kFxStateBytes);
    rt_error err{};
    if (rt_snapshot_read_raw(e, snap, b.data(), b.size(), &err) != RT_OK) die("rt_snapshot_read_raw", err);
    return b;
}

// The K/V words of a sequence's positions [0, n): for each position, K then V of each KV head (D + 1 words a row).
std::vector<int32_t> kv_words(rt_engine* e, const Seq& s, uint32_t n) {
    std::vector<int32_t> out;
    std::vector<int32_t> page(kPageWords);
    for (uint32_t b = 0; b * kPageTokens < n; ++b) {
        rt_error err{};
        if (rt_page_read_raw(e, s.pages[b], page.data(), page.size() * 4, &err) != RT_OK) die("rt_page_read_raw", err);
        for (uint32_t t = b * kPageTokens; t < std::min(n, (b + 1) * kPageTokens); ++t)
            for (uint32_t kv = 0; kv < 2; ++kv)
                for (uint32_t g = 0; g < kHkv; ++g) {
                    const uint64_t at = ((uint64_t(kv) * kPageTokens + t % kPageTokens) * kHkv + g) * kRowWords;
                    out.insert(out.end(), page.begin() + std::ptrdiff_t(at), page.begin() + std::ptrdiff_t(at + kRowWords));
                }
    }
    return out;
}

uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    return h;
}

struct Run {
    std::vector<uint32_t> emitted;           // every step's token, the prompt's steps included
    std::vector<std::vector<uint8_t>> state;  // the state after every step
    std::vector<std::vector<int32_t>> kv;     // the K/V words of every position so far, after every step
};

// One sequence: the prompt in one plan (chunk = 0) or one token a plan (chunk = 1), then `decode` steps.
Run run_seq(Driver& d, uint64_t id, const std::vector<uint32_t>& prompt_tokens, bool one_a_plan, uint32_t decode,
            uint64_t& plan_id, bool read_bytes = true) {
    Run r;
    Seq s;
    s.id = id;
    s.sample.kind = RT_SAMPLE_GREEDY;
    size_t fed = one_a_plan ? 1 : prompt_tokens.size();
    s.next.assign(prompt_tokens.begin(), prompt_tokens.begin() + std::ptrdiff_t(fed));
    std::vector<Seq> seqs{s};
    StepBuf b;
    for (;;) {
        d.build(b, seqs, ++plan_id, 0);
        d.run(b, rt_collect);
        d.advance(b, seqs);
        Seq& q = seqs[0];
        r.emitted.push_back(q.emitted.back());
        if (read_bytes) {  // the FX layout's bytes; a float engine's run reads tokens only
            r.state.push_back(state_bytes(d.engine(), q.snap));
            r.kv.push_back(kv_words(d.engine(), q, q.context_len));
        }
        if (fed < prompt_tokens.size()) {
            q.next.assign(1, prompt_tokens[fed++]);  // the prompt's next token, not the one picked
            continue;
        }
        if (decode-- == 0) break;
    }
    // Hand the pages and the snapshot back, so one engine can run several sequences.
    rt_error err{};
    if (!seqs[0].pages.empty() &&
        rt_page_free(d.engine(), seqs[0].pages.data(), uint32_t(seqs[0].pages.size()), &err) != RT_OK)
        die("rt_page_free", err);
    if (seqs[0].snap.generation && rt_snapshot_free(d.engine(), &seqs[0].snap, 1, &err) != RT_OK)
        die("rt_snapshot_free", err);
    return r;
}

// ---- the host twins, composed without the engine ---------------------------------------------------------------

struct HostQ {
    std::vector<rtfx_u32> w;
    std::vector<rtfx_u16> sc, bi;
    std::vector<rtfx_i32> emin;
    int out = 0, k = 0, bits = 8;
};

template <typename T>
std::vector<T> host(const mx::array& a, mx::Dtype view) {
    const mx::array c = mx::contiguous(mx::view(a, view));
    mx::eval(c);
    return std::vector<T>(c.data<T>(), c.data<T>() + c.size());
}

struct Host {
    std::map<std::string, mx::array> t;
    std::map<std::string, HostQ> q;
    rt::FxRope rope;
    rt::FxAttnScale sc;
    rt::FxGdnLayer gdn;
    rtfx_u32 eps = f32_bits(1e-6f);

    explicit Host(const std::string& path) {
        for (auto& [name, a] : mx::load_safetensors(path).first) t.emplace(name, a);
        CHECK(rt::fx_rope_spec(int(kD), int(kD), false, f32_bits(10000.0f), rope).empty());
        CHECK(rt::fx_attn_scale(f32_bits(1.0f / std::sqrt(float(kD))), sc).empty());
        const std::string l0 = "language_model.model.layers.0.linear_attn.";
        const std::vector<rtfx_u16> cw = host<rtfx_u16>(t.at(l0 + "conv1d.weight"), mx::uint16);
        const std::vector<rtfx_u16> nw = host<rtfx_u16>(t.at(l0 + "norm.weight"), mx::uint16);
        const std::vector<rtfx_u32> al = host<rtfx_u32>(t.at(l0 + "A_log"), mx::uint32);
        const std::vector<rtfx_u32> dt = host<rtfx_u32>(t.at(l0 + "dt_bias"), mx::uint32);
        rt::FxGdnSpec s;
        s.key_heads = kHk;
        s.value_heads = kHv;
        s.key_dim = kDk;
        s.value_dim = kDv;
        s.conv_kernel = kConv;
        s.conv_w = cw.data();
        s.norm_w = nw.data();
        s.A_log = al.data();
        s.dt_bias = dt.data();
        s.l2_eps = eps;
        s.rms_eps = eps;
        CHECK(rt::fx_gdn_load(s, gdn) == nullptr);
    }
    const HostQ& Q(const std::string& name) {
        auto it = q.find(name);
        if (it != q.end()) return it->second;
        HostQ h;
        h.w = host<rtfx_u32>(t.at(name + ".weight"), mx::uint32);
        h.sc = host<rtfx_u16>(t.at(name + ".scales"), mx::uint16);
        h.bi = host<rtfx_u16>(t.at(name + ".biases"), mx::uint16);
        h.out = t.at(name + ".scales").shape(0);
        h.k = t.at(name + ".scales").shape(1) * 64;
        CHECK(rt::fx_row_exponents(h.sc.data(), h.bi.data(), h.out, h.k / 64, h.emin).empty());
        return q.emplace(name, std::move(h)).first->second;
    }
    std::vector<rtfx_u16> norm_w(const std::string& name) { return host<rtfx_u16>(t.at(name), mx::uint16); }

    rt::FxVec lin(const rt::FxVec& x, const std::string& name) {
        const HostQ& h = Q(name);
        std::vector<rtfx_u64> R(size_t(h.out) * 2);
        rt::fx_qmv_rows_cpu(x.m.data(), h.w.data(), h.sc.data(), h.bi.data(), h.emin.data(), R.data(), 1, h.k, h.out,
                            h.bits);
        rt::FxVec y;
        y.m.assign(size_t(h.out), 0);
        rt::fx_requant_rows_cpu(R.data(), h.emin.data(), &x.e, y.m.data(), &y.e, 1, h.out);
        return y;
    }
    rt::FxVec norm(const std::vector<rtfx_i64>& xm, rtfx_i32 xe, const std::string& w) {
        const std::vector<rtfx_u16> wb = norm_w(w);
        rt::FxVec y;
        y.m.assign(xm.size(), 0);
        CHECK(rt::fx_norm(xm.data(), xe, int(xm.size()), wb.data(), eps, true, y.m.data(), &y.e));
        return y;
    }
};

struct Resid {
    std::vector<rtfx_i64> m;
    rtfx_i32 e = 0;
};

void add(Resid& r, const rt::FxVec& d) {
    std::vector<rtfx_i64> o(r.m.size());
    rtfx_i32 oe = 0;
    rt::fx_residual_add(r.m.data(), r.e, d.m.data(), d.e, int(r.m.size()), o.data(), &oe);
    r.m = std::move(o);
    r.e = oe;
}

// One sequence through the twins, one token at a time, with its own K/V pages (page b holds positions
// [b P, (b + 1) P), the layout the engine uses for this model's one attention slot) and its own state.
struct HostSeq {
    Host& H;
    rt::FxGdnState st;
    rt::FxKvLayout L;
    std::vector<rtfx_i32> pool;
    uint32_t ctx = 0;

    explicit HostSeq(Host& h) : H(h) {
        rt::fx_gdn_state_init(H.gdn, st);
        L.page_tokens = kPageTokens;
        L.kv_heads = kHkv;
        L.head_dim = kD;
        L.base = 0;
        L.page_words = kPageWords;
    }

    uint32_t step(uint32_t token) {
        const std::string p = "language_model.model.";
        // The boundary, as the engine has it: MLX's dequantization of the embedding row to bfloat16.
        const mx::array ids = mx::array({token}, {1}, mx::uint32);
        const mx::array& ew = H.t.at(p + "embed_tokens.weight");
        const mx::array row = mx::dequantize(mx::take(ew, ids, 0), mx::take(H.t.at(p + "embed_tokens.scales"), ids, 0),
                                             mx::take(H.t.at(p + "embed_tokens.biases"), ids, 0), 64, 8, "affine", {},
                                             mx::bfloat16);
        const std::vector<rtfx_u16> xb = host<rtfx_u16>(row, mx::uint16);
        rt::FxVec x0;
        CHECK(rt::fx_from_bf16(xb.data(), xb.size(), x0));
        Resid r{std::vector<rtfx_i64>(x0.m.begin(), x0.m.end()), x0.e};
        const uint32_t pos = ctx;
        for (int li = 0; li < 2; ++li) {
            const std::string l = p + "layers." + std::to_string(li) + ".";
            const rt::FxVec h = H.norm(r.m, r.e, l + "input_layernorm.weight");
            rt::FxVec o;
            if (li == 0) {
                const std::string a = l + "linear_attn.";
                const rt::FxVec qkv = H.lin(h, a + "in_proj_qkv"), z = H.lin(h, a + "in_proj_z"),
                                bb = H.lin(h, a + "in_proj_b"), aa = H.lin(h, a + "in_proj_a");
                rt::FxVec y;
                y.m.assign(size_t(kHv) * kDv, 0);
                CHECK(rt::fx_gdn_step(H.gdn, st, qkv.m.data(), qkv.e, z.m.data(), z.e, aa.m.data(), aa.e, bb.m.data(),
                                      bb.e, y.m.data(), &y.e) == nullptr);
                o = H.lin(y, a + "out_proj");
            } else {
                const std::string a = l + "self_attn.";
                const rt::FxVec qp = H.lin(h, a + "q_proj"), kp = H.lin(h, a + "k_proj"), vp = H.lin(h, a + "v_proj");
                std::vector<rtfx_i32> qm(size_t(kHq) * kD), qe(kHq), gm(size_t(kHq) * kD);
                for (uint32_t g = 0; g < kHq; ++g) {
                    // q_proj per head: q (D), then the gate (D)
                    std::vector<rtfx_i64> xq(kD);
                    for (uint32_t i = 0; i < kD; ++i) {
                        xq[i] = qp.m[size_t(g) * 2 * kD + i];
                        gm[size_t(g) * kD + i] = qp.m[size_t(g) * 2 * kD + kD + i];
                    }
                    const std::vector<rtfx_u16> w = H.norm_w(a + "q_norm.weight");
                    std::vector<rtfx_i32> n(kD);
                    rtfx_i32 ne = 0;
                    CHECK(rt::fx_norm(xq.data(), qp.e, int(kD), w.data(), H.eps, true, n.data(), &ne));
                    rt::fx_rope(H.rope, n.data(), ne, pos, &qm[size_t(g) * kD], &qe[g]);
                }
                rtfx_i32* page = nullptr;
                const uint32_t b = pos / kPageTokens;
                if (pool.size() < size_t(b + 1) * kPageWords) pool.resize(size_t(b + 1) * kPageWords, 0);
                page = pool.data();
                for (uint32_t g = 0; g < kHkv; ++g) {
                    std::vector<rtfx_i64> xk(kD);
                    for (uint32_t i = 0; i < kD; ++i) xk[i] = kp.m[size_t(g) * kD + i];
                    const std::vector<rtfx_u16> w = H.norm_w(a + "k_norm.weight");
                    std::vector<rtfx_i32> n(kD), km(kD);
                    rtfx_i32 ne = 0, ke = 0;
                    CHECK(rt::fx_norm(xk.data(), kp.e, int(kD), w.data(), H.eps, true, n.data(), &ne));
                    rt::fx_rope(H.rope, n.data(), ne, pos, km.data(), &ke);
                    rt::fx_kv_write(page, L, b, pos % kPageTokens, 0, g, km.data(), ke);
                    rt::fx_kv_write(page, L, b, pos % kPageTokens, 1, g, &vp.m[size_t(g) * kD], vp.e);
                }
                std::vector<uint32_t> bt(b + 1);
                for (uint32_t i = 0; i <= b; ++i) bt[i] = i;
                rt::FxKvView view;
                view.pool = pool.data();
                view.block_table = bt.data();
                view.L = L;
                std::vector<rtfx_i32> ym(size_t(kHq) * kD), ye(kHq);
                CHECK(rt::fx_attention(int(kHq), int(kHkv), int(kD), H.sc, qm.data(), qe.data(), view, pos + 1,
                                       ym.data(), ye.data())
                          .empty());
                rt::FxVec y;
                y.m.assign(size_t(kHq) * kD, 0);
                rt::fx_attn_gate(ym.data(), ye.data(), int(kHq), int(kD), gm.data(), qp.e, y.m.data(), &y.e);
                o = H.lin(y, a + "o_proj");
            }
            add(r, o);
            const rt::FxVec h2 = H.norm(r.m, r.e, l + "post_attention_layernorm.weight");
            const rt::FxVec g = H.lin(h2, l + "mlp.gate_proj"), u = H.lin(h2, l + "mlp.up_proj");
            rt::FxVec sw;
            sw.m.assign(g.m.size(), 0);
            rt::fx_swiglu(g.m.data(), g.e, u.m.data(), u.e, int(g.m.size()), sw.m.data(), &sw.e);
            add(r, H.lin(sw, l + "mlp.down_proj"));
        }
        const rt::FxVec hf = H.norm(r.m, r.e, p + "norm.weight");
        const HostQ& head = H.Q(p + "embed_tokens");
        std::vector<rtfx_u64> R(size_t(head.out) * 2);
        rt::fx_qmv_rows_cpu(hf.m.data(), head.w.data(), head.sc.data(), head.bi.data(), head.emin.data(), R.data(), 1,
                            head.k, head.out, head.bits);
        rtfx_u32 idx = 0;
        rt::fx_argmax_rows_cpu(R.data(), head.emin.data(), &idx, 1, head.out);
        ++ctx;
        return idx;
    }

    std::vector<uint8_t> state_bytes() const {
        std::vector<uint8_t> b;
        auto put = [&b](const auto& v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
            b.insert(b.end(), p, p + v.size() * sizeof(v[0]));
        };
        put(st.S);
        put(st.S_e);
        put(st.conv_m);
        put(st.conv_e);
        return b;
    }
    std::vector<int32_t> kv_words() const {
        std::vector<int32_t> out;
        for (uint32_t t = 0; t < ctx; ++t)
            for (uint32_t kv = 0; kv < 2; ++kv)
                for (uint32_t g = 0; g < kHkv; ++g) {
                    const uint64_t at = uint64_t(t / kPageTokens) * kPageWords + L.offset(kv, t % kPageTokens, g);
                    out.insert(out.end(), pool.begin() + std::ptrdiff_t(at), pool.begin() + std::ptrdiff_t(at + kRowWords));
                }
        return out;
    }
};

// ---- refusals ---------------------------------------------------------------------------------------------------

bool has(const char* msg, const char* needle) { return std::strstr(msg, needle) != nullptr; }

#define EXPECT_REFUSED(call, want, needle)                                                                       \
    do {                                                                                                         \
        rt_error err_{};                                                                                         \
        const int32_t got_ = (call);                                                                             \
        if (got_ != (want) || !has(err_.message, needle))                                                        \
            std::fprintf(stderr, "  %s: status %d (want %d): %s\n", #call, got_, int(want), err_.message);      \
        CHECK(got_ == (want));                                                                                   \
        CHECK(has(err_.message, needle));                                                                        \
    } while (0)

// Creation through the factory; returns the engine (or null) and the error.
rt_engine* create(Open& o, rt_error& err) { return rt_engine_create_mlx_conv(&o.m, &o.w, &o.cv, &o.st, &o.pool, nullptr, nullptr, &err); }

const std::string& shard() {
    static const std::string s = write_checkpoint(23, Shape());
    return s;
}

}  // namespace

// The served step repeats itself: the same tokens, K/V words and state bytes on a second run in the same engine and
// in a second engine.
RT_TEST(the_fixed_step_repeats_itself_in_one_engine_and_across_two) {
    const std::vector<uint32_t> pr = prompt(4242, 6, kVocab);
    Open oa(shard(), RT_MATH_FIXED), ob(shard(), RT_MATH_FIXED);
    Driver a(oa.model, kPageTokens, oa.factory());
    uint64_t pid = 0;
    const Run r1 = run_seq(a, 1, pr, false, 20, pid);
    const Run r2 = run_seq(a, 2, pr, false, 20, pid);
    Driver b(ob.model, kPageTokens, ob.factory());
    uint64_t pid_b = 0;
    const Run r3 = run_seq(b, 1, pr, false, 20, pid_b);
    CHECK(r1.emitted == r2.emitted);
    CHECK(r1.emitted == r3.emitted);
    CHECK(r1.state == r2.state);
    CHECK(r1.state == r3.state);
    CHECK(r1.kv == r2.kv);
    CHECK(r1.kv == r3.kv);
    std::fprintf(stderr, "  %zu steps, last state digest %016llx, last K/V digest %016llx (%zu words), tokens:",
                 r1.emitted.size(), (unsigned long long)fnv(r1.state.back().data(), r1.state.back().size()),
                 (unsigned long long)fnv(r1.kv.back().data(), r1.kv.back().size() * 4), r1.kv.back().size());
    for (uint32_t t : r1.emitted) std::fprintf(stderr, " %u", t);
    std::fprintf(stderr, "\n");
    // The state is not all zero and the tokens are not all one value: the comparison compares something.
    size_t nz = 0;
    for (uint8_t v : r1.state.back()) nz += v != 0;
    CHECK(nz > 0);
    CHECK(std::set<uint32_t>(r1.emitted.begin(), r1.emitted.end()).size() > 1);
}

// The served step equals the twins composed on the host, token by token: the token, every K/V word written so far,
// every state byte. 5 prompt tokens one a plan, then 14 decode steps, crossing a page.
RT_TEST(the_fixed_step_equals_the_host_twins) {
    const std::vector<uint32_t> pr = prompt(777, 5, kVocab);
    Open o(shard(), RT_MATH_FIXED);
    Driver d(o.model, kPageTokens, o.factory());
    uint64_t pid = 0;
    const Run r = run_seq(d, 9, pr, true, 14, pid);
    Host H(shard());
    HostSeq h(H);
    size_t steps = 0, tok_same = 0, kv_same = 0, st_same = 0;
    uint32_t next = pr[0];
    for (size_t i = 0; i < r.emitted.size(); ++i) {
        const uint32_t pick = h.step(next);
        ++steps;
        tok_same += pick == r.emitted[i];
        kv_same += h.kv_words() == r.kv[i];
        st_same += h.state_bytes() == r.state[i];
        if (pick != r.emitted[i] || h.kv_words() != r.kv[i] || h.state_bytes() != r.state[i])
            std::fprintf(stderr, "  step %zu: token %u vs host %u, kv %s, state %s\n", i, r.emitted[i], pick,
                         h.kv_words() == r.kv[i] ? "same" : "DIFFERS", h.state_bytes() == r.state[i] ? "same" : "DIFFERS");
        next = i + 1 < pr.size() ? pr[i + 1] : r.emitted[i];
    }
    std::fprintf(stderr, "  %zu steps: tokens %zu/%zu, K/V words %zu/%zu, state bytes %zu/%zu equal (%zu K/V words and "
                 "%zu state bytes at the end)\n",
                 steps, tok_same, steps, kv_same, steps, st_same, steps, r.kv.back().size(), r.state.back().size());
    CHECK(steps == 19);
    CHECK(tok_same == steps);
    CHECK(kv_same == steps);
    CHECK(st_same == steps);
}

// A prefill of N tokens in one plan equals the same tokens one a plan: the tokens picked after the prompt, the K/V
// words of every position and the state bytes, at every step after the prompt.
RT_TEST(a_prefill_equals_its_tokens_one_a_plan) {
    const std::vector<uint32_t> pr = prompt(31337, 9, kVocab);
    Open o(shard(), RT_MATH_FIXED);
    Driver d(o.model, kPageTokens, o.factory());
    uint64_t pid = 0;
    const Run whole = run_seq(d, 1, pr, false, 12, pid);
    const Run single = run_seq(d, 2, pr, true, 12, pid);
    // whole: step 0 is the prompt; single: steps 0..8 are the prompt's tokens. Step k after the prompt is
    // whole[k] and single[8 + k].
    CHECK(whole.emitted.size() == 13 && single.emitted.size() == 21);
    size_t same = 0;
    for (size_t k = 0; k < whole.emitted.size(); ++k) {
        const size_t j = pr.size() - 1 + k;
        const bool eq = whole.emitted[k] == single.emitted[j] && whole.state[k] == single.state[j] &&
                        whole.kv[k] == single.kv[j];
        if (!eq) std::fprintf(stderr, "  step %zu after the prompt differs\n", k);
        same += eq;
    }
    std::fprintf(stderr, "  %zu of %zu steps equal (tokens, %zu K/V words, %zu state bytes at the end)\n", same,
                 whole.emitted.size(), whole.kv.back().size(), whole.state.back().size());
    CHECK(same == whole.emitted.size());
}

// Not a bit claim: the fixed-point step computes the model the float step computes. The same prompt is fed one token
// a plan under the library math and under RT_MATH_FIXED, so every step predicts from the same forced inputs, and the
// picks are counted. The two differ where the float step's own rounding decides a near tie; the count is printed.
RT_TEST(the_fixed_step_picks_the_float_steps_tokens_on_forced_inputs) {
    const std::vector<uint32_t> pr = prompt(1717, 40, kVocab);
    Open of(shard(), RT_MATH_FIXED), ol(shard(), RT_MATH_LIBRARY);
    Driver f(of.model, kPageTokens, of.factory()), l(ol.model, kPageTokens, ol.factory());
    uint64_t pf = 0, pl = 0;
    const Run rf = run_seq(f, 1, pr, true, 0, pf, false), rl = run_seq(l, 1, pr, true, 0, pl, false);
    CHECK(rf.emitted.size() == pr.size() && rl.emitted.size() == pr.size());
    size_t same = 0;
    for (size_t i = 0; i < pr.size() && i < rf.emitted.size() && i < rl.emitted.size(); ++i)
        same += rf.emitted[i] == rl.emitted[i];
    std::fprintf(stderr, "  %zu of %zu forced steps pick the float step's token\n", same, pr.size());
    CHECK(same * 10 >= pr.size() * 9);
}

// The math is chosen at creation: set_math refuses FIXED on an engine created otherwise, and an engine created FIXED
// refuses every other math. Library, pinned and exact engines are untouched by the field (math 0 is the default).
RT_TEST(the_math_is_chosen_at_creation) {
    rt_error err{};
    {
        Open o(shard(), RT_MATH_LIBRARY);
        rt_engine* e = create(o, err);
        CHECK(e != nullptr);
        EXPECT_REFUSED(rt_engine_set_math(e, RT_MATH_FIXED, &err_), RT_INVALID_ARGUMENT,
                       "create the engine with rt_mlx_settings.math = RT_MATH_FIXED");
        uint32_t mode = 9;
        uint64_t nodes = 0;
        CHECK(rt_engine_math_get(e, &mode, &nodes, &err) == RT_OK && mode == RT_MATH_LIBRARY);
        rt_engine_destroy(e);
    }
    {
        Open o(shard(), RT_MATH_PINNED);  // the field takes the other maths at creation too
        rt_engine* e = create(o, err);
        CHECK(e != nullptr);
        uint32_t mode = 9;
        uint64_t nodes = 0;
        CHECK(rt_engine_math_get(e, &mode, &nodes, &err) == RT_OK && mode == RT_MATH_PINNED);
        rt_engine_destroy(e);
    }
    Open o(shard(), RT_MATH_FIXED);
    rt_engine* e = create(o, err);
    CHECK(e != nullptr);
    for (uint32_t m : {RT_MATH_LIBRARY, RT_MATH_PINNED, RT_MATH_EXACT})
        EXPECT_REFUSED(rt_engine_set_math(e, m, &err_), RT_UNSUPPORTED, "created with RT_MATH_FIXED");
    CHECK(rt_engine_set_math(e, RT_MATH_FIXED, &err) == RT_OK);
    uint32_t mode = 9;
    uint64_t nodes = 0;
    CHECK(rt_engine_math_get(e, &mode, &nodes, &err) == RT_OK && mode == RT_MATH_FIXED);
    // The pools are sized for FX words: the page is 2 P Hkv (D + 1) words, the snapshot the FX state.
    rt_engine_caps caps{};
    CHECK(rt_engine_describe(e, &caps, &err) == RT_OK);
    CHECK(caps.page_bytes == kPageWords * 4);
    CHECK(caps.snapshot_bytes == kFxStateBytes);
    rt_engine_destroy(e);
}

// Every engine call FX-5a does not build is refused by name on a fixed engine.
RT_TEST(the_fixed_engine_refuses_what_fx5a_does_not_build) {
    rt_error err{};
    Open o(shard(), RT_MATH_FIXED);
    rt_engine* e = create(o, err);
    CHECK(e != nullptr);
    EXPECT_REFUSED(rt_engine_set_overlap(e, 1, &err_), RT_UNSUPPORTED, "no overlapped step");
    EXPECT_REFUSED(rt_engine_set_step_program(e, RT_STEP_PROGRAM_COMPILED, &err_), RT_UNSUPPORTED, "no step program");
    EXPECT_REFUSED(rt_engine_set_step_program(e, RT_STEP_PROGRAM_FUSED, &err_), RT_UNSUPPORTED, "no step program");
    rt_page_ref pg{};
    rt_snapshot_ref sn{};
    CHECK(rt_page_alloc(e, 1, &pg, &err) == RT_OK);
    CHECK(rt_snapshot_alloc(e, 1, &sn, &err) == RT_OK);
    std::vector<float> f(1 << 16);
    rt_engine_caps caps{};
    CHECK(rt_engine_describe(e, &caps, &err) == RT_OK);
    const uint64_t pf = caps.page_bytes / 2, sf = caps.snapshot_bytes / 4;
    EXPECT_REFUSED(rt_page_read(e, pg, f.data(), pf, &err_), RT_UNSUPPORTED, "rt_page_read: the engine was created with RT_MATH_FIXED");
    EXPECT_REFUSED(rt_page_write(e, pg, f.data(), pf, &err_), RT_UNSUPPORTED, "rt_page_write: the engine was created with RT_MATH_FIXED");
    EXPECT_REFUSED(rt_snapshot_read(e, sn, f.data(), sf, &err_), RT_UNSUPPORTED, "rt_snapshot_read: the engine was created with RT_MATH_FIXED");
    EXPECT_REFUSED(rt_snapshot_write(e, sn, f.data(), sf, &err_), RT_UNSUPPORTED, "rt_snapshot_write: the engine was created with RT_MATH_FIXED");
    rt_kv_slot_desc kd{};
    EXPECT_REFUSED(rt_kv_slot_get(e, 0, &kd, &err_), RT_UNSUPPORTED, "rt_kv_slot_get: the engine was created with RT_MATH_FIXED");
    // The raw calls copy the bytes as they are.
    std::vector<uint8_t> raw(caps.page_bytes);
    CHECK(rt_page_read_raw(e, pg, raw.data(), raw.size(), &err) == RT_OK);
    rt_engine_destroy(e);
}

// A step FX-5a does not build is refused by name, for its sequence.
RT_TEST(a_fixed_step_fx5a_does_not_build_is_refused_by_name) {
    Open o(shard(), RT_MATH_FIXED);
    Driver d(o.model, kPageTokens, o.factory());
    uint64_t pid = 0;
    auto refused = [&](const std::function<void(StepBuf&, std::vector<uint32_t>&)>& change, const char* needle) {
        Seq s;
        s.id = 77;
        s.next = prompt(5, 3, kVocab);
        s.sample.kind = RT_SAMPLE_GREEDY;
        std::vector<Seq> seqs{s};
        StepBuf b;
        d.build(b, seqs, ++pid, 0);
        std::vector<uint32_t> drafts;
        change(b, drafts);
        d.run(b, rt_collect);
        const bool ok = b.rseqs[0].status == RT_UNSUPPORTED && has(last_step_failure().c_str(), needle);
        if (!ok) std::fprintf(stderr, "  want '%s': status %d: %s\n", needle, b.rseqs[0].status, last_step_failure().c_str());
        CHECK(ok);
        rt_error err{};
        rt_page_free(d.engine(), seqs[0].pages.data(), uint32_t(seqs[0].pages.size()), &err);
        rt_snapshot_free(d.engine(), &b.snap_out[0], 1, &err);
    };
    refused(
        [](StepBuf& b, std::vector<uint32_t>&) {
            b.seqs[0].emit_logits = 1;
            b.rlogits.assign(kVocab, 0.0f);
            b.result.logits = b.rlogits.data();
            b.result.logits_capacity = b.rlogits.size();
        },
        "RT_MATH_FIXED refuses emit_logits");
    refused(
        [](StepBuf& b, std::vector<uint32_t>&) {
            b.seqs[0].sample.kind = RT_SAMPLE_SEEDED;
            b.seqs[0].sample.temperature = 1.0f;
            b.seqs[0].sample.top_p = 1.0f;
            b.seqs[0].sample.seed = 3;
        },
        "RT_MATH_FIXED refuses seeded sampling");
    static std::vector<uint32_t> draft{1};
    refused(
        [](StepBuf& b, std::vector<uint32_t>&) {
            b.seqs[0].draft_count = 1;
            b.seqs[0].draft_offset = 0;
            b.plan.draft_token_count = 1;
            b.plan.draft_tokens = draft.data();
            // one more page row: the verify rows need a position each
        },
        "RT_MATH_FIXED refuses draft tokens");
}

// What creation refuses by name under RT_MATH_FIXED.
RT_TEST(creation_refuses_by_name_what_fx5a_does_not_build) {
    rt_error err{};
    auto refused = [&](Open& o, int32_t want, const char* needle) {
        rt_error e2{};
        rt_engine* e = create(o, e2);
        const bool ok = e == nullptr && e2.status == want && has(e2.message, needle);
        if (!ok) std::fprintf(stderr, "  want %d '%s': status %d: %s\n", int(want), needle, e2.status, e2.message);
        CHECK(ok);
        if (e) rt_engine_destroy(e);
    };
    (void)err;
    {  // a (theta, rope_dims) pair with no frozen table: head_dim 32 rotates 32 dims at theta 10000
        Shape s;
        s.head_dim = 32;
        const std::string sh16 = write_checkpoint(5, s);
        Open o(sh16, RT_MATH_FIXED, s);
        refused(o, RT_UNSUPPORTED, "has no frozen inverse-frequency table");
        Open lib(sh16, RT_MATH_LIBRARY, s);  // the library math takes it
        rt_error e2{};
        rt_engine* e = create(lib, e2);
        CHECK(e != nullptr);
        if (e) rt_engine_destroy(e);
        std::remove(sh16.c_str());
    }
    {  // no output gate
        Shape s;
        s.gated = false;
        const std::string sh = write_checkpoint(6, s);
        Open o(sh, RT_MATH_FIXED, s);
        refused(o, RT_UNSUPPORTED, "RT_MATH_FIXED needs the attention output gate");
        std::remove(sh.c_str());
    }
    {  // the verify arm
        Open o(shard(), RT_MATH_FIXED);
        o.st.test_arm = RT_MLX_ARM_VERIFY;
        refused(o, RT_UNSUPPORTED, "RT_MATH_FIXED has no verify arm");
    }
    {  // an MoE layer: the executor refuses MoE for every math before the FX check is reached
        Open o(shard(), RT_MATH_FIXED);
        o.model.layers[1].mlp_kind = RT_MLP_MOE;
        o.m = o.model.desc();
        o.m.dtype = RT_DTYPE_BF16;
        o.m.weights_manifest = "the checkpoint written by this test";
        o.w.moe_experts = 4;
        o.w.moe_top_k = 2;
        o.w.moe_intermediate = 64;
        refused(o, RT_UNSUPPORTED, "MoE");
    }
    {  // an unknown math, a recurrence kernel fixed math does not run
        Open o(shard(), 9);
        refused(o, RT_INVALID_ARGUMENT, "settings.math is not a known value");
        Open r(shard(), RT_MATH_FIXED);
        r.st.gd_token = RT_MLX_GD_ONE_TOKEN;
        refused(r, RT_INVALID_ARGUMENT, "ONE_TOKEN with math = FIXED");
    }
}

// A non-finite value is carried by the FX ops, never made by them, and the step that meets it is refused by name.
RT_TEST(a_non_finite_embedding_is_refused_by_name) {
    Shape s;
    s.tied = false;
    s.bad_embedding = true;
    const std::string sh = write_checkpoint(41, s);
    Open o(sh, RT_MATH_FIXED, s);
    Driver d(o.model, kPageTokens, o.factory());
    Seq q;
    q.id = 3;
    q.next = {5};  // the row whose scale is +inf
    q.sample.kind = RT_SAMPLE_GREEDY;
    std::vector<Seq> seqs{q};
    StepBuf b;
    d.build(b, seqs, 1, 0);
    d.run(b, rt_collect);
    const std::string msg = last_step_failure();
    std::fprintf(stderr, "  refused: %s\n", msg.c_str());
    CHECK(b.rseqs[0].status == RT_INTERNAL);
    CHECK(has(msg.c_str(), "RT_MATH_FIXED"));
    CHECK(has(msg.c_str(), "non-finite"));
    // Another token of the same engine still runs.
    Seq q2;
    q2.id = 4;
    q2.next = {6};
    q2.sample.kind = RT_SAMPLE_GREEDY;
    std::vector<Seq> seqs2{q2};
    StepBuf b2;
    d.build(b2, seqs2, 2, 0);
    d.run(b2, rt_collect);
    CHECK(b2.rseqs[0].status == RT_OK);
    std::remove(sh.c_str());
}

RT_TEST_MAIN()

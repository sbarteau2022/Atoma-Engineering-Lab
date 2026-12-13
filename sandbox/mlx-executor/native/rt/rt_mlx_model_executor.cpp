// Real-weight MLX executor. See rt_mlx_model_executor.h for scope and
// docs/RT_MOE_E2E_DESIGN.md for the design and frozen gates. The forward
// mirrors mlx-lm 0.32.2 models/qwen3_5.py + qwen3_next.py (reference R1)
// operation for operation, in float32.
#include "rt_mlx_model_executor.h"
#include "rt_paged_sdpa.h"
#include "rt_sampling.h"

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <type_traits>
#include <unordered_set>
#include <time.h>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace rt {
namespace {
namespace mx = mlx::core;

// Profile only: number of unevaluated primitive nodes reachable from `outs`
// (an upper bound on GPU dispatches for the step; fused/no-op primitives inflate it).
static size_t rt_count_graph_nodes(const std::vector<mx::array>& outs, std::unordered_map<std::string, size_t>* hist = nullptr) {
    std::unordered_set<std::uintptr_t> seen;
    std::vector<mx::array> stack(outs.begin(), outs.end());
    size_t n = 0;
    while (!stack.empty()) {
        mx::array a = stack.back();
        stack.pop_back();
        if (!seen.insert(a.id()).second) continue;
        if (a.is_available() || !a.has_primitive()) continue;
        ++n;
        if (hist) {
            std::string nm = a.primitive().name();
            if (nm == "AsType" || nm == "Slice" || nm == "Reshape" || nm == "Sigmoid") {
                std::string d = "[";
                if (!a.inputs().empty()) {
                    for (int v : a.inputs()[0].shape()) d += std::to_string(v) + "x";
                    d += "," + std::to_string(int(a.inputs()[0].dtype().val())) + ">" + std::to_string(int(a.dtype().val()));
                }
                nm += d + "]";
            }
            ++(*hist)[nm];
        }
        for (const auto& in : a.inputs()) stack.push_back(in);
    }
    return n;
}

// C1 host writeback helpers. Sources are evaluated arrays in unified memory (any strides); destinations are the
// persistent pool rows owned by PagePool / SnapshotStore. bf16 -> bf16 is a bit copy, bf16 -> f32 an exact widening.
inline float rt_bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

template <class T>
inline T rt_cvt_bf16(uint16_t b) {
    if constexpr (std::is_same_v<T, uint16_t>) return b;
    else return rt_bf16_to_f32(b);
}

// dst[(i * Hkv + h) * D + d] = src[0][h][t0 + i][d] for i in [0, count); src is [1, Hkv, L, D] with any strides.
template <class T>
void rt_scatter_kv_rows(const mx::array& src, uint32_t Hkv, uint32_t D, uint32_t t0, uint32_t count, T* dst) {
    const uint16_t* base = src.data<uint16_t>();
    const auto& st = src.strides();
    const int64_t sh = st[1], sl = st[2], sd = st[3];
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t h = 0; h < Hkv; ++h) {
            const uint16_t* p = base + int64_t(h) * sh + int64_t(t0 + i) * sl;
            T* q = dst + (uint64_t(i) * Hkv + h) * D;
            if constexpr (std::is_same_v<T, uint16_t>) {
                if (sd == 1) {
                    std::memcpy(q, p, size_t(D) * sizeof(uint16_t));
                    continue;
                }
            }
            for (uint32_t d = 0; d < D; ++d) q[d] = rt_cvt_bf16<T>(p[int64_t(d) * sd]);
        }
    }
}

// Fork-join over [0, n) on GCD's global queue. Bodies must not throw (callers validate first).
template <class F>
void rt_parallel_for(size_t n, F&& f) {
    if (n <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    struct Ctx {
        F* f;
    } ctx{&f};
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                     [](void* c, size_t i) { (*static_cast<Ctx*>(c)->f)(i); });
}

// f32 -> bf16, round to nearest even (the same rule mx::astype / slice_update apply when casting into a bf16 pool).
inline uint16_t rt_f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if (f != f) return uint16_t(0x7FC0);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

template <class S, class T>
inline T rt_cvt_el(S v) {
    if constexpr (std::is_same_v<S, uint16_t>) return rt_cvt_bf16<T>(v);
    else if constexpr (std::is_same_v<T, float>) return v;
    else return rt_f32_to_bf16_rne(v);
}

// Row-major copy of an evaluated array (any shape/strides) into a contiguous destination, converting element-wise.
template <class S, class T>
void rt_copy_flat_as(const mx::array& a, T* dst) {
    const S* p = a.data<S>();
    const int nd = int(a.ndim());
    if (a.flags().row_contiguous) {
        const size_t n = a.size();
        if constexpr (std::is_same_v<S, T>) std::memcpy(dst, p, n * sizeof(T));
        else for (size_t i = 0; i < n; ++i) dst[i] = rt_cvt_el<S, T>(p[i]);
        return;
    }
    if (nd == 0) {
        dst[0] = rt_cvt_el<S, T>(p[0]);
        return;
    }
    const auto& sh = a.shape();
    const auto& st = a.strides();
    const int64_t inner = sh[size_t(nd - 1)], sti = st[size_t(nd - 1)];
    const int64_t total = int64_t(a.size());
    if (total == 0) return;
    std::vector<int64_t> idx(size_t(nd), 0);
    for (int64_t out = 0; out < total; out += inner) {
        int64_t off = 0;
        for (int k = 0; k < nd - 1; ++k) off += idx[size_t(k)] * st[size_t(k)];
        for (int64_t j = 0; j < inner; ++j) dst[out + j] = rt_cvt_el<S, T>(p[off + j * sti]);
        for (int k = nd - 2; k >= 0; --k) {
            if (++idx[size_t(k)] < sh[size_t(k)]) break;
            idx[size_t(k)] = 0;
        }
    }
}

inline bool rt_host_copyable(const mx::array& a) { return a.dtype() == mx::bfloat16 || a.dtype() == mx::float32; }

template <class T>
void rt_copy_flat(const mx::array& a, T* dst) {
    if (a.dtype() == mx::bfloat16) rt_copy_flat_as<uint16_t, T>(a, dst);
    else rt_copy_flat_as<float, T>(a, dst);
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool valid_quant(uint32_t group, uint32_t bits) {
    const bool g = group == 32 || group == 64 || group == 128;
    const bool b = bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
    return g && b;
}

std::string shape_str(const mx::Shape& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}

}  // namespace

void validate_weights(const rt_model_desc& m, const rt_weights_desc& w) {
    if (w.abi_version != RT_ABI_VERSION) fail(RT_INVALID_ARGUMENT, "weights.abi_version mismatch");
    if (w.tensor_naming != RT_TENSORS_SAFETENSORS_V1)
        fail(RT_UNSUPPORTED, "weights.tensor_naming: only RT_TENSORS_SAFETENSORS_V1 is implemented");
    if (w.shard_count == 0 || !w.shards) fail(RT_INVALID_ARGUMENT, "weights.shards: none given");
    for (uint32_t i = 0; i < w.shard_count; ++i)
        if (!w.shards[i] || !*w.shards[i]) fail(RT_INVALID_ARGUMENT, "weights.shards[" + std::to_string(i) + "] empty");
    if (w.quant_rule_count && !w.quant_rules) fail(RT_INVALID_ARGUMENT, "weights.quant_rules is NULL");
    if (!w.prefix) fail(RT_INVALID_ARGUMENT, "weights.prefix is NULL");
    if (!valid_quant(w.quant_group_size, w.quant_bits)) fail(RT_INVALID_ARGUMENT, "weights: default quantization");
    for (uint32_t i = 0; i < w.quant_rule_count; ++i) {
        const rt_quant_rule& r = w.quant_rules[i];
        if (!r.module || !*r.module || !valid_quant(r.group_size, r.bits))
            fail(RT_INVALID_ARGUMENT, "weights.quant_rules[" + std::to_string(i) + "] invalid");
    }
    if (!(std::isfinite(w.norm_eps) && w.norm_eps > 0.0f)) fail(RT_INVALID_ARGUMENT, "weights.norm_eps");
    for (uint32_t flag : {w.attn_output_gate, w.attn_qk_norm, w.moe_norm_topk_prob, w.tie_embeddings})
        if (flag > 1) fail(RT_INVALID_ARGUMENT, "weights: a 0/1 flag is out of range");
    if (!m.weights_manifest) fail(RT_INVALID_ARGUMENT, "model.weights_manifest is required with real weights");
    bool attn = false, gd = false, moe = false;
    for (uint32_t i = 0; i < m.layer_count; ++i) {
        const rt_layer_desc& L = m.layers[i];
        const std::string at = "layer " + std::to_string(i) + ": ";
        if (L.kind == RT_LAYER_FULL_ATTENTION) {
            attn = true;
            if (L.kv_source >= 0) fail(RT_UNSUPPORTED, at + "KV sharing not in this slice");
            if (L.position_scheme != RT_POS_ROPE || L.rope_layout != RT_ROPE_HALF_SPLIT ||
                L.rope_split != L.rope_dims / 2 || L.rope_freq_dims != L.rope_dims)
                fail(RT_UNSUPPORTED, at + "only half-split RoPE with split = dims/2 = freq_dims/2 in this slice");
        } else if (L.kind == RT_LAYER_GATED_DELTA) {
            gd = true;
        } else {
            fail(RT_UNSUPPORTED, at + "layer kind not in this slice (full attention and gated delta only)");
        }
        if (L.mlp_kind != RT_MLP_MOE) fail(RT_UNSUPPORTED, at + "only MoE MLPs in this slice");
        moe = true;
    }
    if (moe && (w.moe_experts == 0 || w.moe_top_k == 0 || w.moe_top_k > w.moe_experts || w.moe_intermediate == 0))
        fail(RT_INVALID_ARGUMENT, "weights: MoE geometry");
    if (gd) {
        if (!w.gd_key_heads || !w.gd_value_heads || !w.gd_key_dim || !w.gd_value_dim || w.gd_conv_kernel < 2 ||
            w.gd_value_heads % w.gd_key_heads)
            fail(RT_INVALID_ARGUMENT, "weights: gated-delta geometry");
        const uint64_t floats = uint64_t(w.gd_value_heads) * w.gd_value_dim * w.gd_key_dim +
                                uint64_t(w.gd_conv_kernel - 1) *
                                    (2ull * w.gd_key_heads * w.gd_key_dim + uint64_t(w.gd_value_heads) * w.gd_value_dim);
        for (uint32_t i = 0; i < m.layer_count; ++i)
            if (m.layers[i].kind == RT_LAYER_GATED_DELTA && m.layers[i].state_bytes != floats * 4)
                fail(RT_INVALID_ARGUMENT, "layer " + std::to_string(i) + ": state_bytes disagrees with gated-delta geometry");
    }
    (void)attn;
}

namespace {

class MlxModelExecutor final : public Executor {
public:
    MlxModelExecutor(const rt_model_desc& m, const rt_weights_desc& w, uint32_t page_tokens) : cfg_(w) {
        validate_model(m);
        validate_weights(m, w);
        if (page_tokens == 0) fail(RT_INVALID_ARGUMENT, "page_tokens == 0");
        layers_.assign(m.layers, m.layers + m.layer_count);
        if (m.injection_count > 0 && m.injections) {
            injections_.assign(m.injections, m.injections + m.injection_count);
        }
        feature_levels_ = m.feature_levels;
        hidden_ = int(m.hidden_size);
        vocab_ = m.vocab_size;
        layout_ = kv_layout(m, page_tokens);
        snapshot_floats_ = m.recurrent_state_bytes / 4;
        uint64_t off = 0;
        for (const rt_layer_desc& L : layers_) {
            state_off_.push_back(off);
            off += L.state_bytes / 4;
        }
        prefix_ = w.prefix;
        for (uint32_t i = 0; i < w.quant_rule_count; ++i)
            quant_[w.quant_rules[i].module] = {int(w.quant_rules[i].group_size), int(w.quant_rules[i].bits)};
        cfg_.shards = nullptr;  // pointers are only valid during construction
        cfg_.quant_rules = nullptr;
        cfg_.prefix = nullptr;
        load(w);
        check_tensors();
        resolve_weights();
        t_.clear();
        if (cfg_.gd_key_dim > 0) {
            const double inv_d = 1.0 / std::sqrt(double(cfg_.gd_key_dim));
            gd_inv_scale_.emplace(mx::array(float(inv_d), mx::bfloat16));
            gd_q_scale_.emplace(mx::array(float(inv_d * inv_d), mx::bfloat16));
            gd_rms_eps_ = float(1e-6 * inv_d * inv_d);
        }
    }

    // Weights are the bulk of memory: hand MLX's buffer cache back on teardown
    // so a following engine (e.g. the G3 fresh-engine run) starts clean.
    ~MlxModelExecutor() override {
        w_.reset();
        t_.clear();
        try {
            mx::clear_cache();
        } catch (...) {
        }
    }

    uint32_t determinism_modes() const override { return RT_MODE_DETERMINISTIC | RT_MODE_FAST; }
    uint64_t page_floats() const override { return layout_.page_floats(); }
    uint64_t snapshot_floats() const override { return snapshot_floats_; }
    void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots, const EmbedPool& embeds,
                 ExecOutput& out) override;

private:
    struct QLinear {
        mx::array weight, scales, biases;
        int group, bits;
    };

    struct LayerWeights {
        mx::array input_norm, post_attn_norm;
        // Full attention
        std::optional<QLinear> q_proj, k_proj, v_proj, o_proj;
        std::optional<mx::array> q_norm, k_norm;
        // Gated delta
        std::optional<QLinear> in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
        std::optional<mx::array> conv1d_w, dt_bias, A_log, gd_norm;
        // MoE
        QLinear gate, switch_gate_proj, switch_up_proj, switch_down_proj;
        std::optional<QLinear> shared_gate_proj, shared_up_proj, shared_down_proj, shared_expert_gate;
    };

    struct ResolvedWeights {
        QLinear embed_tokens;
        std::optional<QLinear> lm_head;
        mx::array final_norm;
        std::vector<LayerWeights> layers;
    };

    // ---- loading --------------------------------------------------------
    void load(const rt_weights_desc& w) {
        const mx::Stream cpu = mx::default_stream(mx::Device(mx::Device::cpu));
        for (uint32_t i = 0; i < w.shard_count; ++i) {
            const std::string path = w.shards[i];
            mx::SafetensorsLoad loaded = [&] {
                try {
                    return mx::load_safetensors(path, cpu);
                } catch (const std::exception& e) {
                    fail(RT_INVALID_ARGUMENT, "weights: cannot load " + path + ": " + e.what());
                }
            }();
            for (auto& [name, arr] : loaded.first) {
                if (name.rfind(prefix_, 0) != 0) continue;            // other towers (e.g. vision)
                if (name.find("mtp.") != std::string::npos) continue;  // MTP head: not used here
                if (!t_.emplace(name, arr).second) fail(RT_INVALID_ARGUMENT, "weights: duplicate tensor " + name);
            }
        }
        // Raw HF layout is recognised by a conv1d weight whose last dim != 1;
        // then conv moves axis 2 to 1 and shifted norm families get +1.
        bool hf = false;
        for (const auto& [name, arr] : t_)
            if (ends_with(name, "conv1d.weight") && arr.shape(-1) != 1) hf = true;
        static const char* kShifted[] = {".input_layernorm.weight", ".post_attention_layernorm.weight",
                                         "model.norm.weight", ".q_norm.weight", ".k_norm.weight"};
        std::vector<mx::array> pending;
        for (auto& [name, arr] : t_) {
            if (hf && ends_with(name, "conv1d.weight") && arr.shape(-1) != 1) arr = mx::swapaxes(arr, 1, 2, cpu);
            const bool keep_f32 = ends_with(name, ".A_log") || ends_with(name, ".dt_bias");
            if (keep_f32) {
                if (arr.dtype() == mx::bfloat16 || arr.dtype() == mx::float16) arr = mx::astype(arr, mx::float32, cpu);
            } else {
                if (hf && arr.ndim() == 1) {
                    for (const char* sfx : kShifted) {
                        if (ends_with(name, sfx)) {
                            arr = mx::add(mx::astype(arr, mx::float32, cpu), mx::array(1.0f), cpu);
                            break;
                        }
                    }
                }
                if (arr.dtype() == mx::float32 || arr.dtype() == mx::float16) arr = mx::astype(arr, mx::bfloat16, cpu);
            }
            arr = mx::contiguous(arr, false, cpu);
            pending.push_back(arr);
            if (pending.size() >= 256) {
                mx::eval(pending);
                pending.clear();
            }
        }
        mx::eval(pending);
        weights_hf_layout_ = hf;
    }

    std::pair<int, int> quant(const std::string& module) const {
        auto it = quant_.find(module);
        return it == quant_.end() ? std::pair<int, int>{int(cfg_.quant_group_size), int(cfg_.quant_bits)} : it->second;
    }

    const mx::array& T(const std::string& name) const {
        auto it = t_.find(name);
        if (it == t_.end()) fail(RT_INTERNAL, "tensor vanished: " + name);
        return it->second;
    }

    QLinear take_qlinear(const std::string& module) const {
        auto [g, b] = quant(module);
        return QLinear{T(module + ".weight"), T(module + ".scales"), T(module + ".biases"), g, b};
    }

    void expect(const std::string& name, mx::Dtype dt, const mx::Shape& shape) const {
        auto it = t_.find(name);
        if (it == t_.end()) fail(RT_INVALID_ARGUMENT, "weights: missing tensor " + name);
        if (it->second.dtype() != dt || it->second.shape() != shape)
            fail(RT_INVALID_ARGUMENT, "weights: " + name + " has shape " + shape_str(it->second.shape()) +
                                          ", expected " + shape_str(shape));
    }

    // Affine-quantized linear: weight [.., out, in*bits/32] u32, scales/biases [.., out, in/group] bf16.
    void expect_qlinear(const std::string& module, int out, int in, int experts = 0) const {
        auto [g, b] = quant(module);
        if (in % g != 0 || (int64_t(in) * b) % 32 != 0)
            fail(RT_INVALID_ARGUMENT, "weights: " + module + " input dim " + std::to_string(in) + " not packable");
        mx::Shape lead = experts ? mx::Shape{experts} : mx::Shape{};
        auto with = [&](int a, int c) { mx::Shape s = lead; s.push_back(a); s.push_back(c); return s; };
        expect(module + ".weight", mx::uint32, with(out, int(int64_t(in) * b / 32)));
        expect(module + ".scales", mx::bfloat16, with(out, in / g));
        expect(module + ".biases", mx::bfloat16, with(out, in / g));
    }

    std::string layer(uint32_t i) const { return prefix_ + "model.layers." + std::to_string(i) + "."; }

    // Fail closed: every tensor the forward reads exists with the right shape.
    void check_tensors() const {
        const int H = hidden_;
        {
            const std::string e = prefix_ + "model.embed_tokens";
            expect_qlinear(e, int(vocab_), H);
        }
        expect(prefix_ + "model.norm.weight", mx::bfloat16, {H});
        if (!cfg_.tie_embeddings) expect_qlinear(prefix_ + "lm_head", int(vocab_), H);
        const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        const int E = int(cfg_.moe_experts), I = int(cfg_.moe_intermediate), S = int(cfg_.moe_shared_intermediate);
        for (uint32_t i = 0; i < layers_.size(); ++i) {
            const rt_layer_desc& L = layers_[i];
            const std::string p = layer(i);
            expect(p + "input_layernorm.weight", mx::bfloat16, {H});
            expect(p + "post_attention_layernorm.weight", mx::bfloat16, {H});
            if (L.kind == RT_LAYER_FULL_ATTENTION) {
                const int Hq = int(L.q_heads), Hkv = int(L.kv_heads), D = int(L.head_dim);
                expect_qlinear(p + "self_attn.q_proj", Hq * D * (cfg_.attn_output_gate ? 2 : 1), H);
                expect_qlinear(p + "self_attn.k_proj", Hkv * D, H);
                expect_qlinear(p + "self_attn.v_proj", Hkv * D, H);
                expect_qlinear(p + "self_attn.o_proj", H, Hq * D);
                if (cfg_.attn_qk_norm) {
                    expect(p + "self_attn.q_norm.weight", mx::bfloat16, {D});
                    expect(p + "self_attn.k_norm.weight", mx::bfloat16, {D});
                }
            } else {
                const int cd = 2 * Hk * Dk + Hv * Dv;
                expect_qlinear(p + "linear_attn.in_proj_qkv", cd, H);
                expect_qlinear(p + "linear_attn.in_proj_z", Hv * Dv, H);
                expect_qlinear(p + "linear_attn.in_proj_a", Hv, H);
                expect_qlinear(p + "linear_attn.in_proj_b", Hv, H);
                expect_qlinear(p + "linear_attn.out_proj", H, Hv * Dv);
                expect(p + "linear_attn.conv1d.weight", mx::bfloat16, {cd, K, 1});
                expect(p + "linear_attn.dt_bias", mx::float32, {Hv});
                expect(p + "linear_attn.A_log", mx::float32, {Hv});
                expect(p + "linear_attn.norm.weight", mx::bfloat16, {Dv});
            }
            expect_qlinear(p + "mlp.gate", E, H);
            expect_qlinear(p + "mlp.switch_mlp.gate_proj", I, H, E);
            expect_qlinear(p + "mlp.switch_mlp.up_proj", I, H, E);
            expect_qlinear(p + "mlp.switch_mlp.down_proj", H, I, E);
            if (S > 0) {
                expect_qlinear(p + "mlp.shared_expert.gate_proj", S, H);
                expect_qlinear(p + "mlp.shared_expert.up_proj", S, H);
                expect_qlinear(p + "mlp.shared_expert.down_proj", H, S);
                expect_qlinear(p + "mlp.shared_expert_gate", 1, H);
            }
        }
    }

    void resolve_weights() {
        std::vector<LayerWeights> lw;
        lw.reserve(layers_.size());
        for (uint32_t i = 0; i < layers_.size(); ++i) {
            const rt_layer_desc& L = layers_[i];
            const std::string p = layer(i);
            LayerWeights item{
                T(p + "input_layernorm.weight"),
                T(p + "post_attention_layernorm.weight"),
                std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                take_qlinear(p + "mlp.gate"),
                take_qlinear(p + "mlp.switch_mlp.gate_proj"),
                take_qlinear(p + "mlp.switch_mlp.up_proj"),
                take_qlinear(p + "mlp.switch_mlp.down_proj"),
                std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            };
            if (L.kind == RT_LAYER_FULL_ATTENTION) {
                item.q_proj.emplace(take_qlinear(p + "self_attn.q_proj"));
                item.k_proj.emplace(take_qlinear(p + "self_attn.k_proj"));
                item.v_proj.emplace(take_qlinear(p + "self_attn.v_proj"));
                item.o_proj.emplace(take_qlinear(p + "self_attn.o_proj"));
                if (cfg_.attn_qk_norm) {
                    item.q_norm.emplace(T(p + "self_attn.q_norm.weight"));
                    item.k_norm.emplace(T(p + "self_attn.k_norm.weight"));
                }
            } else {
                item.in_proj_qkv.emplace(take_qlinear(p + "linear_attn.in_proj_qkv"));
                item.in_proj_z.emplace(take_qlinear(p + "linear_attn.in_proj_z"));
                item.in_proj_a.emplace(take_qlinear(p + "linear_attn.in_proj_a"));
                item.in_proj_b.emplace(take_qlinear(p + "linear_attn.in_proj_b"));
                item.out_proj.emplace(take_qlinear(p + "linear_attn.out_proj"));
                item.conv1d_w.emplace(T(p + "linear_attn.conv1d.weight"));
                item.dt_bias.emplace(T(p + "linear_attn.dt_bias"));
                item.A_log.emplace(T(p + "linear_attn.A_log"));
                item.gd_norm.emplace(T(p + "linear_attn.norm.weight"));
            }
            if (cfg_.moe_shared_intermediate > 0) {
                item.shared_gate_proj.emplace(take_qlinear(p + "mlp.shared_expert.gate_proj"));
                item.shared_up_proj.emplace(take_qlinear(p + "mlp.shared_expert.up_proj"));
                item.shared_down_proj.emplace(take_qlinear(p + "mlp.shared_expert.down_proj"));
                item.shared_expert_gate.emplace(take_qlinear(p + "mlp.shared_expert_gate"));
            }
            lw.push_back(std::move(item));
        }
        std::optional<QLinear> lm_head;
        if (!cfg_.tie_embeddings) lm_head.emplace(take_qlinear(prefix_ + "lm_head"));
        w_ = std::make_unique<ResolvedWeights>(ResolvedWeights{
            take_qlinear(prefix_ + "model.embed_tokens"),
            std::move(lm_head),
            T(prefix_ + "model.norm.weight"),
            std::move(lw),
        });
    }

    // ---- forward building blocks (stream s_, native bfloat16) -------------
    mx::array linear(const mx::array& x, const QLinear& q) const {
        return mx::quantized_matmul(x, q.weight, q.scales, q.biases, true, q.group, q.bits, "affine", *s_);
    }

    mx::array rms(const mx::array& x, const mx::array& weight) const {
        return mx::fast::rms_norm(x, weight, cfg_.norm_eps, *s_);
    }

    mx::array silu(const mx::array& x) const { return c_silu_({x})[0]; }
    mx::array swiglu(const mx::array& gate, const mx::array& up) const { return c_swiglu_({gate, up})[0]; }
    mx::array sig_mul(const mx::array& x, const mx::array& gate) const { return c_sig_mul_({x, gate})[0]; }

    // x [1, L, H] bf16
    mx::array embed(const std::vector<uint32_t>& tokens) const {
        const QLinear& e = w_->embed_tokens;
        mx::array ids(tokens.begin(), mx::Shape{int(tokens.size())}, mx::uint32);
        auto rows = mx::take(e.weight, ids, 0, *s_);
        auto sc = mx::take(e.scales, ids, 0, *s_);
        auto bi = mx::take(e.biases, ids, 0, *s_);
        auto x = mx::dequantize(rows, sc, bi, e.group, e.bits, "affine", {}, mx::bfloat16, *s_);
        return mx::reshape(x, {1, int(tokens.size()), hidden_}, *s_);
    }

    // gather_qmm over experts; idx [..., k] selects rows of the stacked weights.
    // `lhs` (optional) are explicit lhs indices; passing them replaces the Arange + Broadcast nodes MLX adds to every
    // gather_qmm call when they are omitted.
    mx::array switch_linear(const mx::array& x, const mx::array& idx, const QLinear& q, bool sorted,
                            const std::optional<mx::array>& lhs = std::nullopt) const {
        return mx::gather_qmm(x, q.weight, q.scales, q.biases, lhs, idx, true, q.group, q.bits, "affine", {}, sorted,
                              *s_);
    }

    // Cached evaluated constants: zeros(shape) or iota over the last axis broadcast to `shape` (uint32).
    const mx::array& index_const(const mx::Shape& shape, bool iota) const {
        std::string key = iota ? "i" : "z";
        for (int d : shape) key += ":" + std::to_string(d);
        auto it = index_consts_.find(key);
        if (it == index_consts_.end()) {
            std::vector<uint32_t> v;
            size_t n = 1;
            for (int d : shape) n *= size_t(d);
            v.assign(n, 0);
            if (iota) {
                const size_t last = size_t(shape.back());
                for (size_t i = 0; i < n; ++i) v[i] = uint32_t(i % last);
            }
            mx::array a(v.data(), shape, mx::uint32);
            mx::eval(a);
            it = index_consts_.emplace(key, std::move(a)).first;
        }
        return it->second;
    }
    mutable std::unordered_map<std::string, mx::array> index_consts_;

    // L == 1 MoE + SwitchGLU on x [1, 1, H] with no flatten/expand/squeeze view nodes (value-identical to the general
    // path below: same kernels, same operand order, same reduction axis).
    mx::array moe_decode(const mx::array& x, const LayerWeights& lw, const mx::array* resid = nullptr) const {
        const int H = hidden_, E = int(cfg_.moe_experts), k = int(cfg_.moe_top_k);
        auto gates = mx::softmax(linear(x, lw.gate), -1, true, *s_);                         // [1,1,E]
        auto inds = mx::slice(mx::argpartition(gates, E - k, -1, *s_), {0, 0, E - k}, {1, 1, E}, *s_);  // [1,1,k]
        auto scores = mx::take_along_axis(gates, inds, -1, *s_);                              // [1,1,k]
        if (cfg_.moe_norm_topk_prob) scores = c_div_({scores, mx::sum(scores, -1, true, *s_)})[0];
        const std::optional<mx::array> lhs_x = index_const(inds.shape(), false);
        const std::optional<mx::array> lhs_a = index_const(inds.shape(), true);
        auto up = switch_linear(x, inds, lw.switch_up_proj, false, lhs_x);                    // [1,1,k,1,I]
        auto gate = switch_linear(x, inds, lw.switch_gate_proj, false, lhs_x);
        auto y = switch_linear(swiglu(gate, up), inds, lw.switch_down_proj, false, lhs_a);    // [1,1,k,1,H]
        y = c_moe_comb_({y, scores})[0];
        y = mx::sum(y, std::vector<int>{2, 3}, false, *s_);                                   // [1,1,H]
        if (lw.shared_gate_proj) {
            auto sh = linear(swiglu(linear(x, *lw.shared_gate_proj), linear(x, *lw.shared_up_proj)),
                             *lw.shared_down_proj);
            auto g = linear(x, *lw.shared_expert_gate);
            // residual + (routed + sigmoid(g) * shared) as one fused elementwise op; every intermediate stays in
            // bf16 exactly as in the three separate ops (sig_mul, add, residual add).
            if (resid) return c_moe_tail_({sh, g, y, *resid})[0];
            return mx::add(y, sig_mul(sh, g), *s_);
        }
        (void)H;
        return resid ? mx::add(*resid, y, *s_) : y;
    }

    // Model-agnostic MoE + SwitchGLU (sort when >= 64 selections). x [1, L, H].
    mx::array moe(const mx::array& x, const LayerWeights& lw) const {
        if (x.shape(1) == 1 && !std::getenv("RT_MOE_GENERAL")) return moe_decode(x, lw);
        const int L = x.shape(1), H = hidden_, E = int(cfg_.moe_experts), k = int(cfg_.moe_top_k);
        auto flat = mx::reshape(x, {L, H}, *s_);
        auto gates = mx::softmax(linear(flat, lw.gate), -1, true, *s_);
        auto inds = mx::slice(mx::argpartition(gates, E - k, -1, *s_), {0, E - k}, {L, E}, *s_);
        auto scores = mx::take_along_axis(gates, inds, -1, *s_);
        if (cfg_.moe_norm_topk_prob) scores = mx::divide(scores, mx::sum(scores, -1, true, *s_), *s_);

        auto xe = mx::expand_dims(flat, {-2, -3}, *s_);  // [L, 1, 1, H]
        const bool sort = L * k >= 64;
        mx::array idx = inds;
        std::optional<mx::array> inv;
        if (sort) {
            auto f = mx::reshape(inds, {L * k}, *s_);
            auto order = mx::argsort(f, 0, *s_);
            inv = mx::argsort(order, 0, *s_);
            xe = mx::take(mx::reshape(xe, {L, 1, H}, *s_), mx::floor_divide(order, mx::array(uint32_t(k)), *s_), 0, *s_);
            idx = mx::take(f, order, 0, *s_);
        }
        auto up = switch_linear(xe, idx, lw.switch_up_proj, sort);
        auto gate = switch_linear(xe, idx, lw.switch_gate_proj, sort);
        auto y = switch_linear(swiglu(gate, up), idx, lw.switch_down_proj, sort);
        if (sort) y = mx::reshape(mx::take(y, *inv, 0, *s_), {L, k, 1, H}, *s_);
        y = mx::squeeze(y, -2, *s_);                                                            // [L, k, H]
        y = mx::sum(mx::multiply(y, mx::expand_dims(scores, -1, *s_), *s_), -2, false, *s_);    // [L, H]
        if (lw.shared_gate_proj) {
            auto sh = linear(swiglu(linear(flat, *lw.shared_gate_proj), linear(flat, *lw.shared_up_proj)),
                             *lw.shared_down_proj);
            sh = sig_mul(sh, linear(flat, *lw.shared_expert_gate));
            y = mx::add(y, sh, *s_);
        }
        return mx::reshape(y, {1, L, H}, *s_);
    }

    struct FoscarSlot {
        mx::array q_words;  // [num_pages, 2, P, Hkv, D/8] uint32
        mx::array sz;       // [num_pages, 2, P, Hkv, 2] bfloat16 (scale, zero)
    };

    // Full attention. x [1, L, H]; past_k/past_v [1, Hkv, C, D], paged Metal, or FOSCAR Split-K qdot.
    mx::array attention(const mx::array& x, uint32_t li, uint32_t ctx, const std::optional<mx::array>& past_k,
                        const std::optional<mx::array>& past_v, const mx::array* kv_pool,
                        const FoscarSlot* foscar_slot, const mx::array* block_table_u32, uint64_t kv_base,
                        mx::array& new_k, mx::array& new_v) const {
        const rt_layer_desc& Ld = layers_[li];
        const LayerWeights& lw = w_->layers[li];
        const int L = x.shape(1), Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
        auto qp = linear(x, *lw.q_proj);
        mx::array q = qp, gate = qp;
        if (cfg_.attn_output_gate) {
            auto parts = mx::split(mx::reshape(qp, {1, L, Hq, 2 * D}, *s_), 2, -1, *s_);
            q = parts[0];
            gate = mx::reshape(parts[1], {1, L, Hq * D}, *s_);
        } else {
            q = mx::reshape(qp, {1, L, Hq, D}, *s_);
        }
        auto k = mx::reshape(linear(x, *lw.k_proj), {1, L, Hkv, D}, *s_);
        auto v = mx::reshape(linear(x, *lw.v_proj), {1, L, Hkv, D}, *s_);
        if (cfg_.attn_qk_norm) {
            q = rms(q, *lw.q_norm);
            k = rms(k, *lw.k_norm);
        }
        // Paged single-token decode: with L == 1 the head-major view [Hq, 1, D] is a plain reshape of [1, 1, Hq, D]
        // (same element order as transpose + reshape), so q goes to rope and the paged kernel without extra views.
        const bool paged_dec = (L == 1) && !(foscar_slot && block_table_u32) && kv_pool && block_table_u32;
        q = paged_dec ? mx::reshape(q, {Hq, 1, D}, *s_) : mx::transpose(q, {0, 2, 1, 3}, *s_);
        k = mx::transpose(k, {0, 2, 1, 3}, *s_);
        v = mx::transpose(v, {0, 2, 1, 3}, *s_);
        q = mx::fast::rope(q, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, int(ctx), std::nullopt, *s_);
        k = mx::fast::rope(k, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, int(ctx), std::nullopt, *s_);
        new_k = k;
        new_v = v;
        mx::array y = q;
        if (foscar_slot && block_table_u32) {
            constexpr uint32_t kSplitSz = 64;
            const uint32_t num_splits = (ctx + 1 + kSplitSz - 1) / kSplitSz;
            const uint32_t meta_vals[6] = {ctx, layout_.page_tokens, uint32_t(Hq), uint32_t(Hkv), kSplitSz, num_splits};
            const float fparams_vals[2] = {Ld.attn_scale, ffd_delta_};
            mx::array meta(meta_vals, mx::Shape{6}, mx::uint32);
            mx::array fparams(fparams_vals, mx::Shape{2}, mx::float32);
            auto parts = c_foscar_qdot_splitk_(
                {mx::reshape(q, {Hq, D}, *s_), mx::reshape(k, {Hkv, D}, *s_), mx::reshape(v, {Hkv, D}, *s_),
                 foscar_slot->q_words, foscar_slot->sz, *block_table_u32, meta, fparams},
                {mx::Shape{Hq, int(num_splits)}, mx::Shape{Hq, int(num_splits)}, mx::Shape{Hq, int(num_splits), D}},
                {mx::float32, mx::float32, mx::float32},
                {Hq * D, int(num_splits), 1}, {D, 1, 1}, {}, std::nullopt, false, *s_);
            mx::array r_meta(&num_splits, mx::Shape{1}, mx::uint32);
            auto out_2d = c_foscar_reduce_(
                {parts[0], parts[1], parts[2], r_meta},
                {mx::Shape{Hq, D}}, {mx::bfloat16},
                {Hq * D, 1, 1}, {D, 1, 1}, {}, std::nullopt, false, *s_)[0];
            y = mx::reshape(out_2d, {1, 1, Hq * D}, *s_);
        } else if (kv_pool && block_table_u32) {
            // S1 (docs/RT_S1_PAGED_DECODE_DESIGN.md): MLX's vector SDPA kernels reading the
            // paged pool through the block table; bitwise equal to the gather path (U-BIT).
            // S1V (design section 7, amendment A2): shapes MLX does not route to its vector kernels
            // run as causal row groups through the same paged kernel.
            const auto sel = rt::paged_sdpa_select(arch_, int(ctx) + L, Hq, Hkv, L, D);
            const rt::PagedKvView view{kv_pool, block_table_u32, ctx, layout_.page_tokens,
                                       uint32_t(layout_.page_floats()), uint32_t(kv_base)};
            auto qr = paged_dec ? q : mx::reshape(q, {Hq, L, D}, *s_);
            auto kr = mx::reshape(k, {Hkv, L, D}, *s_);
            auto vr = mx::reshape(v, {Hkv, L, D}, *s_);
            auto o = sel.kind != rt::PagedSdpaSelect::kUnsupported
                         ? rt::paged_sdpa(qr, kr, vr, view, Ld.attn_scale, sel, *s_)
                         : rt::paged_sdpa_grouped(qr, kr, vr, view, Ld.attn_scale, arch_, *s_);
            y = paged_dec ? mx::reshape(o, {1, 1, Hq * D}, *s_)
                          : mx::reshape(mx::transpose(mx::reshape(o, {1, Hq, L, D}, *s_), {0, 2, 1, 3}, *s_), {1, L, Hq * D}, *s_);
        } else {
            auto keys = past_k ? mx::concatenate({*past_k, k}, 2, *s_) : k;
            auto vals = past_v ? mx::concatenate({*past_v, v}, 2, *s_) : v;
#if defined(MLX_VERSION_NUMERIC) && MLX_VERSION_NUMERIC >= 32005
            y = mx::fast::scaled_dot_product_attention(q, keys, vals, Ld.attn_scale, -1, L > 1 ? "causal" : "",
                                                        std::nullopt, std::nullopt, false, *s_);
#else
            y = mx::fast::scaled_dot_product_attention(q, keys, vals, Ld.attn_scale, L > 1 ? "causal" : "",
                                                        std::nullopt, std::nullopt, false, *s_);
#endif
            y = mx::reshape(mx::transpose(y, {0, 2, 1, 3}, *s_), {1, L, Hq * D}, *s_);
        }
        if (cfg_.attn_output_gate) y = sig_mul(y, gate);
        return linear(y, *lw.o_proj);
    }

    struct GdnReplay {
        mx::array conv_in, state_in, q, k, v, g, beta;
    };

    // Gated Delta Net. conv [1, K-1, cd], state [1, Hv, Dv, Dk] in; updated out.
    mx::array gated_delta(const mx::array& x, uint32_t li, mx::array& conv, mx::array& state,
                          GdnReplay* replay = nullptr) const {
        const LayerWeights& lw = w_->layers[li];
        const int L = x.shape(1), Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads),
                  Dk = int(cfg_.gd_key_dim), Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        const int kd = Hk * Dk, cd = 2 * kd + Hv * Dv;
        auto qkv = linear(x, *lw.in_proj_qkv);
        auto z = linear(x, *lw.in_proj_z);  // [1, L, Hv*Dv]; the gated norm output is reshaped to match (one view node)
        auto b = linear(x, *lw.in_proj_b);
        auto a = linear(x, *lw.in_proj_a);
        auto conv_in = mx::concatenate({conv, qkv}, 1, *s_);
        conv = mx::slice(conv_in, {0, L, 0}, {1, L + K - 1, cd}, *s_);
        auto conv_out = silu(mx::conv1d(conv_in, *lw.conv1d_w, 1, 0, 1, cd, *s_));
        auto parts = mx::split(conv_out, mx::Shape{kd, 2 * kd}, -1, *s_);
        auto q = mx::reshape(parts[0], {1, L, Hk, Dk}, *s_);
        auto k = mx::reshape(parts[1], {1, L, Hk, Dk}, *s_);
        auto v = mx::reshape(parts[2], {1, L, Hv, Dv}, *s_);
        q = c_scale_({mx::fast::rms_norm(q, std::nullopt, gd_rms_eps_, *s_), *gd_q_scale_})[0];
        k = c_scale_({mx::fast::rms_norm(k, std::nullopt, gd_rms_eps_, *s_), *gd_inv_scale_})[0];
        auto gb = c_gd_gates_({a, b, *lw.dt_bias, *lw.A_log});
        if (replay) *replay = GdnReplay{conv_in, state, q, k, v, gb[0], gb[1]};
        auto res = mx::fast::gated_delta_update(q, k, v, gb[0], gb[1], state, std::nullopt, *s_);
        state = res[1];
        auto o = swiglu(z, mx::reshape(rms(res[0], *lw.gd_norm), {1, L, Hv * Dv}, *s_));
        return linear(o, *lw.out_proj);
    }

    // ---- one sequence ----------------------------------------------------
    void run_seq(const OwnedPlan& plan, size_t i, PagePool& pages, SnapshotStore& snapshots,
                 const EmbedPool& embeds, SeqOutput& so) const {
        const rt_seq_plan& s = plan.seqs[i];
        const uint32_t b0 = plan.cu_seqlens[i], e0 = plan.cu_seqlens[i + 1];
        if (e0 < b0 || e0 > plan.tokens.size() || e0 - b0 != s.query_len || s.query_len == 0)
            fail(RT_INVALID_ARGUMENT, "execute: token range disagrees with query_len");
        const uint32_t D_draft = s.draft_count, Q_len = s.query_len;
        if (uint64_t(s.draft_offset) + D_draft > plan.draft_tokens.size())
            fail(RT_INVALID_ARGUMENT, "execute: draft_tokens range out of bounds");
        std::vector<uint32_t> tokens(plan.tokens.begin() + b0, plan.tokens.begin() + e0);
        if (D_draft > 0) {
            tokens.insert(tokens.end(), plan.draft_tokens.begin() + s.draft_offset,
                          plan.draft_tokens.begin() + s.draft_offset + D_draft);
        }
        const uint32_t ctx = s.context_len, L = uint32_t(tokens.size()), P = layout_.page_tokens;
        if (uint64_t(s.block_offset) + s.block_count > plan.block_table.size() ||
            uint64_t(s.block_count) * P < uint64_t(ctx) + L)
            fail(RT_INVALID_ARGUMENT, "execute: block table too short");
        const rt_page_ref* blocks = plan.block_table.data() + s.block_offset;
        const bool recurrent = snapshot_floats_ > 0;
        const bool has_snap_in = (recurrent && s.snapshot_in.generation);

        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto t_start = clk::now();
        timespec cpu0{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu0);
        double gather_ms = 0.0, state_ms = 0.0;
        uint32_t attn_paged = 0, attn_gather = 0, attn_foscar = 0, attn_paged_verify = 0;  // per-step attention mode counts
        uint64_t bytes_in = 0, bytes_out = 0;

        if (kv_mode_foscar_qdot_ && foscar_kv_.size() != layout_.slots.size()) {
            foscar_kv_.clear();
            foscar_kv_.reserve(layout_.slots.size());
            const int np = int(pages.page_count());
            for (uint32_t li = 0; li < layers_.size(); ++li) {
                if (layers_[li].kind != RT_LAYER_FULL_ATTENTION) continue;
                const int Hkv = int(layers_[li].kv_heads), D = int(layers_[li].head_dim);
                const uint32_t slot = uint32_t(layout_.layer_slot[li]);
                if (slot >= foscar_kv_.size()) foscar_kv_.resize(slot + 1, FoscarSlot{zero_f32_, zero_f32_});
                foscar_kv_[slot] = FoscarSlot{
                    mx::zeros({np, 2, int(P), Hkv, D / 8}, mx::uint32, *s_),
                    mx::zeros({np, 2, int(P), Hkv, 2}, mx::bfloat16, *s_),
                };
            }
            foscar_ready_ = (ctx == 0);
        }
        const bool can_foscar_decode = (L == 1 && ctx > 0 && kv_mode_foscar_qdot_ && foscar_ready_);
        const bool can_paged_decode = (ctx > 0 && pages.is_bf16() && use_paged_metal_);
        std::optional<mx::array> idx_arr;
        std::optional<mx::array> block_table_u32;
        if (ctx > 0) {
            const uint32_t num_blocks = (ctx + P - 1) / P;
            if (can_foscar_decode || can_paged_decode) {
                std::vector<uint32_t> b_idx(num_blocks);
                for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = blocks[b].index;
                block_table_u32.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::uint32);
            } else {
                std::vector<int32_t> b_idx(num_blocks);
                for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = int32_t(blocks[b].index);
                idx_arr.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::int32);
            }
        }

        struct KvOut { uint32_t layer; mx::array k, v; };
        struct StOut { uint32_t layer; mx::array conv, state; std::optional<GdnReplay> replay; };
        std::vector<KvOut> kv_out;
        std::vector<StOut> st_out;

        mx::array x = embed(tokens);
        if (s.embed_count > 0) {
            const mx::array& epool = embeds.device_array();
            for (uint32_t e = 0; e < s.embed_count; ++e) {
                const rt_embed_span& sp = plan.embed_spans[s.embed_offset + e];
                const int off = int(uint64_t(sp.embed_row) * uint64_t(hidden_));
                const int len = int(uint64_t(sp.rows) * uint64_t(hidden_));
                mx::array span_arr = mx::astype(
                    mx::slice(epool, {int(sp.embed.index), off}, {int(sp.embed.index) + 1, off + len}, *s_),
                    mx::bfloat16, *s_);
                span_arr = mx::reshape(span_arr, {1, int(sp.rows), hidden_}, *s_);
                x = mx::slice_update(x, span_arr, {0, int(sp.query_offset), 0},
                                     {1, int(sp.query_offset + sp.rows), hidden_}, *s_);
            }
        }
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            const rt_layer_desc& Ld = layers_[li];
            const LayerWeights& lw = w_->layers[li];
            auto h = rms(x, lw.input_norm);
            mx::array r = h;
            if (Ld.kind == RT_LAYER_FULL_ATTENTION) {
                const uint32_t slot = uint32_t(layout_.layer_slot[li]);
                const KvSlot& kv_s = layout_.slots[slot];
                const int Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
                const bool foscar_layer = (can_foscar_decode && D <= 256 && (D % 8) == 0);
                const bool s1_layer =
                    (!foscar_layer && can_paged_decode &&
                     rt::paged_sdpa_select(arch_, int(ctx + L), int(Ld.q_heads), Hkv, int(L), D).kind !=
                         rt::PagedSdpaSelect::kUnsupported);
                const bool s1v_layer = (!foscar_layer && !s1_layer && can_paged_decode && use_paged_verify_ &&
                                        L >= 5 && L <= 16 &&
                                        rt::paged_sdpa_group_rows(int(Ld.q_heads), Hkv) > 0);
                const bool paged_layer = s1_layer || s1v_layer;
                std::optional<mx::array> pk, pv;
                if (ctx > 0 && !foscar_layer && !paged_layer) {
                    const auto tg = clk::now();
                    const mx::array& pool = pages.device_array();
                    const uint32_t num_blocks = (ctx + P - 1) / P;
                    if (!idx_arr) {
                        std::vector<int32_t> b_idx(num_blocks);
                        for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = int32_t(blocks[b].index);
                        idx_arr.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::int32);
                    }
                    mx::array slot_slice = mx::slice(pool, {0, int(kv_s.base)},
                                                     {int(pages.page_count()), int(kv_s.base + 2ull * P * Hkv * D)}, *s_);
                    slot_slice = mx::reshape(slot_slice, {int(pages.page_count()), 2, int(P), Hkv, D}, *s_);
                    mx::array gathered = mx::take(slot_slice, *idx_arr, 0, *s_);
                    gathered = mx::transpose(gathered, {1, 3, 0, 2, 4}, *s_);
                    if (!pages.is_bf16()) gathered = mx::astype(gathered, mx::bfloat16, *s_);
                    gathered = mx::reshape(gathered, {2, Hkv, int(num_blocks * P), D}, *s_);
                    pk.emplace(mx::slice(gathered, {0, 0, 0, 0}, {1, Hkv, int(ctx), D}, *s_));
                    pv.emplace(mx::slice(gathered, {1, 0, 0, 0}, {2, Hkv, int(ctx), D}, *s_));
                    gather_ms += ms(tg, clk::now());
                }
                if (foscar_layer) ++attn_foscar;
                else if (s1v_layer) ++attn_paged_verify;
                else if (paged_layer) ++attn_paged;
                else ++attn_gather;
                mx::array nk = h, nv = h;
                r = attention(h, li, ctx, pk, pv, paged_layer ? &pages.device_array() : nullptr,
                              foscar_layer ? &foscar_kv_[slot] : nullptr,
                              (foscar_layer || paged_layer) ? &(*block_table_u32) : nullptr, kv_s.base, nk, nv);
                kv_out.push_back({li, nk, nv});
            } else {
                const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                          Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
                const int cd = 2 * Hk * Dk + Hv * Dv;
                const uint64_t st_n = uint64_t(Hv) * Dv * Dk;
                const uint64_t cv_n = uint64_t(K - 1) * cd;
                const auto ts = clk::now();
                const mx::array& snap_pool = snapshots.device_array();
                mx::array state = has_snap_in
                    ? mx::reshape(mx::slice(snap_pool, {int(s.snapshot_in.index), int(state_off_[li])},
                                            {int(s.snapshot_in.index) + 1, int(state_off_[li] + st_n)}, *s_),
                                  {1, Hv, Dv, Dk}, *s_)
                    : mx::zeros({1, Hv, Dv, Dk}, mx::bfloat16, *s_);
                if (has_snap_in && !snapshots.is_bf16()) state = mx::astype(state, mx::bfloat16, *s_);
                mx::array conv = has_snap_in
                    ? mx::reshape(mx::slice(snap_pool, {int(s.snapshot_in.index), int(state_off_[li] + st_n)},
                                            {int(s.snapshot_in.index) + 1, int(state_off_[li] + st_n + cv_n)}, *s_),
                                  {1, K - 1, cd}, *s_)
                    : mx::zeros({1, K - 1, cd}, mx::bfloat16, *s_);
                if (has_snap_in && !snapshots.is_bf16()) conv = mx::astype(conv, mx::bfloat16, *s_);
                state_ms += ms(ts, clk::now());
                std::optional<GdnReplay> rep;
                if (D_draft > 0) rep.emplace(GdnReplay{conv, state, h, h, h, h, h});
                r = gated_delta(h, li, conv, state, rep ? &(*rep) : nullptr);
                st_out.push_back({li, conv, state, std::move(rep)});
            }
            x = mx::add(x, r, *s_);
            if (L == 1 && !std::getenv("RT_MOE_GENERAL")) x = moe_decode(rms(x, lw.post_attn_norm), lw, &x);
            else x = mx::add(x, moe(rms(x, lw.post_attn_norm), lw), *s_);
        }
        const int verify_rows = int(1 + D_draft);
        auto last = mx::slice(rms(x, w_->final_norm), {0, int(Q_len) - 1, 0}, {1, int(L), hidden_}, *s_);
        mx::array logits = linear(last, w_->lm_head ? *w_->lm_head : w_->embed_tokens);
        const bool gpu_greedy = (!s.emit_logits && s.sample.kind == RT_SAMPLE_GREEDY);
        mx::array flat_logits = mx::reshape(logits, {verify_rows, int(vocab_)}, *s_);
        mx::array head_out = gpu_greedy
            ? mx::argmax(flat_logits, -1, false, *s_)
            : mx::contiguous(mx::astype(flat_logits, mx::float32, *s_), false, *s_);

        std::vector<mx::array> outs{head_out};
        for (auto& o : kv_out) { outs.push_back(o.k); outs.push_back(o.v); }
        for (auto& o : st_out) {
            outs.push_back(o.conv);
            outs.push_back(o.state);
        }
        const auto t_built = clk::now();
        timespec cnt0{}, cnt1{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cnt0);
        std::unordered_map<std::string, size_t> node_hist;
        const bool want_hist = profile_ && std::getenv("RT_MLX_PROFILE_NODES") != nullptr;
        const size_t graph_nodes = profile_ ? rt_count_graph_nodes(outs, want_hist ? &node_hist : nullptr) : 0;
        if (want_hist) {
            std::vector<std::pair<size_t, std::string>> v;
            for (auto& [k2, c] : node_hist) v.emplace_back(c, k2);
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "RT_NODES ctx=%u L=%u total=%zu", ctx, L, graph_nodes);
            for (auto& [c, k2] : v) std::fprintf(stderr, " %s=%zu", k2.c_str(), c);
            std::fprintf(stderr, "\n");
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cnt1);
        const double count_cpu_ms = (cnt1.tv_sec - cnt0.tv_sec) * 1e3 + (cnt1.tv_nsec - cnt0.tv_nsec) / 1e6;
        mx::eval(outs);
        mx::synchronize(*s_);
        const auto t_evaled = clk::now();
        timespec cpu1{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu1);
        const double host_cpu_ms = (cpu1.tv_sec - cpu0.tv_sec) * 1e3 + (cpu1.tv_nsec - cpu0.tv_nsec) / 1e6 - count_cpu_ms;

        uint32_t accepted = 0;
        if (D_draft == 0) {
            if (gpu_greedy) {
                const uint32_t tok = head_out.item<uint32_t>();
                bytes_out += sizeof(uint32_t);
                so.tokens.assign(1, tok);
            } else {
                std::vector<float> lg(head_out.data<float>(), head_out.data<float>() + vocab_);
                bytes_out += 4ull * vocab_;
                so.tokens.assign(1, sample_token(lg, s.sample, s.seq_id, ctx + Q_len - 1));
                if (s.emit_logits) so.logits = std::move(lg);
            }
        } else {
            so.tokens.clear();
            if (gpu_greedy) {
                const uint32_t* preds = head_out.data<uint32_t>();
                bytes_out += sizeof(uint32_t) * uint64_t(verify_rows);
                for (uint32_t j = 0; j < uint32_t(verify_rows); ++j) {
                    const uint32_t tok = preds[j];
                    so.tokens.push_back(tok);
                    if (j < D_draft && tok == plan.draft_tokens[s.draft_offset + j]) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
            } else {
                const float* all_lg = head_out.data<float>();
                bytes_out += 4ull * vocab_ * uint64_t(verify_rows);
                for (uint32_t j = 0; j < uint32_t(verify_rows); ++j) {
                    std::vector<float> row_lg(all_lg + uint64_t(j) * vocab_, all_lg + uint64_t(j + 1) * vocab_);
                    const uint32_t tok = sample_token(row_lg, s.sample, s.seq_id, ctx + Q_len - 1 + j);
                    so.tokens.push_back(tok);
                    if (j < D_draft && tok == plan.draft_tokens[s.draft_offset + j]) {
                        ++accepted;
                    } else {
                        if (s.emit_logits) so.logits = std::move(row_lg);
                        break;
                    }
                }
            }
        }
        so.accepted_drafts = accepted;
        const uint32_t commit_len = Q_len + accepted;

        // Write accepted K/V and recurrent state in-place (refcount == 1 after forward eval).
        // C1: write committed K/V rows straight into the persistent PagePool rows on the host (the pool array is never
        // taken, re-formed or re-evaluated). Addressing is per base page P0: one block-table entry, slot = t % P; no
        // contiguity between entries is assumed. Falls back to the graph writeback when a source needs rounding or in
        // FOSCAR int4 mode.
        unsigned host_wb_flags = 0;
        bool host_wb_kv = !kv_out.empty() && !kv_mode_foscar_qdot_ && std::getenv("RT_HOST_WRITEBACK_OFF") == nullptr;
        for (const KvOut& o : kv_out) host_wb_kv = host_wb_kv && o.k.dtype() == mx::bfloat16 && o.v.dtype() == mx::bfloat16;
        if (host_wb_kv) {
            host_wb_flags |= 1u;
            const bool bf16 = pages.is_bf16();
            const uint32_t first_b = ctx / P, last_b = (ctx + commit_len - 1) / P;
            if (last_b >= s.block_count)
                fail(RT_INVALID_ARGUMENT, "execute: committed K/V would exceed the sequence's pages");
            for (uint32_t b = first_b; b <= last_b; ++b) (void)pages.host_row(blocks[b].index);  // validate (workers must not throw)
            rt_parallel_for(kv_out.size(), [&](size_t oi) {
                const KvOut& o = kv_out[oi];
                const rt_layer_desc& Ld = layers_[o.layer];
                const KvSlot& kv_s = layout_.slots[uint32_t(layout_.layer_slot[o.layer])];
                const uint32_t Hkv = Ld.kv_heads, D = Ld.head_dim;
                for (uint32_t b = first_b; b <= last_b; ++b) {
                    const uint32_t t0 = std::max(ctx, b * P);
                    const uint32_t t1 = std::min(ctx + commit_len, (b + 1) * P);
                    const uint32_t count = t1 - t0;
                    const uint32_t local_start = t0 - ctx;
                    const uint32_t slot_start = t0 % P;
                    void* row = pages.host_row(blocks[b].index);
                    const uint64_t k_off = kv_s.base + uint64_t(slot_start) * Hkv * D;
                    const uint64_t v_off = kv_s.base + uint64_t(P + slot_start) * Hkv * D;
                    if (bf16) {
                        uint16_t* r = static_cast<uint16_t*>(row);
                        rt_scatter_kv_rows(o.k, Hkv, D, local_start, count, r + k_off);
                        rt_scatter_kv_rows(o.v, Hkv, D, local_start, count, r + v_off);
                    } else {
                        float* r = static_cast<float*>(row);
                        rt_scatter_kv_rows(o.k, Hkv, D, local_start, count, r + k_off);
                        rt_scatter_kv_rows(o.v, Hkv, D, local_start, count, r + v_off);
                    }
                }
            });
        } else if (!kv_out.empty()) {
            mx::array pool = pages.take_device_array();
            const bool bf16 = pages.is_bf16();
            for (const KvOut& o : kv_out) {
                const rt_layer_desc& Ld = layers_[o.layer];
                const KvSlot& kv_s = layout_.slots[uint32_t(layout_.layer_slot[o.layer])];
                const uint32_t Hkv = Ld.kv_heads, D = Ld.head_dim;
                const uint32_t first_b = ctx / P, last_b = (ctx + commit_len - 1) / P;
                if (last_b >= s.block_count)
                    fail(RT_INVALID_ARGUMENT, "execute: committed K/V would exceed the sequence's pages");
                for (uint32_t b = first_b; b <= last_b; ++b) {
                    const uint32_t t0 = std::max(ctx, b * P);
                    const uint32_t t1 = std::min(ctx + commit_len, (b + 1) * P);
                    const uint32_t count = t1 - t0;
                    const uint32_t local_start = t0 - ctx;
                    const uint32_t slot_start = t0 % P;
                    const int p_idx = int(blocks[b].index);
                    mx::array kc_3d = mx::transpose(
                        mx::slice(o.k, {0, 0, int(local_start), 0}, {1, int(Hkv), int(local_start + count), int(D)}, *s_),
                        {0, 2, 1, 3}, *s_);
                    mx::array vc_3d = mx::transpose(
                        mx::slice(o.v, {0, 0, int(local_start), 0}, {1, int(Hkv), int(local_start + count), int(D)}, *s_),
                        {0, 2, 1, 3}, *s_);
                    if (kv_mode_foscar_qdot_ && D <= 256 && (D % 8) == 0 && !foscar_kv_.empty()) {
                        const uint32_t slot = uint32_t(layout_.layer_slot[o.layer]);
                        auto k_pack = c_kv_pack_int4_(
                            {mx::reshape(kc_3d, {int(count), int(Hkv), int(D)}, *s_)},
                            {mx::Shape{int(count), int(Hkv), int(D / 8)}, mx::Shape{int(count), int(Hkv), 2}},
                            {mx::uint32, mx::bfloat16},
                            {int(Hkv * D), int(count), 1}, {int(D), 1, 1}, {}, std::nullopt, false, *s_);
                        auto v_pack = c_kv_pack_int4_(
                            {mx::reshape(vc_3d, {int(count), int(Hkv), int(D)}, *s_)},
                            {mx::Shape{int(count), int(Hkv), int(D / 8)}, mx::Shape{int(count), int(Hkv), 2}},
                            {mx::uint32, mx::bfloat16},
                            {int(Hkv * D), int(count), 1}, {int(D), 1, 1}, {}, std::nullopt, false, *s_);
                        auto kq = mx::reshape(k_pack[0], {1, 1, int(count), int(Hkv), int(D / 8)}, *s_);
                        auto vq = mx::reshape(v_pack[0], {1, 1, int(count), int(Hkv), int(D / 8)}, *s_);
                        auto ks = mx::reshape(k_pack[1], {1, 1, int(count), int(Hkv), 2}, *s_);
                        auto vs = mx::reshape(v_pack[1], {1, 1, int(count), int(Hkv), 2}, *s_);
                        foscar_kv_[slot].q_words = mx::slice_update(
                            foscar_kv_[slot].q_words, kq, {p_idx, 0, int(slot_start), 0, 0},
                            {p_idx + 1, 1, int(slot_start + count), int(Hkv), int(D / 8)}, *s_);
                        foscar_kv_[slot].q_words = mx::slice_update(
                            foscar_kv_[slot].q_words, vq, {p_idx, 1, int(slot_start), 0, 0},
                            {p_idx + 1, 2, int(slot_start + count), int(Hkv), int(D / 8)}, *s_);
                        foscar_kv_[slot].sz = mx::slice_update(
                            foscar_kv_[slot].sz, ks, {p_idx, 0, int(slot_start), 0, 0},
                            {p_idx + 1, 1, int(slot_start + count), int(Hkv), 2}, *s_);
                        foscar_kv_[slot].sz = mx::slice_update(
                            foscar_kv_[slot].sz, vs, {p_idx, 1, int(slot_start), 0, 0},
                            {p_idx + 1, 2, int(slot_start + count), int(Hkv), 2}, *s_);
                    }
                    mx::array kc = mx::reshape(kc_3d, {1, int(count * Hkv * D)}, *s_);
                    mx::array vc = mx::reshape(vc_3d, {1, int(count * Hkv * D)}, *s_);
                    if (!bf16) {
                        kc = mx::astype(kc, mx::float32, *s_);
                        vc = mx::astype(vc, mx::float32, *s_);
                    }
                    const int k_off = int(kv_s.base + (0 * P + slot_start) * Hkv * D);
                    const int v_off = int(kv_s.base + (1 * P + slot_start) * Hkv * D);
                    pool = mx::slice_update(pool, kc, {p_idx, k_off}, {p_idx + 1, k_off + int(count * Hkv * D)}, *s_);
                    pool = mx::slice_update(pool, vc, {p_idx, v_off}, {p_idx + 1, v_off + int(count * Hkv * D)}, *s_);
                }
            }
            std::vector<mx::array> wb{pool};
            if (kv_mode_foscar_qdot_) {
                for (auto& fs : foscar_kv_) {
                    if (fs.q_words.ndim() == 5) { wb.push_back(fs.q_words); wb.push_back(fs.sz); }
                }
                foscar_ready_ = true;
            }
            try {
                mx::eval(wb);
                mx::synchronize(*s_);
            } catch (...) {
                pages.set_device_array(std::move(pool));
                throw;
            }
            pages.set_device_array(std::move(pool));
        }
        if (!st_out.empty()) {
            const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                      Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
            const int cd = 2 * Hk * Dk + Hv * Dv;
            // Committed state per layer (a draft-reject replay recomputes it through the graph).
            std::vector<std::pair<mx::array, mx::array>> commits;  // {state, conv}
            commits.reserve(st_out.size());
            for (const StOut& o : st_out) {
                mx::array st_commit = o.state;
                mx::array cv_commit = o.conv;
                if (D_draft > 0 && accepted < D_draft && o.replay) {
                    const GdnReplay& rp = *o.replay;
                    cv_commit = mx::slice(rp.conv_in, {0, int(commit_len), 0}, {1, int(commit_len) + K - 1, cd}, *s_);
                    auto q_c = mx::slice(rp.q, {0, 0, 0, 0}, {1, int(commit_len), Hk, Dk}, *s_);
                    auto k_c = mx::slice(rp.k, {0, 0, 0, 0}, {1, int(commit_len), Hk, Dk}, *s_);
                    auto v_c = mx::slice(rp.v, {0, 0, 0, 0}, {1, int(commit_len), Hv, Dv}, *s_);
                    auto g_c = mx::slice(rp.g, {0, 0, 0}, {1, int(commit_len), Hv}, *s_);
                    auto b_c = mx::slice(rp.beta, {0, 0, 0}, {1, int(commit_len), Hv}, *s_);
                    auto res = mx::fast::gated_delta_update(q_c, k_c, v_c, g_c, b_c, rp.state_in, std::nullopt, *s_);
                    st_commit = res[1];
                }
                commits.emplace_back(std::move(st_commit), std::move(cv_commit));
            }
            const bool bf16 = snapshots.is_bf16();
            const int s_idx = int(s.snapshot_out.index);
            // C1: host writeback into the persistent snapshot row (no take/concatenate/slice_update/re-eval).
            bool host_wb_st = std::getenv("RT_HOST_WRITEBACK_OFF") == nullptr;
            for (const auto& c : commits)
                host_wb_st = host_wb_st && rt_host_copyable(c.first) && rt_host_copyable(c.second);
            if (host_wb_st) {
                host_wb_flags |= 2u;
                std::vector<mx::array> pend;
                for (const auto& c : commits) {
                    if (!c.first.is_available()) pend.push_back(c.first);
                    if (!c.second.is_available()) pend.push_back(c.second);
                }
                if (!pend.empty()) {
                    mx::eval(pend);
                    mx::synchronize(*s_);
                }
                void* row = snapshots.host_row(uint32_t(s_idx));
                rt_parallel_for(st_out.size(), [&](size_t i) {
                    const uint64_t off = state_off_[st_out[i].layer];
                    const uint64_t st_n = commits[i].first.size();
                    if (bf16) {
                        uint16_t* r = static_cast<uint16_t*>(row);
                        rt_copy_flat(commits[i].first, r + off);
                        rt_copy_flat(commits[i].second, r + off + st_n);
                    } else {
                        float* r = static_cast<float*>(row);
                        rt_copy_flat(commits[i].first, r + off);
                        rt_copy_flat(commits[i].second, r + off + st_n);
                    }
                });
            } else {
                mx::array snap_pool = snapshots.take_device_array();
                for (size_t i = 0; i < st_out.size(); ++i) {
                    const StOut& o = st_out[i];
                    mx::array& st_commit = commits[i].first;
                    mx::array& cv_commit = commits[i].second;
                    const uint64_t st_n = st_commit.size(), cv_n = cv_commit.size();
                    mx::array combined = mx::concatenate(
                        {mx::reshape(st_commit, {1, int(st_n)}, *s_), mx::reshape(cv_commit, {1, int(cv_n)}, *s_)}, 1, *s_);
                    if (!bf16) combined = mx::astype(combined, mx::float32, *s_);
                    const int off = int(state_off_[o.layer]);
                    snap_pool = mx::slice_update(snap_pool, combined, {s_idx, off}, {s_idx + 1, off + int(st_n + cv_n)}, *s_);
                }
                try {
                    mx::eval(snap_pool);
                    mx::synchronize(*s_);
                } catch (...) {
                    snapshots.set_device_array(std::move(snap_pool));
                    throw;
                }
                snapshots.set_device_array(std::move(snap_pool));
            }
        }
        const auto t_written = clk::now();
        so.status = RT_OK;
        if (profile_) {
            const auto t_end = clk::now();
            std::fprintf(stderr,
                         "RT_PROFILE seq=%llu ctx=%u L=%u gather_kv_ms=%.3f read_state_ms=%.3f build_ms=%.3f "
                         "eval_ms=%.3f writeback_ms=%.3f sample_ms=%.3f host_bytes_in=%llu host_bytes_out=%llu "
                         "attn_paged=%u attn_gather=%u attn_foscar=%u attn_paged_verify=%u host_cpu_ms=%.3f graph_nodes=%zu host_wb=%u\n",
                         (unsigned long long)s.seq_id, ctx, L, gather_ms, state_ms,
                         ms(t_start, t_built) - gather_ms - state_ms, ms(t_built, t_evaled), ms(t_evaled, t_written),
                         ms(t_written, t_end), (unsigned long long)bytes_in, (unsigned long long)bytes_out, attn_paged,
                         attn_gather, attn_foscar, attn_paged_verify, host_cpu_ms, graph_nodes, host_wb_flags);
        }
    }

    rt_weights_desc cfg_;  // scalars only; pointers cleared after load
    std::vector<rt_layer_desc> layers_;
    std::vector<rt_injection> injections_;
    uint32_t feature_levels_ = 0;
    int hidden_ = 0;
    uint32_t vocab_ = 0;
    KvLayout layout_;
    uint64_t snapshot_floats_ = 0;
    std::vector<uint64_t> state_off_;
    std::string prefix_;
    std::unordered_map<std::string, std::pair<int, int>> quant_;
    std::unordered_map<std::string, mx::array> t_;
    std::unique_ptr<ResolvedWeights> w_;
    mx::array zero_f32_ = mx::array(0.0f);
    std::optional<mx::array> gd_inv_scale_, gd_q_scale_;
    float gd_rms_eps_ = 0.0f;
    void init_compiled() {
        const mx::Stream s = *s_;
        const mx::array zero = zero_f32_;
        c_silu_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[0], mx::sigmoid(in[0], s), s)};
            },
            true);
        c_swiglu_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(mx::multiply(in[0], mx::sigmoid(in[0], s), s), in[1], s)};
            },
            true);
        c_sig_mul_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[0], mx::sigmoid(in[1], s), s)};
            },
            true);
        c_moe_tail_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                auto t = mx::multiply(in[0], mx::sigmoid(in[1], s), s);
                return {mx::add(in[3], mx::add(in[2], t, s), s)};
            },
            true);
        c_div_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::divide(in[0], in[1], s)};
            },
            true);
        c_moe_comb_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[0], mx::expand_dims(in[1], std::vector<int>{-1, -2}, s), s)};
            },
            false);
        c_scale_ = mx::compile(
            [s](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                return {mx::multiply(in[1], in[0], s)};
            },
            true);
        c_gd_gates_ = mx::compile(
            [s, zero](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in: [a (bf16), b (bf16), dt_bias (f32), A_log (f32)]
                auto beta = mx::sigmoid(in[1], s);
                auto a_f32 = mx::astype(in[0], mx::float32, s);
                auto softplus = mx::logaddexp(mx::add(a_f32, in[2], s), zero, s);
                auto g = mx::astype(
                    mx::exp(mx::negative(mx::multiply(mx::exp(in[3], s), softplus, s), s), s), mx::bfloat16, s);
                return {g, beta};
            },
            true);
        c_kv_pack_int4_ = mx::fast::metal_kernel(
            "rt_kv_pack_int4",
            {"src"},
            {"out_q", "out_sz"},
            R"METAL(
                uint h = threadgroup_position_in_grid.x;
                uint t = threadgroup_position_in_grid.y;
                uint Hkv = threadgroups_per_grid.x;
                uint d = thread_position_in_threadgroup.x;
                uint D = threads_per_threadgroup.x;
                uint lane = d & 31u;
                uint sg_id = d >> 5u;
                uint num_sg = (D + 31u) >> 5u;
                threadgroup float sg_mn[8], sg_mx[8];
                threadgroup uint q_tmp[256];

                float val = float(src[(t * Hkv + h) * D + d]);
                float lmn = simd_min(val);
                float lmx = simd_max(val);
                float mn = lmn, mx_v = lmx;
                if (num_sg > 1u) {
                    if (lane == 0u) { sg_mn[sg_id] = lmn; sg_mx[sg_id] = lmx; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg_id == 0u) {
                        float a = (lane < num_sg) ? sg_mn[lane] : INFINITY;
                        float b = (lane < num_sg) ? sg_mx[lane] : -INFINITY;
                        float tmn = simd_min(a);
                        float tmx = simd_max(b);
                        if (lane == 0u) { sg_mn[0] = tmn; sg_mx[0] = tmx; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    mn = sg_mn[0];
                    mx_v = sg_mx[0];
                }
                float scale = max((mx_v - mn) / 15.0f, 1e-8f);
                float zero = mn;
                q_tmp[d] = uint(clamp(rint((val - zero) / scale), 0.0f, 15.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (d < (D >> 3)) {
                    uint base = d << 3;
                    uint w = q_tmp[base] | (q_tmp[base + 1] << 4) | (q_tmp[base + 2] << 8) | (q_tmp[base + 3] << 12) |
                             (q_tmp[base + 4] << 16) | (q_tmp[base + 5] << 20) | (q_tmp[base + 6] << 24) |
                             (q_tmp[base + 7] << 28);
                    out_q[(t * Hkv + h) * (D >> 3) + d] = w;
                }
                if (d == 0u) {
                    uint off = (t * Hkv + h) * 2;
                    out_sz[off] = static_cast<bfloat16_t>(scale);
                    out_sz[off + 1] = static_cast<bfloat16_t>(zero);
                }
            )METAL");
        c_foscar_qdot_splitk_ = mx::fast::metal_kernel(
            "rt_foscar_qdot_splitk",
            {"q", "k_new", "v_new", "kv_q", "kv_sz", "block_table", "meta", "fparams"},
            {"part_m", "part_l", "part_o"},
            R"METAL(
                uint h = threadgroup_position_in_grid.x;
                uint sp = threadgroup_position_in_grid.y;
                uint d = thread_position_in_threadgroup.x;
                uint D = threads_per_threadgroup.x;

                uint ctx        = meta[0];
                uint P          = meta[1];
                uint Hq         = meta[2];
                uint Hkv        = meta[3];
                uint split_sz   = meta[4];
                uint num_splits = meta[5];
                float scale_val = fparams[0];
                float ffd_delta = fparams[1];

                uint t_start = sp * split_sz;
                uint t_end = min(ctx + 1u, t_start + split_sz);
                if (t_start >= t_end) {
                    if (d == 0u) {
                        part_m[h * num_splits + sp] = -INFINITY;
                        part_l[h * num_splits + sp] = 0.0f;
                    }
                    part_o[(h * num_splits + sp) * D + d] = 0.0f;
                    return;
                }

                uint kv_h = (h * Hkv) / Hq;
                float q_val = float(q[h * D + d]);
                uint lane = d & 31u;
                uint sg_id = d >> 5u;
                uint num_sg = (D + 31u) >> 5u;
                threadgroup float sg_sums[8];

                float q_sum = simd_sum(q_val);
                if (num_sg > 1u) {
                    if (lane == 0u) sg_sums[sg_id] = q_sum;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg_id == 0u) {
                        float sv = (lane < num_sg) ? sg_sums[lane] : 0.0f;
                        float tot = simd_sum(sv);
                        if (lane == 0u) sg_sums[0] = tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    q_sum = sg_sums[0];
                }

                float m = -INFINITY;
                float l = 0.0f;
                float acc_q = 0.0f;
                float acc_z = 0.0f;
                uint word_idx = d >> 3;
                uint shift = (d & 7u) << 2;
                ulong words_per_head = ulong(D >> 3);

                for (uint t = t_start; t < t_end; ++t) {
                    if (t < ctx) {
                        uint blk = t / P;
                        uint pos = t - blk * P;
                        uint p_idx = block_table[blk];
                        ulong k_base = ((ulong(p_idx) * 2ul + 0ul) * ulong(P) + ulong(pos)) * ulong(Hkv) + ulong(kv_h);
                        uint k_word = kv_q[k_base * words_per_head + ulong(word_idx)];
                        float q_k = float((k_word >> shift) & 0xFu);
                        float s_k = float(kv_sz[k_base * 2ul]);
                        float z_k = float(kv_sz[k_base * 2ul + 1ul]);

                        float dot_qk = simd_sum(q_val * q_k);
                        if (num_sg > 1u) {
                            if (lane == 0u) sg_sums[sg_id] = dot_qk;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg_id == 0u) {
                                float sv = (lane < num_sg) ? sg_sums[lane] : 0.0f;
                                float tot = simd_sum(sv);
                                if (lane == 0u) sg_sums[0] = tot;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            dot_qk = sg_sums[0];
                        }
                        float score = (s_k * dot_qk + z_k * q_sum) * scale_val;
                        if (ffd_delta > 0.0f && m > -1e30f && score < m - ffd_delta) {
                            continue;
                        }

                        ulong v_base = ((ulong(p_idx) * 2ul + 1ul) * ulong(P) + ulong(pos)) * ulong(Hkv) + ulong(kv_h);
                        uint v_word = kv_q[v_base * words_per_head + ulong(word_idx)];
                        float q_v = float((v_word >> shift) & 0xFu);
                        float s_v = float(kv_sz[v_base * 2ul]);
                        float z_v = float(kv_sz[v_base * 2ul + 1ul]);

                        float m_new = max(m, score);
                        float alpha = metal::precise::exp(m - m_new);
                        float p = metal::precise::exp(score - m_new);
                        l = l * alpha + p;
                        acc_q = acc_q * alpha + (p * s_v) * q_v;
                        acc_z = acc_z * alpha + p * z_v;
                        m = m_new;
                    } else {
                        float k_val = float(k_new[kv_h * D + d]);
                        float v_val = float(v_new[kv_h * D + d]);
                        float score = simd_sum(q_val * k_val);
                        if (num_sg > 1u) {
                            if (lane == 0u) sg_sums[sg_id] = score;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg_id == 0u) {
                                float sv = (lane < num_sg) ? sg_sums[lane] : 0.0f;
                                float tot = simd_sum(sv);
                                if (lane == 0u) sg_sums[0] = tot;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            score = sg_sums[0];
                        }
                        score *= scale_val;
                        float m_new = max(m, score);
                        float alpha = metal::precise::exp(m - m_new);
                        float p = metal::precise::exp(score - m_new);
                        l = l * alpha + p;
                        acc_q = acc_q * alpha + p * v_val;
                        acc_z = acc_z * alpha;
                        m = m_new;
                    }
                }
                if (d == 0u) {
                    part_m[h * num_splits + sp] = m;
                    part_l[h * num_splits + sp] = l;
                }
                part_o[(h * num_splits + sp) * D + d] = acc_q + acc_z;
            )METAL");
        c_foscar_reduce_ = mx::fast::metal_kernel(
            "rt_foscar_reduce",
            {"part_m", "part_l", "part_o", "meta"},
            {"out"},
            R"METAL(
                uint h = threadgroup_position_in_grid.x;
                uint d = thread_position_in_threadgroup.x;
                uint D = threads_per_threadgroup.x;
                uint num_splits = meta[0];

                float m = -INFINITY;
                float l = 0.0f;
                float acc = 0.0f;
                for (uint sp = 0; sp < num_splits; ++sp) {
                    float ms = part_m[h * num_splits + sp];
                    float ls = part_l[h * num_splits + sp];
                    if (ls > 0.0f) {
                        float os = part_o[(h * num_splits + sp) * D + d];
                        float mn = max(m, ms);
                        float a = metal::precise::exp(m - mn);
                        float b = metal::precise::exp(ms - mn);
                        l = l * a + ls * b;
                        acc = acc * a + os * b;
                        m = mn;
                    }
                }
                out[h * D + d] = static_cast<bfloat16_t>(acc / l);
            )METAL");
    }

    using CompiledFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    CompiledFn c_silu_, c_swiglu_, c_sig_mul_, c_gd_gates_, c_scale_, c_div_, c_moe_comb_, c_moe_tail_;
    mx::fast::CustomKernelFunction c_kv_pack_int4_, c_foscar_qdot_splitk_, c_foscar_reduce_;
    mutable std::vector<FoscarSlot> foscar_kv_;
    mutable bool foscar_ready_ = false;
    bool weights_hf_layout_ = false;
    bool profile_ = std::getenv("RT_MLX_PROFILE") != nullptr && std::string(std::getenv("RT_MLX_PROFILE")) == "1";
    // Device architecture string for S1 kernel selection (mirrors MLX's routing).
    std::string arch_ = [] {
        const auto& info = mx::device_info(mx::Device::gpu);
        auto it = info.find("architecture");
        if (it == info.end()) return std::string();
        if (const auto* a = std::get_if<std::string>(&it->second)) return *a;
        return std::string();
    }();
    // S1V opt-in (amendment A2): requires RT_MLX_PAGED_METAL=1 as well.
    bool use_paged_verify_ = std::getenv("RT_MLX_PAGED_VERIFY") != nullptr && std::string(std::getenv("RT_MLX_PAGED_VERIFY")) == "1";
    // S1 paged decode is the default (prereg decision rule: U-BIT, E-ID and H-S1b passed);
    // RT_MLX_PAGED_METAL=0 selects the gather path (arm B) for comparison runs.
    bool use_paged_metal_ = !(std::getenv("RT_MLX_PAGED_METAL") != nullptr && std::string(std::getenv("RT_MLX_PAGED_METAL")) == "0");
    bool kv_mode_foscar_qdot_ = std::getenv("RT_MLX_KV_MODE") != nullptr && std::string(std::getenv("RT_MLX_KV_MODE")) == "foscar_qdot";
    float ffd_delta_ = (std::getenv("RT_MLX_FFD_DELTA") != nullptr) ? std::strtof(std::getenv("RT_MLX_FFD_DELTA"), nullptr) : 0.0f;
    std::optional<mx::Stream> s_;  // GPU stream, created on the worker thread
};

void MlxModelExecutor::execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                               const EmbedPool& embeds, ExecOutput& out) {
    if (!s_) {
        s_.emplace(mx::default_stream(mx::Device(mx::Device::gpu)));
        init_compiled();
    }
    const size_t n = plan.seqs.size();
    if (plan.cu_seqlens.size() != n + 1) fail(RT_INVALID_ARGUMENT, "execute: cu_seqlens size != seq_count + 1");
    const bool recurrent = snapshot_floats_ > 0;
    if (recurrent && snapshots.floats_per_snapshot() != snapshot_floats_)
        fail(RT_INVALID_ARGUMENT, "execute: snapshot store size does not match model");
    out.gpu_ns = 0;  // no GPU timestamps in this slice
    out.seqs.assign(n, SeqOutput{});
    for (size_t i = 0; i < n; ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        SeqOutput& so = out.seqs[i];
        so.seq_id = s.seq_id;
        so.snapshot_out = s.snapshot_out;
        if (recurrent && s.snapshot_out.generation == 0) { so.status = RT_INVALID_ARGUMENT; continue; }
        if ((so.status = check_sample_spec(s.sample)) != RT_OK) continue;
        try {
            run_seq(plan, i, pages, snapshots, embeds, so);
        } catch (const Failure& e) {
            so.status = e.status;
            so.tokens.clear();
            so.logits.clear();
        } catch (const std::exception&) {
            so.status = RT_INTERNAL;
            so.tokens.clear();
            so.logits.clear();
        }
    }
}

}  // namespace

std::unique_ptr<Executor> make_mlx_model_executor(const rt_model_desc& model, const rt_weights_desc& weights,
                                                  uint32_t page_tokens) {
    return std::make_unique<MlxModelExecutor>(model, weights, page_tokens);
}

}  // namespace rt

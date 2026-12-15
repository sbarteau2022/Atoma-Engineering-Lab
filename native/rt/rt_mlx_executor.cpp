// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_mlx_executor.cpp
// (copy of sandbox/mlx-executor, unchanged apart from this header).
// Intake IR-A-MLX-01 (ONE_MIND.md 4.6).
// MLX-backed executor (RT_EXECUTOR_MLX), first slice. See rt_mlx_executor.h
// for scope. Hash, position and sampling code is copied verbatim from
// rt_reference_executor.cpp so the two executors compute the same thing;
// only the attention forward and the final logit projection run on MLX.
#include "rt_mlx_executor.h"
#include "rt_attention_reference.h"
#include "rt_position.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace rt {
namespace {
namespace mx = mlx::core;

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;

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

class MlxExecutor final : public Executor {
public:
    MlxExecutor(const rt_model_desc& m, uint32_t page_tokens) {
        validate_model(m);
        if (page_tokens == 0) fail(RT_INVALID_ARGUMENT, "mlx executor: page_tokens == 0");
        layers_.assign(m.layers, m.layers + m.layer_count);
        for (uint32_t i = 0; i < m.layer_count; ++i) {
            const rt_layer_desc& L = layers_[i];
            if (L.kind == RT_LAYER_SLIDING_ATTENTION)
                fail(RT_UNSUPPORTED, "mlx executor v0: sliding-window attention not yet supported");
            if (is_attention(L.kind) && L.kv_source >= 0)
                fail(RT_UNSUPPORTED, "mlx executor v0: KV-sharing layers not yet supported");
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
        build_logit_weights();
    }

    uint32_t determinism_modes() const override { return RT_MODE_FAST; }
    uint64_t page_floats() const override { return layout_.page_floats(); }
    uint64_t snapshot_floats() const override { return snapshot_floats_; }

    // execute() implemented below, after the private helpers.
    void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                 const EmbedPool& embeds, ExecOutput& out) override;

private:
    // hashv(5, v, li, h, d) and hashv(6, v, j), stacked once in the same
    // (layer asc, head asc, dim asc) / (state index asc) order the reference
    // accumulates logits in, so one matmul reproduces its sum.
    void build_logit_weights() {
        uint32_t attn_dim = 0;
        for (const rt_layer_desc& L : layers_)
            if (is_attention(L.kind)) attn_dim += L.q_heads * L.head_dim;
        attn_dim_ = attn_dim;
        if (attn_dim_ > 0) {
            std::vector<float> w(uint64_t(attn_dim_) * vocab_);
            uint32_t col = 0;
            for (uint32_t li = 0; li < layers_.size(); ++li) {
                const rt_layer_desc& L = layers_[li];
                if (!is_attention(L.kind)) continue;
                for (uint32_t h = 0; h < L.q_heads; ++h) {
                    for (uint32_t d = 0; d < L.head_dim; ++d) {
                        float* row = w.data() + uint64_t(col) * vocab_;
                        for (uint32_t v = 0; v < vocab_; ++v) row[v] = hashv(5, v, li, h, d);
                        ++col;
                    }
                }
            }
            attn_weight_ = std::make_unique<mx::array>(
                w.data(), mx::Shape{int(attn_dim_), int(vocab_)}, mx::float32);
            mx::eval(*attn_weight_);
        }
        if (snapshot_floats_ > 0) {
            std::vector<float> w(snapshot_floats_ * vocab_);
            for (uint64_t j = 0; j < snapshot_floats_; ++j) {
                float* row = w.data() + j * vocab_;
                for (uint32_t v = 0; v < vocab_; ++v) row[v] = hashv(6, v, j);
            }
            state_weight_ = std::make_unique<mx::array>(
                w.data(), mx::Shape{int(snapshot_floats_), int(vocab_)}, mx::float32);
            mx::eval(*state_weight_);
        }
    }

    int32_t seq_precheck(const rt_seq_plan& s, bool recurrent) const {
        if (s.context_len != 0) return RT_UNSUPPORTED;  // v0: fresh prefill only
        if (s.draft_count > 0) return RT_UNSUPPORTED;
        if (s.query_len == 0) return RT_INVALID_ARGUMENT;
        if (recurrent && s.snapshot_out.generation == 0) return RT_INVALID_ARGUMENT;
        if (s.sample.kind == RT_SAMPLE_GREEDY) return RT_OK;
        if (s.sample.kind != RT_SAMPLE_SEEDED) return RT_INVALID_ARGUMENT;
        if (!(s.sample.temperature > 0.0f) || !std::isfinite(s.sample.temperature)) return RT_INVALID_ARGUMENT;
        if (!(s.sample.top_p > 0.0f && s.sample.top_p <= 1.0f)) return RT_INVALID_ARGUMENT;
        return RT_OK;
    }

    // Copied verbatim from rt_reference_executor.cpp: same seeded-sampling
    // algorithm, so a request that reaches sampling is indistinguishable from
    // the reference once given the same logits.
    uint32_t sample(const std::vector<float>& logits, const rt_sample_spec& sp, uint64_t seq_id,
                    uint32_t position, int32_t& status) const {
        status = RT_OK;
        const uint32_t V = uint32_t(logits.size());
        if (sp.kind == RT_SAMPLE_GREEDY) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < V; ++i)
                if (logits[i] > logits[best]) best = i;
            return best;
        }
        std::vector<uint32_t> idx(V);
        for (uint32_t i = 0; i < V; ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(),
                         [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        uint32_t keep = (sp.top_k == 0 || sp.top_k > V) ? V : sp.top_k;
        const double t = sp.temperature;
        const double mx_ = double(logits[idx[0]]) / t;
        std::vector<double> p(keep);
        double z = 0.0;
        for (uint32_t i = 0; i < keep; ++i) z += (p[i] = std::exp(double(logits[idx[i]]) / t - mx_));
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
    KvLayout layout_;
    uint64_t snapshot_floats_ = 0;
    std::vector<uint64_t> state_off_;
    uint32_t attn_dim_ = 0;
    std::unique_ptr<mx::array> attn_weight_;
    std::unique_ptr<mx::array> state_weight_;
};

void MlxExecutor::execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                          const EmbedPool&, ExecOutput& out) {
    const size_t n = plan.seqs.size();
    if (plan.cu_seqlens.size() != n + 1)
        fail(RT_INVALID_ARGUMENT, "execute: cu_seqlens size != seq_count + 1");
    const bool recurrent = snapshot_floats_ > 0;
    if (recurrent && snapshots.floats_per_snapshot() != snapshot_floats_)
        fail(RT_INVALID_ARGUMENT, "execute: snapshot store size does not match model");

    out.gpu_ns = 0;
    out.seqs.assign(n, SeqOutput{});
    for (size_t i = 0; i < n; ++i) {
        out.seqs[i].seq_id = plan.seqs[i].seq_id;
        out.seqs[i].snapshot_out = plan.seqs[i].snapshot_out;
        out.seqs[i].status = seq_precheck(plan.seqs[i], recurrent);
    }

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
            continue;
        }
        sub.seqs.push_back(plan.seqs[i]);
        sub.tokens.insert(sub.tokens.end(), plan.tokens.begin() + b, plan.tokens.begin() + e);
        sub.cu_seqlens.push_back(uint32_t(sub.tokens.size()));
        orig.push_back(i);
    }
    const size_t S = sub.seqs.size();
    if (S == 0) return;
    const uint64_t T = sub.tokens.size();

    std::vector<std::vector<std::vector<float>>> last(S, std::vector<std::vector<float>>(layers_.size()));
    for (uint32_t li = 0; li < layers_.size(); ++li) {
        const rt_layer_desc& L = layers_[li];
        if (!is_attention(L.kind)) continue;
        const uint64_t qrow = uint64_t(L.q_heads) * L.head_dim;
        const uint64_t kvrow = uint64_t(L.kv_heads) * L.head_dim;
        std::vector<float> q(T * qrow), att(T * qrow), k(T * kvrow), v(T * kvrow);
        for (size_t i = 0; i < S; ++i) {
            const rt_seq_plan& s = sub.seqs[i];
            for (uint32_t r = 0; r < s.query_len; ++r) {
                const uint64_t tok = uint64_t(sub.cu_seqlens[i]) + r;
                const uint64_t id = sub.tokens[tok];
                const uint32_t pos = r;  // context_len is 0 in this executor
                float* qd = &q[tok * qrow];
                for (uint32_t h = 0; h < L.q_heads; ++h) {
                    for (uint32_t d = 0; d < L.head_dim; ++d)
                        qd[uint64_t(h) * L.head_dim + d] = hashv(1, id, pos, li, h, d);
                    apply_position(qd + uint64_t(h) * L.head_dim, L, pos, tppe_.get());
                }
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
        AttentionParams ap;
        ap.layout = layout_;
        ap.slot = uint32_t(layout_.layer_slot[li]);
        ap.q_heads = L.q_heads;
        ap.window = 0u;
        ap.scale = L.attn_scale;
        write_kv_reference(k.data(), v.data(), ap, sub, pages);

        // Attention forward via MLX, per sequence (each sequence's chunk is
        // self-contained since context_len == 0: no page reads needed).
        const int Hq = int(L.q_heads), Hkv = int(L.kv_heads), D = int(L.head_dim);
        const int repeats = Hq / Hkv;
        for (size_t i = 0; i < S; ++i) {
            const int Li = int(sub.seqs[i].query_len);
            const uint64_t base = sub.cu_seqlens[i];
            mx::array qa(q.data() + base * qrow, mx::Shape{1, Li, Hq, D}, mx::float32);
            mx::array ka(k.data() + base * kvrow, mx::Shape{1, Li, Hkv, D}, mx::float32);
            mx::array va(v.data() + base * kvrow, mx::Shape{1, Li, Hkv, D}, mx::float32);
            qa = mx::transpose(qa, {0, 2, 1, 3});
            ka = mx::transpose(ka, {0, 2, 1, 3});
            va = mx::transpose(va, {0, 2, 1, 3});
            if (repeats > 1) {
                ka = mx::repeat(ka, repeats, 1);
                va = mx::repeat(va, repeats, 1);
            }
#if defined(MLX_VERSION_NUMERIC) && MLX_VERSION_NUMERIC >= 32005
            auto o = mx::fast::scaled_dot_product_attention(qa, ka, va, L.attn_scale, -1, "causal", {}, {}, false);
#else
            auto o = mx::fast::scaled_dot_product_attention(qa, ka, va, L.attn_scale, "causal", {}, {}, false);
#endif
            o = mx::contiguous(mx::transpose(o, {0, 2, 1, 3}));
            mx::eval(o);
            std::memcpy(att.data() + base * qrow, o.data<float>(), size_t(Li) * qrow * sizeof(float));
        }
        for (size_t i = 0; i < S; ++i) {
            const uint64_t lt = uint64_t(sub.cu_seqlens[i + 1]) - 1;
            last[i][li].assign(att.begin() + lt * qrow, att.begin() + (lt + 1) * qrow);
        }
    }

    for (size_t i = 0; i < S; ++i) {
        const rt_seq_plan& s = sub.seqs[i];
        std::vector<float> state;
        if (recurrent) {
            float* so = snapshots.data(s.snapshot_out);
            std::fill(so, so + snapshot_floats_, 0.0f);  // v0: snapshot_in is always none here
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
            }
            state.assign(so, so + snapshot_floats_);
        }

        // Logits via one MLX matmul against the precomputed weights, instead
        // of the reference's O(vocab * layers * heads * dim) host loop.
        std::vector<float> row;
        row.reserve(attn_dim_);
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            if (!is_attention(layers_[li].kind)) continue;
            row.insert(row.end(), last[i][li].begin(), last[i][li].end());
        }
        std::vector<float> logits(vocab_, 0.0f);
        if (attn_weight_) {
            mx::array r(row.data(), mx::Shape{1, int(attn_dim_)}, mx::float32);
            auto lg = mx::matmul(r, *attn_weight_);
            if (state_weight_) {
                mx::array sr(state.data(), mx::Shape{1, int(snapshot_floats_)}, mx::float32);
                lg = mx::add(lg, mx::matmul(sr, *state_weight_));
            }
            lg = mx::contiguous(lg);
            mx::eval(lg);
            std::memcpy(logits.data(), lg.data<float>(), vocab_ * sizeof(float));
        } else if (state_weight_) {
            mx::array sr(state.data(), mx::Shape{1, int(snapshot_floats_)}, mx::float32);
            auto lg = mx::contiguous(mx::matmul(sr, *state_weight_));
            mx::eval(lg);
            std::memcpy(logits.data(), lg.data<float>(), vocab_ * sizeof(float));
        }

        SeqOutput& so = out.seqs[orig[i]];
        const uint32_t position = s.context_len + s.query_len - 1;
        int32_t st = RT_OK;
        const uint32_t tok = sample(logits, s.sample, s.seq_id, position, st);
        so.status = st;
        if (st == RT_OK) {
            so.tokens.assign(1, tok);
            so.accepted_drafts = 0;
            if (s.emit_logits) so.logits = std::move(logits);
        }
    }
}

}  // namespace

std::unique_ptr<Executor> make_mlx_executor(const rt_model_desc& model, uint32_t page_tokens) {
    return std::make_unique<MlxExecutor>(model, page_tokens);
}

}  // namespace rt

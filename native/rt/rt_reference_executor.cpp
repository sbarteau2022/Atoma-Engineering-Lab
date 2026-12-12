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
//  - Seeded sampling: probabilities in f64 over logits / temperature; order by
//    (logit desc, index asc); keep top_k (0 = all); then the shortest prefix
//    whose mass reaches top_p (top_p in (0, 1]; 1 disables); draw
//    u = (splitmix64(seed ^ seq_id * 0x9E3779B97F4A7C15 ^ position) >> 11) * 2^-53
//    with position = absolute position of the sequence's last query row.
#include "rt_executor.h"
#include "rt_attention_reference.h"
#include "rt_position.h"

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
            if (is_attention(L.kind) &&
                (uint64_t(L.q_heads) + 2ull * L.kv_heads) * L.head_dim > kMaxFloatsPerToken)
                fail(RT_UNSUPPORTED, Diag("reference executor: q/k/v floats per token above the CPU oracle limit")
                                         .kv("layer", i)
                                         .kv("got", (uint64_t(L.q_heads) + 2ull * L.kv_heads) * L.head_dim)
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
    uint64_t page_floats() const override { return layout_.page_floats(); }
    uint64_t snapshot_floats() const override { return snapshot_floats_; }

    void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                 const EmbedPool&, ExecOutput& out) override {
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
            sub.seqs.push_back(plan.seqs[i]);
            sub.tokens.insert(sub.tokens.end(), plan.tokens.begin() + b, plan.tokens.begin() + e);
            sub.cu_seqlens.push_back(uint32_t(sub.tokens.size()));
            orig.push_back(i);
        }
        const size_t S = sub.seqs.size();
        if (S == 0) return;
        const uint64_t T = sub.tokens.size();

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
                const uint64_t lt = uint64_t(sub.cu_seqlens[i + 1]) - 1;
                last[i][li].assign(att.begin() + lt * qrow, att.begin() + (lt + 1) * qrow);
            }
        }

        // --- Recurrent layers token by token, logits, sampling -----------------
        for (size_t i = 0; i < S; ++i) {
            const rt_seq_plan& s = sub.seqs[i];
            std::vector<float> state;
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
                }
                state.assign(so, so + snapshot_floats_);
            }
            std::vector<float> logits(vocab_);
            for (uint32_t vtok = 0; vtok < vocab_; ++vtok) {
                float acc = 0.0f;
                for (uint32_t li = 0; li < layers_.size(); ++li) {
                    const rt_layer_desc& L = layers_[li];
                    if (!is_attention(L.kind)) continue;
                    const std::vector<float>& row = last[i][li];
                    for (uint32_t h = 0; h < L.q_heads; ++h)
                        for (uint32_t d = 0; d < L.head_dim; ++d)
                            acc += row[uint64_t(h) * L.head_dim + d] * hashv(5, vtok, li, h, d);
                }
                for (uint64_t j = 0; j < state.size(); ++j) acc += state[j] * hashv(6, vtok, j);
                logits[vtok] = acc;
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

private:
    // Returns the sequence status and, on refusal, says why in `why`.
    int32_t seq_precheck(const rt_seq_plan& s, bool recurrent, std::string& why) const {
        if (s.draft_count > 0) {
            why = Diag("reference executor: speculative drafts are not implemented by the CPU oracle")
                      .kv("draft_count", s.draft_count);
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
    KvLayout layout_;
    uint64_t snapshot_floats_ = 0;
    std::vector<uint64_t> state_off_;
};

}  // namespace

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
                if (src >= i || !is_attention(m.layers[src].kind) || m.layers[src].kv_source != -1 ||
                    m.layers[src].kv_heads != L.kv_heads || m.layers[src].head_dim != L.head_dim)
                    fail(RT_INVALID_ARGUMENT,
                         "kv_source must be an earlier KV-owning attention layer with the same KV geometry" + at);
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
            state += L.state_bytes;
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
        base += 2ull * page_tokens * d.kv_heads * d.head_dim;
    }
    return L;
}

std::unique_ptr<Executor> make_reference_executor(const rt_model_desc& model, uint32_t page_tokens) {
    return std::make_unique<ReferenceExecutor>(model, page_tokens);
}

}  // namespace rt

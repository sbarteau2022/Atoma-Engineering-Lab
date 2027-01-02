// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b,
// native/rt/rt_mlx_model_executor.cpp (unchanged copy: sandbox/mlx-executor).
// Intake IR-A-MLX-01, stage I7 (ONE_MIND.md 4.6). PROPOSED until PR-MLX-1 passes.
//
// Real-weight MLX executor. The forward follows mlx-lm 0.32.2 models/qwen3_5.py
// and qwen3_next.py operation for operation, in bfloat16. The graph is built
// lazily on every step, as in the source: this is the control arm of 3.4.5,
// not a persistent step program.
//
// What changed from the source (audit evidence/intake/mlx-executor/AUDIT.md):
//  - No environment variable is read. What the source switched by environment
//    is an rt_mlx_settings field or is gone (S1 to S14 of the audit, below).
//  - S2: attention read is settings.attn_read. GATHER_SDPA gathers the pages
//    and runs MLX's attention. PAGED_DECODE reads single-token steps with
//    context through the paged kernel and gathers multi-token steps by rule.
//  - S5: a single-token shape the paged kernel does not have is refused by
//    name. The source dropped to another kernel.
//  - S1, S13: K/V and recurrent state are written into the pool rows on the
//    host, always. The graph writeback is not carried; an array the host copy
//    cannot take is RT_INTERNAL.
//  - S4, S14: the K/V pool must be bfloat16 and the snapshot pool float32; any
//    other is refused, and nothing is converted behind the caller.
//  - Changed against the source after PR-MLX-1 runs 04 and 05: the gated-delta
//    gates and state are float32 inside the recurrence and across steps, as
//    the reference's are. The source held both in bfloat16.
//  - S7: the MoE path is settings.moe_path.
//  - S8: a tensor outside the text prefix must match a prefix the caller
//    declared as ignored; a tensor under the prefix that the forward does not
//    read is refused by name. The source skipped both silently.
//  - S3, S6, S11, S12: the FOSCAR int4 K/V store, the grouped verify path and
//    the FFD trim are not carried. They stay in the sandbox copy.
//  - F5: a sequence that fails carries its message out in SeqOutput::error.
//  - The compiled functions are built at construction, on a stream that is
//    not tied to the constructing thread, and run once there.
//  - Every refusal is in the engine's message shape (rt::Diag).
//
// NEW CODE, not from the source: the dense feed-forward (RT_MLP_DENSE):
// dense(), its tensors in check_tensors() and resolve_weights(), and its
// branch in run_seq(). It is proven by the parity run PR-MLX-1 and by nothing
// else.
#include "rt_mlx_model_executor.h"
#include "rt_mlx_copy.h"
#include "rt_mlx_device.h"
#include "rt_cuda_rows_mlx.h"
#include "rt_paged_sdpa.h"
#include "rt_exact_qmv_mlx.h"
#include "rt_fx_attn_mlx.h"
#include "rt_fx_gdn_mlx.h"
#include "rt_fx_ops_mlx.h"
#include "rt_fx_qmv_mlx.h"
#include "rt_pmath_mlx.h"
#include "rt_sampling.h"
#include "rt_tops.h"
#include "rt_qmv_rows.h"
#include "rt_qmv_rows_few.h"
#include "rt_row_route.h"
#include "rt_gdn_one.h"
#include "rt_sha256.h"

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#endif
#include <fstream>
#include <unordered_set>
#include <time.h>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#ifdef RT_TESTING
#include "rt_testing.h"
#include <mlx/scheduler.h>
static std::atomic<void (*)()> g_in_ahead{nullptr};
void rt_testing_in_ahead(void (*call)(void)) { g_in_ahead = call; }
#endif

namespace rt {
namespace {
namespace mx = mlx::core;

// The GPU streams of this process's executors, all made before the first executor has one. MLX keeps the encoders of
// the streams any thread may use in one unlocked map: a stream made while another executor runs a step can make that
// step fail with "There is no Stream(gpu, n) in current thread" (finding F1 of evidence/review/om-dag-2b-R15.txt;
// stream-race.cpp beside it shows it in plain MLX). So no stream is made after the first lease; an executor gives its
// own back. These are the only such streams the engine makes: a thread's default stream is in a map of its thread.
constexpr size_t kMaxExecutors = 16;
class StreamLease {
public:
    StreamLease() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.free.empty())
            fail(RT_BUSY, Diag("mlx executor: every GPU stream of the process is taken by a live executor")
                              .kv("streams", uint64_t(kMaxExecutors))
                              .kv("lost_to_errors", uint64_t(p.lost)));
        s_ = p.free.back();
        p.free.pop_back();
    }
    ~StreamLease() {
        bool sound = true;
        try {
            mx::synchronize(*s_);
        } catch (...) {
            sound = false;  // the stream may still hold the error: nobody else gets it
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (sound)
            p.free.push_back(*s_);
        else
            ++p.lost;
    }
    StreamLease(const StreamLease&) = delete;
    StreamLease& operator=(const StreamLease&) = delete;
    const mx::Stream& operator*() const { return *s_; }

private:
    struct Pool {
        std::mutex mu;
        std::vector<mx::Stream> free;
        size_t lost = 0;
        Pool() {
            free.reserve(kMaxExecutors);
            for (size_t i = 0; i < kMaxExecutors; ++i)
                free.push_back(mx::new_thread_unsafe_stream(rt::mlx_device()));
        }
    };
    static Pool& pool() {
        static Pool* p = new Pool;  // never destroyed: an executor may outlive the statics
        return *p;
    }
    std::optional<mx::Stream> s_;
};

// Packet MEM-1 (ONE_MIND.md 8.4.22). MLX keeps every freed buffer for reuse, up to a limit that is by default its
// memory limit: 1.5 times the device's working set. So a process grows with every new buffer size it meets, past
// whatever its memory plan reserved. MLX has one allocator per process and an engine is one of several, so the limit
// handed to MLX is the sum over the live engines that stated one; the last to go restores what MLX had.
//
// MLX's CPU library waits for every CPU stream of the process before it touches the cache, so also for another engine's
// pass that hangs (ESY-17); Metal's and CUDA's do not. There nothing is handed back: that library keeps 32 MB at most.
// `state` does wait there: a caller asks for it by name, before its first step. It waits without `mu`, which every
// engine takes to close or to read its memory. (An engine that hangs with more than ten tasks of MLX open holds up
// every evaluation of the process, on any device: MLX counts them once. Only a process of its own guards against that.)
class CacheBound {
public:
    static void hand_back() {
        if (mx::is_available(mx::Device::gpu)) mx::clear_cache();
    }
    static void state(const void* owner, uint64_t bytes) {
        Shared& s = shared();
        std::lock_guard<std::mutex> one(s.limit_mu);
        uint64_t sum = bytes;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            for (const auto& [who, b] : s.stated)
                if (who != owner) sum = checked_add(sum, b, "mlx executor: cache limit over the live engines");
            s.stated[owner] = bytes;
        }
        const size_t had = mx::set_cache_limit(sum);
        if (!s.mlx_default) s.mlx_default = had;
        // MLX trims only at its next allocation; what the load left is handed back now.
        if (mx::get_cache_memory() > sum) hand_back();
    }
    static void drop(const void* owner) noexcept {
        Shared& s = shared();
        const bool gpu = mx::is_available(mx::Device::gpu);
        std::unique_lock<std::mutex> one(s.limit_mu, std::defer_lock);
        if (gpu) one.lock();
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.stated.erase(owner) != 0 && gpu && s.mlx_default)
            mx::set_cache_limit(s.stated.empty() ? *s.mlx_default : total(s));
    }
    static uint64_t stated_total() {
        Shared& s = shared();
        std::lock_guard<std::mutex> lk(s.mu);
        return total(s);
    }

private:
    struct Shared {
        std::mutex limit_mu;  // whoever hands MLX a limit; taken before `mu`
        std::mutex mu;
        std::unordered_map<const void*, uint64_t> stated;
        std::optional<size_t> mlx_default;  // what MLX had before the first call (under limit_mu)
    };
    // `state` refused a sum that does not fit, so this one does.
    static uint64_t total(const Shared& s) {
        uint64_t sum = 0;
        for (const auto& [who, b] : s.stated) sum += b;
        return sum;
    }
    static Shared& shared() {
        static Shared* s = new Shared;  // never destroyed, as StreamLease's pool
        return *s;
    }
};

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

// The RT_NORM_ROLE_* of a tensor name under RT_TENSORS_SAFETENSORS_V1 (rt_abi.h), or -1. The names are the
// naming scheme's, not a model's: which roles take an offset is rt_weight_conventions.norm_offset.
bool ends_with(const std::string& s, const std::string& suffix);
int norm_role(const std::string& name) {
    struct Role {
        const char* suffix;
        int role;
    };
    static const Role kRoles[] = {
        {".input_layernorm.weight", RT_NORM_ROLE_INPUT}, {".post_attention_layernorm.weight", RT_NORM_ROLE_POST_ATTENTION},
        {"model.norm.weight", RT_NORM_ROLE_FINAL},       {".self_attn.q_norm.weight", RT_NORM_ROLE_Q},
        {".self_attn.k_norm.weight", RT_NORM_ROLE_K},    {".linear_attn.norm.weight", RT_NORM_ROLE_GATED},
    };
    for (const Role& r : kRoles)
        if (ends_with(name, r.suffix)) return r.role;
    return -1;
}

void require_silu(const char* field, uint32_t code) {
    if (code != RT_ACT_SILU)
        fail(RT_UNSUPPORTED, Diag(std::string("mlx executor: conventions.") + field +
                                  ": this executor has no kernel for the activation")
                                 .kv("got", code)
                                 .kv("have", "1=SILU"));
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

std::string mlx_library_refusal(const std::vector<std::string>& loaded, const char* files) {
    std::unordered_map<std::string, std::string> stated;
    std::istringstream list(files);
    for (std::string name, digest; list >> digest >> name;) stated[name] = digest;
    for (const std::string& path : loaded) {
        const std::string name = path.substr(path.find_last_of('/') + 1);
        const auto it = stated.find(name);
        if (it != stated.end()) {
            if (std::string why = mlx_file_refusal(path, it->second); !why.empty()) return why;
        } else if (&path == &loaded[0] || name == "mlx.metallib" || path.find("/mlx_cpu.libs/") != std::string::npos) {
            return Diag("mlx executor: this process runs a file of MLX that this build was not made with; build om-engine-sys again from clean").kv("file", path).str();
        }
    }
    return {};
}

std::string mlx_file_refusal(const std::string& path, const std::string& sha256_hex) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Diag("mlx executor: a file of the MLX library this process runs cannot be read").kv("file", path).str();
    Sha256 h;
    std::vector<char> part(1u << 20);
    while (f.read(part.data(), std::streamsize(part.size())) || f.gcount() > 0) h.update(part.data(), size_t(f.gcount()));
    std::string got;
    for (const uint8_t b : h.finish())
        for (const int half : {b >> 4, b & 15}) got += "0123456789abcdef"[half];
    if (got == sha256_hex) return {};
    return Diag("mlx executor: a file of the MLX library this process runs is not the one this build was made with")
        .kv("sha256", got.substr(0, 16)).kv("built_with", sha256_hex.substr(0, 16)).kv("file", path).str();
}

void validate_weights(const rt_model_desc& m, const rt_weights_desc& w) {
    if (w.abi_version != RT_ABI_VERSION)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: weights.abi_version is not this engine's")
                                      .kv("got", w.abi_version)
                                      .kv("need", RT_ABI_VERSION));
    if (w.tensor_naming != RT_TENSORS_SAFETENSORS_V1)
        fail(RT_UNSUPPORTED, Diag("mlx executor: weights.tensor_naming is not implemented")
                                 .kv("got", w.tensor_naming)
                                 .kv("implemented", "1=SAFETENSORS_V1"));
    if (w.shard_count == 0 || !w.shards)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: weights.shards names no file").kv("shard_count", w.shard_count));
    for (uint32_t i = 0; i < w.shard_count; ++i)
        if (!w.shards[i] || !*w.shards[i])
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a weights.shards entry is empty").kv("index", i));
    if (w.quant_rule_count && !w.quant_rules)
        fail(RT_INVALID_ARGUMENT,
             Diag("mlx executor: weights.quant_rules is NULL").kv("quant_rule_count", w.quant_rule_count));
    if (!w.prefix) fail(RT_INVALID_ARGUMENT, Diag("mlx executor: weights.prefix is NULL"));
    if (!valid_quant(w.quant_group_size, w.quant_bits))
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: weights default quantization is not one the engine reads")
                                      .kv("group_size", w.quant_group_size)
                                      .kv("bits", w.quant_bits));
    for (uint32_t i = 0; i < w.quant_rule_count; ++i) {
        const rt_quant_rule& r = w.quant_rules[i];
        if (!r.module || !*r.module || !valid_quant(r.group_size, r.bits))
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a weights.quant_rules entry is invalid")
                                          .kv("index", i)
                                          .kv("group_size", r.group_size)
                                          .kv("bits", r.bits));
    }
    if (!(std::isfinite(w.norm_eps) && w.norm_eps > 0.0f))
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: weights.norm_eps is not a positive finite number"));
    for (uint32_t flag : {w.attn_output_gate, w.attn_qk_norm, w.moe_norm_topk_prob, w.tie_embeddings})
        if (flag > 1) fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a 0/1 weights flag is out of range").kv("got", flag));
    if (!m.weights_manifest)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: model.weights_manifest is NULL and real weights need it"));
    bool gd = false, moe = false;
    for (uint32_t i = 0; i < m.layer_count; ++i) {
        const rt_layer_desc& L = m.layers[i];
        if (L.kind == RT_LAYER_FULL_ATTENTION) {
            if (L.kv_source >= 0)
                fail(RT_UNSUPPORTED, Diag("mlx executor: K/V sharing between layers is not implemented")
                                         .kv("layer", i)
                                         .kv("kv_source", L.kv_source));
            if (L.position_scheme != RT_POS_ROPE || L.rope_layout != RT_ROPE_HALF_SPLIT ||
                L.rope_split != L.rope_dims / 2 || L.rope_freq_dims != L.rope_dims)
                fail(RT_UNSUPPORTED,
                     Diag("mlx executor: only half-split RoPE with split = dims/2 and freq_dims = dims is implemented")
                         .kv("layer", i)
                         .kv("position_scheme", L.position_scheme)
                         .kv("rope_layout", L.rope_layout)
                         .kv("rope_dims", L.rope_dims)
                         .kv("rope_split", L.rope_split)
                         .kv("rope_freq_dims", L.rope_freq_dims));
        } else if (L.kind == RT_LAYER_GATED_DELTA) {
            gd = true;
        } else {
            fail(RT_UNSUPPORTED, Diag("mlx executor: layer kind is not implemented")
                                     .kv("layer", i)
                                     .kv("kind", L.kind)
                                     .kv("implemented", "1=FULL_ATTENTION,2=GATED_DELTA"));
        }
        if (L.mlp_kind == RT_MLP_MOE) {
            moe = true;
        } else if (L.mlp_kind != RT_MLP_DENSE) {
            fail(RT_UNSUPPORTED, Diag("mlx executor: feed-forward kind is not implemented")
                                     .kv("layer", i)
                                     .kv("mlp_kind", L.mlp_kind)
                                     .kv("implemented", "1=DENSE,2=MOE"));
        }
    }
    if (moe && (w.moe_experts == 0 || w.moe_top_k == 0 || w.moe_top_k > w.moe_experts || w.moe_intermediate == 0))
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the model has MoE layers and the weights MoE geometry is not usable")
                                      .kv("moe_experts", w.moe_experts)
                                      .kv("moe_top_k", w.moe_top_k)
                                      .kv("moe_intermediate", w.moe_intermediate));
    if (moe)
        fail(RT_UNSUPPORTED, Diag("mlx executor: a model with MoE feed-forward layers is refused: "
                                  "no parity run of this executor covers the MoE path")
                                 .kv("moe_experts", w.moe_experts));
    if (gd) {
        if (!w.gd_key_heads || !w.gd_value_heads || !w.gd_key_dim || !w.gd_value_dim || w.gd_conv_kernel < 2 ||
            w.gd_value_heads % w.gd_key_heads)
            fail(RT_INVALID_ARGUMENT,
                 Diag("mlx executor: the model has gated-delta layers and the weights geometry is not usable")
                     .kv("gd_key_heads", w.gd_key_heads)
                     .kv("gd_value_heads", w.gd_value_heads)
                     .kv("gd_key_dim", w.gd_key_dim)
                     .kv("gd_value_dim", w.gd_value_dim)
                     .kv("gd_conv_kernel", w.gd_conv_kernel));
        const char* what = "mlx executor: gated-delta state (value_heads * value_dim * key_dim + (conv_kernel - 1) * "
                           "(2 * key_heads * key_dim + value_heads * value_dim), in bytes)";
        const uint64_t value = uint64_t(w.gd_value_heads) * w.gd_value_dim;
        const uint64_t width = checked_add(checked_mul(2ull * w.gd_key_heads, w.gd_key_dim, what), value, what);
        const uint64_t floats = checked_add(checked_mul(value, w.gd_key_dim, what),
                                            checked_mul(w.gd_conv_kernel - 1, width, what), what);
        const uint64_t bytes = checked_mul(floats, 4, what);
        for (uint32_t i = 0; i < m.layer_count; ++i)
            if (m.layers[i].kind == RT_LAYER_GATED_DELTA && m.layers[i].state_bytes != bytes)
                fail(RT_INVALID_ARGUMENT, Diag("mlx executor: layer state_bytes disagrees with the gated-delta geometry")
                                              .kv("layer", i)
                                              .kv("state_bytes", m.layers[i].state_bytes)
                                              .kv("geometry_bytes", bytes));
    }
}

void validate_mlx_settings(const rt_mlx_settings& st) {
    if (st.abi_version != RT_ABI_VERSION)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.abi_version is not this engine's")
                                      .kv("got", st.abi_version)
                                      .kv("need", RT_ABI_VERSION));
    if (st.attn_read != RT_MLX_ATTN_GATHER_SDPA && st.attn_read != RT_MLX_ATTN_PAGED_DECODE)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.attn_read is not a known value")
                                      .kv("got", st.attn_read)
                                      .kv("known", "1=GATHER_SDPA,2=PAGED_DECODE"));
    if (st.moe_path != RT_MLX_MOE_DECODE_FAST && st.moe_path != RT_MLX_MOE_GENERAL)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.moe_path is not a known value")
                                      .kv("got", st.moe_path)
                                      .kv("known", "1=DECODE_FAST,2=GENERAL"));
    if (st.profile > 1)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.profile is not 0 or 1").kv("got", st.profile));
    if (st.test_arm != RT_MLX_ARM_NONE && st.test_arm != RT_MLX_ARM_VERIFY)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.test_arm is not a known value").kv("got", st.test_arm));
    if (st.math != RT_MATH_LIBRARY && st.math != RT_MATH_PINNED && st.math != RT_MATH_EXACT && st.math != RT_MATH_FIXED)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.math is not a known value")
                                      .kv("got", st.math)
                                      .kv("known", "0=LIBRARY,1=PINNED,2=EXACT,3=FIXED"));
    if (st.gd_token != RT_MLX_GD_LIBRARY && st.gd_token != RT_MLX_GD_ONE_TOKEN)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.gd_token is not a known value")
                                      .kv("got", st.gd_token)
                                      .kv("known", "0=LIBRARY,1=ONE_TOKEN"));
    if (st.gd_token == RT_MLX_GD_ONE_TOKEN && st.math == RT_MATH_FIXED)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.gd_token = ONE_TOKEN with math = FIXED, whose recurrence "
                                       "is its own"));
    if (st.gd_token == RT_MLX_GD_ONE_TOKEN && !rt::kMlxMetal)
        fail(RT_UNSUPPORTED, Diag("mlx executor: settings.gd_token = ONE_TOKEN is a Metal kernel, and this build has "
                                  "another device"));
    if (st.ignored_prefix_count && !st.ignored_prefixes)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: settings.ignored_prefixes is NULL")
                                      .kv("ignored_prefix_count", st.ignored_prefix_count));
    for (uint32_t i = 0; i < st.ignored_prefix_count; ++i)
        if (!st.ignored_prefixes[i] || !*st.ignored_prefixes[i])
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a settings.ignored_prefixes entry is empty").kv("index", i));
}

void validate_mlx_step(const rt_seq_plan& s, bool verify_arm, size_t seqs_in_plan) {
    if (s.draft_count > 0) {
        auto refuse = [&](const char* why) {
            fail(RT_UNSUPPORTED, Diag(std::string("mlx executor: draft tokens are refused: ") + why)
                                     .kv("seq_id", s.seq_id)
                                     .kv("draft_count", s.draft_count)
                                     .kv("query_len", s.query_len)
                                     .kv("context_len", s.context_len)
                                     .kv("sequences", uint64_t(seqs_in_plan)));
        };
        if (!verify_arm)
            refuse("no parity run of this executor covers draft verification, hole U-1/G-INF-3 verify-equals-solo, "
                   "PR-VERIFY-M-1");
        if (s.draft_count != 1 && s.draft_count != 3 && s.draft_count != 7 && s.draft_count != 15)
            refuse("PR-VERIFY-M-1 asks for 2, 4, 8 or 16 rows");
        if (seqs_in_plan != 1) refuse("PR-VERIFY-M-1 asks for one sequence in the plan");
        if (s.query_len != 1 || s.context_len == 0) refuse("a verify pass follows a prefill and has one token of its own");
    }
    if (s.sample.kind != RT_SAMPLE_GREEDY)
        fail(RT_UNSUPPORTED, Diag("mlx executor: only greedy selection is accepted: no parity run of this "
                                  "executor covers seeded sampling")
                                 .kv("seq_id", s.seq_id)
                                 .kv("kind", s.sample.kind));
}

rt_mlx_settings default_mlx_settings() {
    rt_mlx_settings st{};
    st.abi_version = RT_ABI_VERSION;
    st.attn_read = RT_MLX_ATTN_PAGED_DECODE;
    st.moe_path = RT_MLX_MOE_DECODE_FAST;
    st.profile = 0;
    st.math = RT_MATH_LIBRARY;
    st.gd_token = RT_MLX_GD_LIBRARY;
    st.ignored_prefix_count = 0;
    st.ignored_prefixes = nullptr;
    return st;
}

namespace {

class MlxModelExecutor final : public Executor {
public:
    MlxModelExecutor(const rt_model_desc& m, const rt_weights_desc& w, const rt_weight_conventions& cv,
                     const rt_mlx_settings& st, uint32_t page_tokens)
        : cfg_(w), conv_(cv) {
        validate_model(m);
        validate_weights(m, w);
        validate_weight_conventions(w, cv);
        validate_mlx_settings(st);
        // Packet MC-1: the activations are the model's (rt_weight_conventions); this executor has kernels for SiLU.
        require_silu("ffn_activation", cv.ffn_activation);
        if (w.gd_key_heads != 0) {
            require_silu("gd_conv_activation", cv.gd_conv_activation);
            require_silu("gd_gate_activation", cv.gd_gate_activation);
        }
        attn_read_ = st.attn_read;
        gd_one_ = st.gd_token == RT_MLX_GD_ONE_TOKEN;
        moe_general_ = st.moe_path == RT_MLX_MOE_GENERAL;
        // Packet FX-5a: RT_MATH_FIXED is known here because it sizes the pools (rt_abi.h, rt_mlx_settings.math).
        fixed_ = st.math == RT_MATH_FIXED;
        if (fixed_) refuse_unbuilt_fixed(m, st);
        profile_ = st.profile != 0;
        for (uint32_t i = 0; i < st.ignored_prefix_count; ++i) ignored_.emplace_back(st.ignored_prefixes[i]);
        if (page_tokens == 0) fail(RT_INVALID_ARGUMENT, Diag("mlx executor: page_tokens is 0"));
        layers_.assign(m.layers, m.layers + m.layer_count);
        for (const rt_layer_desc& Ld : layers_) attention_layers_ += Ld.kind == RT_LAYER_FULL_ATTENTION ? 1u : 0u;
        if (m.injection_count > 0 && m.injections) {
            injections_.assign(m.injections, m.injections + m.injection_count);
        }
        feature_levels_ = m.feature_levels;
        // Every width below becomes an MLX dimension, which is an int. One that does not fit is refused here by
        // name; narrowed, it would name another element (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
        hidden_ = checked_int(m.hidden_size, "mlx executor: hidden_size");
        (void)checked_int(m.vocab_size, "mlx executor: vocab_size");
        const char* gd_width = "mlx executor: gated-delta q, k and v width (2 * key_heads * key_dim + value_heads * value_dim)";
        (void)checked_int(checked_add(checked_mul(2ull * cfg_.gd_key_heads, cfg_.gd_key_dim, gd_width),
                                      uint64_t(cfg_.gd_value_heads) * cfg_.gd_value_dim, gd_width),
                          gd_width);
        for (uint32_t i = 0; i < m.layer_count; ++i) {
            const rt_layer_desc& L = m.layers[i];
            if (L.kind != RT_LAYER_FULL_ATTENTION) continue;
            const std::string what = "mlx executor: query width of layer " + std::to_string(i) + " (q_heads * head_dim, twice with an output gate)";
            (void)checked_int(checked_mul(cfg_.attn_output_gate ? 2 : 1, checked_mul(L.q_heads, L.head_dim, what.c_str()), what.c_str()),
                              what.c_str());
        }
        (void)checked_int(cfg_.gd_conv_kernel, "mlx executor: gated-delta conv_kernel");
        (void)checked_int(cfg_.moe_experts, "mlx executor: moe_experts");
        (void)checked_int(cfg_.moe_intermediate, "mlx executor: moe_intermediate");
        (void)checked_int(cfg_.moe_shared_intermediate, "mlx executor: moe_shared_intermediate");
        vocab_ = m.vocab_size;
        layout_ = kv_layout(m, page_tokens);
        snapshot_floats_ = m.recurrent_state_bytes / 4;  // FX-5a: replaced by fx_freeze under RT_MATH_FIXED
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
        if (attn_read_ == RT_MLX_ATTN_PAGED_DECODE && !fixed_) {
            // The paged kernel exists for a fixed set of head geometries on a known GPU family. A layer outside
            // it is refused here, by name, not at the first step.
            for (uint32_t i = 0; i < layers_.size(); ++i) {
                const rt_layer_desc& L = layers_[i];
                if (L.kind != RT_LAYER_FULL_ATTENTION) continue;
                if (rt::paged_sdpa_select(arch_, 2, int(L.q_heads), int(L.kv_heads), 1, int(L.head_dim)).kind ==
                    rt::PagedSdpaSelect::kUnsupported)
                    fail(RT_UNSUPPORTED, Diag("mlx executor: attn_read PAGED_DECODE has no kernel for this layer")
                                             .kv("layer", i)
                                             .kv("q_heads", L.q_heads)
                                             .kv("kv_heads", L.kv_heads)
                                             .kv("head_dim", L.head_dim)
                                             .kv("gpu_architecture", arch_.empty() ? std::string("unknown") : arch_));
            }
        }
        load(w);
        check_tensors();
        refuse_unread_tensors();
        resolve_weights();
        t_.clear();
        read_.clear();
        // A stream that is not tied to this thread: the engine constructs here and runs execute() on its one
        // worker thread, never both at once.
        lease_.emplace();
        s_.emplace(**lease_);
        init_compiled();
        if (cfg_.gd_key_dim > 0) {
            const double inv_d = 1.0 / std::sqrt(double(cfg_.gd_key_dim));
            gd_inv_scale_.emplace(mx::array(float(inv_d), mx::bfloat16));
            gd_q_scale_.emplace(mx::array(float(inv_d * inv_d), mx::bfloat16));
            // mlx-lm 0.32.2 gated_delta.py normalize_qk: the L2 eps is added to sum(x^2); rms_norm adds its eps
            // to mean(x^2), so it is scaled by inv_scale^2. The eps itself is the model's (conventions).
            gd_rms_eps_ = float(double(conv_.gd_l2_eps) * inv_d * inv_d);
        }
        // Packet S-7c. A model whose matrices the kernel does not have is refused under this read (D3, below).
        verify_arm_ = st.test_arm == RT_MLX_ARM_VERIFY;
        // Off Metal there is no paged read: the pass gathers each sequence's K/V as its own step does (packet RES), and
        // so does a verify pass (packet DRAFT-M1).
        const uint32_t rows_read = rt::kMlxMetal ? RT_MLX_ATTN_PAGED_DECODE : RT_MLX_ATTN_GATHER_SDPA;
        // FX-5a: under RT_MATH_FIXED there is no rows pass; every sequence runs alone through run_fx_seq.
        // Audit 2026-12-28, D3: the rows pass is this device's decode of several sequences at once, and the server
        // binds the row kernel for it (om-server mlx.rs, RtQmvRows). A matrix it does not take is refused here, by
        // name, not turned off in silence. The explicit way to run such a model is the other read
        // (RT_MLX_ATTN_GATHER_SDPA on Metal), under which every sequence runs in its own pass by construction.
        if (!fixed_ && attn_read_ == rows_read) {
            const std::string why = rows_refusal();
            if (!why.empty())
                fail(RT_UNSUPPORTED, Diag("mlx executor: the rows pass of attn_read " +
                                          std::string(rt::kMlxMetal ? "PAGED_DECODE" : "GATHER_SDPA") +
                                          " does not take this model; pick the other attn_read to run each sequence "
                                          "alone")
                                         .kv("why", why)
                                         .kv("attn_read", attn_read_));
        }
        rows_ = !fixed_ && attn_read_ == rows_read;
        if (verify_arm_ && !rows_)
            fail(RT_UNSUPPORTED, Diag("mlx executor: the verify arm needs this device's row read of the K/V and the row "
                                      "kernel for every matrix of the model")
                                     .kv("attn_read", attn_read_)
                                     .kv("need", rows_read));
        warm_compiled();
        if (gd_one_) check_gd_one();
        take_kernel_answer();
        if (rows_) {
            // The products first: the recurrent layer is made of them, and a refusal should name the smallest part.
            if (!rt::kMlxMetal) check_linear_widths();
            check_gated_delta_widths();
            if (rt::kMlxMetal) check_attention_widths();
            CacheBound::hand_back();  // the check's buffers, of every width
        }
        if (fixed_) fx_freeze();
        // ABI v4: the math stated at creation. PINNED and EXACT are what rt_engine_set_math would set.
        else if (st.math != RT_MATH_LIBRARY) set_math(st.math);
    }

    std::optional<std::array<uint8_t, 32>> kernel_answer() const override { return kernel_answer_; }
    void set_cache_limit(uint64_t bytes) override { CacheBound::state(this, bytes); }
    MemoryCounts memory_counts() const override {
        return {mx::get_active_memory(), mx::get_cache_memory(), mx::get_peak_memory(), CacheBound::stated_total()};
    }
    RowCounts row_counts() const override { return {row_passes_.load(), row_rows_.load(), row_joined_.load()}; }

    // Weights are the bulk of memory: hand MLX's buffer cache back on teardown
    // so a following engine (e.g. the G3 fresh-engine run) starts clean.
    ~MlxModelExecutor() override {
        CacheBound::drop(this);
        try {
            drop_ahead();
        } catch (...) {  // MLX's own error of a step nobody will read
        }
        w_.reset();
        t_.clear();
        if (nofuse_set_) mx::set_compile_mode(mx::CompileMode::enabled);
        try {
            CacheBound::hand_back();
        } catch (...) {
        }
    }

    uint32_t determinism_modes() const override { return RT_MODE_DETERMINISTIC | RT_MODE_FAST; }
    uint64_t page_floats() const override { return layout_.page_elements(fixed_ ? RT_MATH_FIXED : RT_MATH_LIBRARY); }
    uint64_t snapshot_floats() const override { return snapshot_floats_; }
    void execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                 ExecOutput& out) override;
    void enable_prefill_pipeline() override {
#if defined(RT_MLX_DEVICE_CUDA)
        fail(RT_UNSUPPORTED, "prefill pipeline has no CUDA measurement");
#else
        if (fixed_ || profile_) fail(RT_UNSUPPORTED, "prefill pipeline requires unprofiled library math");
        prefill_pipeline_ = true;
#endif
    }
    uint64_t prefill_pipelined() const override { return prefill_pipelined_.load(std::memory_order_relaxed); }
    void set_overlap(bool on) override {
        if (on && fixed_)
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED has no overlapped step (FX-5a serves the lazy step "
                                      "only)"));
        overlap_ = on;
    }
    // Packet DRAFT-M1. The fixed-point step's rows are 128-bit sums, which rt_tops.h does not rank.
    void set_tops(bool on) override {
        if (on && (fixed_ || vocab_ < RT_TOP_LAST))
            fail(RT_UNSUPPORTED, Diag("mlx executor: no ranks from the fixed-point step, nor from a vocabulary smaller "
                                      "than the ranks")
                                     .kv("fixed", int(fixed_))
                                     .kv("vocab", vocab_)
                                     .kv("ranks", RT_TOP_LAST));
        if (on != tops_) {  // a step enqueued ahead was built with or without its ranks
            std::lock_guard<std::mutex> lk(ahead_mu_);
            void_ahead();
        }
        tops_ = on;
    }
    void hold_ahead(bool on) override { hold_ = on; }
    void set_step_program(uint32_t mode) override {
        if (mode != RT_STEP_PROGRAM_OFF && fixed_)
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED has no step program, compiled or fused (FX-5a "
                                      "serves the lazy step only)")
                                     .kv("mode", mode));
        if (mode != RT_STEP_PROGRAM_OFF && verify_arm_)
            fail(RT_UNSUPPORTED, Diag("mlx executor: the step program and the verify arm are not measured together")
                                     .kv("mode", mode));
        if (mode == RT_STEP_PROGRAM_FUSED) stack_projections();
        // A program is traced with the reads of the mode it ran under (stacked or separate projections), so a
        // change of mode drops the programs traced so far.
        if (mode != program_) {
            programs_.clear();
            prog_sigs_.clear();
        }
        program_ = mode;
        fused_ = mode == RT_STEP_PROGRAM_FUSED;
    }
    // Packet T-S1c, rt_engine_set_math. A program is traced with the ops of the math it ran under, so a change of
    // math drops the programs traced so far.
    //
    // On the CPU, pinned math also turns off MLX's kernel fusion (CompileMode::no_fuse). A fused CPU kernel is C++
    // that MLX writes and builds at run time with the host's own g++ (cached under $TMPDIR/mlx/.../cpu), so its
    // bits depend on that compiler's contraction and math library: on CI's Ubuntu 26.04 host the compiled step
    // differed from the lazy step in 3734 state floats with every pinned op in place (H-PM-2 as first built). With
    // no fusion every node runs a kernel that shipped in the MLX library, the same kernels the lazy step runs. The
    // mode is read when a function is traced and is process-wide, so the compiled helpers are re-made here and
    // the programs dropped, both re-traced under the new mode. On the GPU fusion stays: a fused Metal kernel is
    // built by the device's own compiler, which is part of the device, not of the host.
    //
    // RT_MATH_EXACT (packet T-S1d) is pinned math plus the exact quantized matrix-vector product (rt_exact_qmv_mlx.h)
    // in every quantized product of the step. Every matrix must be one the exact kernel takes; one that is not is
    // named and the mode refused, never served half exact.
    void set_math(uint32_t mode) override {
        if (fixed_) {
            if (mode == RT_MATH_FIXED) return;
            fail(RT_UNSUPPORTED, Diag("mlx executor: the engine was created with RT_MATH_FIXED and its math does not "
                                      "change: its pools hold fixed-point words")
                                     .kv("asked", mode));
        }
        if (mode == RT_MATH_FIXED)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: mode RT_MATH_FIXED is chosen at creation: create the engine "
                                           "with rt_mlx_settings.math = RT_MATH_FIXED"));
        const bool pinned = mode == RT_MATH_PINNED || mode == RT_MATH_EXACT;
        const bool exact = mode == RT_MATH_EXACT;
        if (exact && !exact_) {
            if (const std::string why = exact_refusal(); !why.empty())
                fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_EXACT cannot take this checkpoint: " + why));
        }
        if (pinned == pinned_ && exact == exact_) return;
        programs_.clear();
        prog_sigs_.clear();
        exact_ = exact;
        if (pinned == pinned_) return;
        pinned_ = pinned;
        if (s_ && s_->device == mx::Device(mx::Device::cpu)) {
            mx::set_compile_mode(pinned ? mx::CompileMode::no_fuse : mx::CompileMode::enabled);
            nofuse_set_ = pinned;
            init_compiled();
        }
    }
    uint64_t pinned_nodes() const override { return pinned_nodes_.load(); }
    // Packet GDN-REPLAY, rt_engine_set_gdn_verify: how a verify pass keeps the gated-delta state of its rows.
    void set_gdn_verify(uint32_t mode) override { gdn_verify_ = mode; }
    GdnVerifyCounts gdn_verify_counts() const override { return {replays_.load(), replayed_rows_.load()}; }
    StepProgramCounts step_program_counts() const override {
        return {prog_count_.load(), prog_steps_.load(), prog_traces_.load(), stacked_groups_};
    }
    void end_sequence(uint64_t seq_id) override {
        std::lock_guard<std::mutex> lk(ahead_mu_);
        // The whole pass goes: what is left of it could only be claimed by a plan of fewer sequences (take_ahead).
        if (std::any_of(ahead_.begin(), ahead_.end(), [&](const Ahead& a) { return a.seq_id == seq_id; })) void_ahead();
    }
    void pools_changed() override {
        std::lock_guard<std::mutex> lk(ahead_mu_);
        void_ahead();
    }
    bool idle() const override {
        std::lock_guard<std::mutex> lk(ahead_mu_);
        return ahead_finished();
    }
    OverlapCounts overlap_counts() const override {
        std::lock_guard<std::mutex> lk(ahead_mu_);
        OverlapCounts c = counts_;
        c.held = ahead_void_ ? 0u : uint32_t(ahead_.size());
        return c;
    }

private:
    struct QLinear {
        mx::array weight, scales, biases;
        int group, bits;
    };

    // Several quantized projections of one input, stacked along their outputs: `outs` are the members' widths in
    // order, so the stacked product's last axis splits back into the members' products.
    struct Stacked {
        QLinear cat;
        std::vector<int> outs;
    };

    struct LayerWeights {
        LayerWeights(mx::array in_norm, mx::array post_norm)
            : input_norm(std::move(in_norm)), post_attn_norm(std::move(post_norm)) {}
        mx::array input_norm, post_attn_norm;
        // Full attention
        std::optional<QLinear> q_proj, k_proj, v_proj, o_proj;
        std::optional<mx::array> q_norm, k_norm;
        // Gated delta
        std::optional<QLinear> in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
        std::optional<mx::array> conv1d_w, dt_bias, A_log, gd_norm;
        // MoE (RT_MLP_MOE)
        std::optional<QLinear> gate, switch_gate_proj, switch_up_proj, switch_down_proj;
        std::optional<QLinear> shared_gate_proj, shared_up_proj, shared_down_proj, shared_expert_gate;
        // Dense feed-forward (RT_MLP_DENSE). New code, not from the source.
        std::optional<QLinear> ff_gate_proj, ff_up_proj, ff_down_proj;
        // Packet T-S1a, the fused step: projections that read the same input, stacked along their outputs so one
        // launch computes them all (q|k|v, gate|up, in_proj qkv|z|b|a). The members above become views of it.
        std::optional<Stacked> st_attn, st_ffn, st_gd;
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
                    fail(RT_INVALID_ARGUMENT,
                         Diag("mlx executor: a weights shard cannot be loaded").kv("path", path).kv("mlx", e.what()));
                }
            }();
            for (auto& [name, arr] : loaded.first) {
                // S8: a tensor is skipped only under a prefix the caller declared; nothing is skipped silently.
                bool ignored = false;
                for (const std::string& ip : ignored_)
                    if (name.rfind(ip, 0) == 0) ignored = true;
                if (ignored) continue;
                if (name.rfind(prefix_, 0) != 0)
                    fail(RT_INVALID_ARGUMENT,
                         Diag("mlx executor: a tensor is outside the text prefix and under no declared ignored prefix")
                             .kv("tensor", name)
                             .kv("prefix", prefix_)
                             .kv("ignored_prefixes", uint32_t(ignored_.size())));
                if (!t_.emplace(name, arr).second)
                    fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a tensor appears twice in the shards").kv("tensor", name));
            }
        }
        // Packet MC-1: the conv1d layout and the norm offsets are the model's (rt_weight_conventions), formed by
        // discovery from the family's reference code and the checkpoint's own shapes. Nothing here is guessed
        // from a shape: a tensor that disagrees with the stated layout is refused by name.
        std::vector<mx::array> pending;
        for (auto& [name, arr] : t_) {
            if (ends_with(name, "conv1d.weight")) {
                const bool one_kernel = conv_.gd_conv_layout == RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL;
                if (arr.ndim() != 3 || (one_kernel ? arr.shape(1) != 1 : arr.shape(2) != 1))
                    fail(RT_INVALID_ARGUMENT,
                         Diag("mlx executor: a conv1d weight is not in the layout the conventions state")
                             .kv("tensor", name)
                             .kv("ndim", arr.ndim())
                             .kv("shape_last", arr.ndim() ? arr.shape(-1) : 0)
                             .kv("gd_conv_layout", conv_.gd_conv_layout));
                if (one_kernel) arr = mx::swapaxes(arr, 1, 2, cpu);
            }
            const bool keep_f32 = ends_with(name, ".A_log") || ends_with(name, ".dt_bias");
            if (keep_f32) {
                if (arr.dtype() == mx::bfloat16 || arr.dtype() == mx::float16) arr = mx::astype(arr, mx::float32, cpu);
            } else {
                const int role = norm_role(name);
                if (role >= 0 && conv_.norm_offset[role] != 0.0f) {
                    if (arr.ndim() != 1)
                        fail(RT_INVALID_ARGUMENT,
                             Diag("mlx executor: a norm weight with a stated offset is not one-dimensional")
                                 .kv("tensor", name)
                                 .kv("ndim", arr.ndim())
                                 .kv("offset", double(conv_.norm_offset[role])));
                    arr = mx::add(mx::astype(arr, mx::float32, cpu), mx::array(conv_.norm_offset[role]), cpu);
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
    }

    std::pair<int, int> quant(const std::string& module) const {
        auto it = quant_.find(module);
        return it == quant_.end() ? std::pair<int, int>{int(cfg_.quant_group_size), int(cfg_.quant_bits)} : it->second;
    }

    const mx::array& T(const std::string& name) const {
        auto it = t_.find(name);
        if (it == t_.end()) fail(RT_INTERNAL, Diag("mlx executor: a checked tensor is gone").kv("tensor", name));
        return it->second;
    }

    QLinear take_qlinear(const std::string& module) const {
        auto [g, b] = quant(module);
        return QLinear{T(module + ".weight"), T(module + ".scales"), T(module + ".biases"), g, b};
    }

    void expect(const std::string& name, mx::Dtype dt, const mx::Shape& shape) const {
        auto it = t_.find(name);
        if (it == t_.end())
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the checkpoint lacks a tensor the forward reads").kv("tensor", name));
        if (it->second.dtype() != dt || it->second.shape() != shape)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a tensor has another shape or element type than the forward reads")
                                          .kv("tensor", name)
                                          .kv("shape", shape_str(it->second.shape()))
                                          .kv("need", shape_str(shape)));
        read_.insert(name);
    }

    // S8: every tensor under the text prefix is one the forward reads.
    void refuse_unread_tensors() const {
        std::string first;
        size_t unread = 0;
        for (const auto& [name, arr] : t_) {
            if (read_.count(name)) continue;
            ++unread;
            if (first.empty() || name < first) first = name;
        }
        if (unread)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the checkpoint holds tensors under the text prefix that the forward does not read")
                                          .kv("count", uint64_t(unread))
                                          .kv("first", first));
    }

    // Width of a dense feed-forward, read from the checkpoint (the layer descriptor does not carry it).
    int dense_width(const std::string& module) const {
        auto it = t_.find(module + ".scales");
        if (it == t_.end())
            fail(RT_INVALID_ARGUMENT,
                 Diag("mlx executor: the checkpoint lacks a tensor the forward reads").kv("tensor", module + ".scales"));
        if (it->second.ndim() != 2 || it->second.shape(0) <= 0)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a dense feed-forward tensor is not [out, groups]")
                                          .kv("tensor", module + ".scales")
                                          .kv("shape", shape_str(it->second.shape())));
        return it->second.shape(0);
    }

    // Affine-quantized linear: weight [.., out, in*bits/32] u32, scales/biases [.., out, in/group] bf16.
    void expect_qlinear(const std::string& module, int out, int in, int experts = 0) const {
        auto [g, b] = quant(module);
        if (in % g != 0 || (int64_t(in) * b) % 32 != 0)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: a module's input width does not pack at its quantization")
                                          .kv("module", module)
                                          .kv("in", in)
                                          .kv("group_size", g)
                                          .kv("bits", b));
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
            if (L.mlp_kind == RT_MLP_DENSE) {
                // New code, not from the source: the dense feed-forward's three matrices.
                const int W = dense_width(p + "mlp.gate_proj");
                expect_qlinear(p + "mlp.gate_proj", W, H);
                expect_qlinear(p + "mlp.up_proj", W, H);
                expect_qlinear(p + "mlp.down_proj", H, W);
                continue;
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
            LayerWeights item(T(p + "input_layernorm.weight"), T(p + "post_attention_layernorm.weight"));
            if (L.mlp_kind == RT_MLP_DENSE) {
                // New code, not from the source.
                item.ff_gate_proj.emplace(take_qlinear(p + "mlp.gate_proj"));
                item.ff_up_proj.emplace(take_qlinear(p + "mlp.up_proj"));
                item.ff_down_proj.emplace(take_qlinear(p + "mlp.down_proj"));
            } else {
                item.gate.emplace(take_qlinear(p + "mlp.gate"));
                item.switch_gate_proj.emplace(take_qlinear(p + "mlp.switch_mlp.gate_proj"));
                item.switch_up_proj.emplace(take_qlinear(p + "mlp.switch_mlp.up_proj"));
                item.switch_down_proj.emplace(take_qlinear(p + "mlp.switch_mlp.down_proj"));
            }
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
            if (L.mlp_kind == RT_MLP_MOE && cfg_.moe_shared_intermediate > 0) {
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

    // Packet T-S1a, the fused step. Stacks each layer's projections that read one input into one weight, once, and
    // makes the members views of it, so the memory held does not grow and every other path reads the same bytes it
    // read before. Members are stacked only if they share the quantization (group and bits) and the input width;
    // a group that does not is left as separate launches, and stacked_count() says how many groups were stacked.
    void stack_projections() {
        if (stacked_groups_ > 0) return;
        auto stack = [this](std::initializer_list<std::optional<QLinear>*> members) -> std::optional<Stacked> {
            for (std::optional<QLinear>* m : members)
                if (!*m) return std::nullopt;
            const QLinear& first = ***members.begin();
            std::vector<mx::array> w, sc, bi;
            Stacked st{first, {}};
            for (std::optional<QLinear>* m : members) {
                const QLinear& q = **m;
                if (q.group != first.group || q.bits != first.bits || q.weight.shape(1) != first.weight.shape(1) ||
                    q.scales.shape(1) != first.scales.shape(1))
                    return std::nullopt;
                w.push_back(q.weight);
                sc.push_back(q.scales);
                bi.push_back(q.biases);
                st.outs.push_back(q.weight.shape(0));
            }
            st.cat.weight = mx::concatenate(w, 0, *s_);
            st.cat.scales = mx::concatenate(sc, 0, *s_);
            st.cat.biases = mx::concatenate(bi, 0, *s_);
            mx::eval({st.cat.weight, st.cat.scales, st.cat.biases});
            int off = 0;
            std::vector<mx::array> views;
            for (std::optional<QLinear>* m : members) {
                QLinear& q = **m;
                const int n = q.weight.shape(0);
                q.weight = mx::slice(st.cat.weight, {off, 0}, {off + n, st.cat.weight.shape(1)}, *s_);
                q.scales = mx::slice(st.cat.scales, {off, 0}, {off + n, st.cat.scales.shape(1)}, *s_);
                q.biases = mx::slice(st.cat.biases, {off, 0}, {off + n, st.cat.biases.shape(1)}, *s_);
                views.insert(views.end(), {q.weight, q.scales, q.biases});
                off += n;
            }
            mx::eval(views);
            mx::synchronize(*s_);
            return st;
        };
        for (LayerWeights& l : w_->layers) {
            if ((l.st_attn = stack({&l.q_proj, &l.k_proj, &l.v_proj}))) ++stacked_groups_;
            if ((l.st_ffn = stack({&l.ff_gate_proj, &l.ff_up_proj}))) ++stacked_groups_;
            if ((l.st_gd = stack({&l.in_proj_qkv, &l.in_proj_z, &l.in_proj_b, &l.in_proj_a}))) ++stacked_groups_;
        }
    }

    // ---- forward building blocks (stream s_, native bfloat16) -------------
    mx::array linear(const mx::array& x, const QLinear& q) const {
        if (exact_) {
            ++pinned_nodes_;
            return rt::exact_qmv(x, q.weight, q.scales, q.biases, q.group, q.bits, *s_);
        }
        if (x.size() == size_t(x.shape(-1)) && cuda_rows(q)) return cuda_product(x, q);
        return mx::quantized_matmul(x, q.weight, q.scales, q.biases, true, q.group, q.bits, "affine", *s_);
    }
    // Packet ROWS-CUDA: on CUDA one token's product runs the kernel of a pass's rows (rt_cuda_rows.h), so that a token
    // has its bits in any company, and a pass reads each matrix once.
    static bool cuda_rows(const QLinear& q) {
        return rt::kMlxCuda && rt::cuda_rows_takes(q.weight, q.scales, q.group, q.bits);
    }
    // x [.., H] of at most kCudaRowsMost rows.
    mx::array cuda_product(const mx::array& x, const QLinear& q) const {
        if constexpr (rt::kMlxCuda) {
            const int H = x.shape(-1);
            mx::Shape to = x.shape();
            to.back() = q.weight.shape(0);
            return mx::reshape(rt::cuda_qmv_rows(mx::reshape(x, {int(x.size()) / H, H}, *s_), q.weight, q.scales,
                                                 q.biases, q.bits, *s_),
                               to, *s_);
        }
        fail(RT_INTERNAL, Diag("mlx executor: a CUDA product in a build without CUDA"));
    }
    // The first matrix of the checkpoint the exact kernel cannot take, named, or empty. A stacked group's weights are
    // row views of its members, so the members' check covers it.
    std::string exact_refusal() const {
        if (!w_) return "no weights are loaded";
        std::vector<std::pair<std::string, const QLinear*>> all{{"embed_tokens", &w_->embed_tokens}};
        if (w_->lm_head) all.push_back({"lm_head", &*w_->lm_head});
        for (size_t i = 0; i < w_->layers.size(); ++i) {
            const LayerWeights& l = w_->layers[i];
            const std::pair<const char*, const std::optional<QLinear>*> named[] = {
                {"q_proj", &l.q_proj},         {"k_proj", &l.k_proj},       {"v_proj", &l.v_proj},
                {"o_proj", &l.o_proj},         {"in_proj_qkv", &l.in_proj_qkv}, {"in_proj_z", &l.in_proj_z},
                {"in_proj_a", &l.in_proj_a},   {"in_proj_b", &l.in_proj_b}, {"out_proj", &l.out_proj},
                {"ff_gate_proj", &l.ff_gate_proj}, {"ff_up_proj", &l.ff_up_proj}, {"ff_down_proj", &l.ff_down_proj}};
            for (const auto& [n, q] : named)
                if (*q) all.push_back({"layers." + std::to_string(i) + "." + n, &**q});
            if (layers_[i].mlp_kind != RT_MLP_DENSE) return "layers." + std::to_string(i) + ": MoE experts (gather_qmm) have no exact kernel";
        }
        for (const auto& [n, q] : all)
            if (const std::string why = rt::exact_qmv_takes(q->weight, q->scales, q->biases, q->group, q->bits);
                !why.empty())
                return n + ": " + why;
        return "";
    }

    // The members' products from one launch over their stacked weights (packet T-S1a, the fused step).
    std::vector<mx::array> linear_stacked(const mx::array& x, const Stacked& st) const {
        auto y = linear(x, st.cat);
        mx::Shape at;
        int off = 0;
        for (size_t i = 0; i + 1 < st.outs.size(); ++i) at.push_back(off += st.outs[i]);
        return mx::split(y, at, -1, *s_);
    }

    // linear_rows off Metal. MLX's own product takes the rows together and gives each the bits it has alone (scripts/
    // kaggle/row_ops.py on a T4, every product of both checkpoints at 2 to 4 rows); check_linear_widths() holds it to
    // that. Under 8 rows only: from 8 on, MLX's CUDA product leaves the kernel a row alone runs in (qmv) for one with
    // another order of sums (0.32.5, backend/cuda/quantized/quantized.cpp, `M * B < 8`; seen on a T4, 2026-12-23). So
    // 8 rows are two calls of 4, each in the kernel of one row. On CUDA that is for a matrix rt_cuda_rows.h does not
    // have; the others are its launches of up to kCudaRowsMost rows.
    mx::array library_rows(const mx::array& x, const QLinear& q) const {
        const bool ours = cuda_rows(q);
        if (tracing_rows_) ++(ours ? building_.cuda : building_.library);
        const int most = ours ? rt::kCudaRowsMost : 7;
        const auto call = [&](const mx::array& rows) { return ours ? cuda_product(rows, q) : linear(rows, q); };
        const int N = x.shape(0), H = x.shape(-1);
        if (N <= most) return call(x);
        const int calls = (N + most - 1) / most;
        std::vector<mx::array> y;
        for (int c = 0; c < calls; ++c)
            y.push_back(call(mx::slice(x, {N * c / calls, 0, 0}, {N * (c + 1) / calls, 1, H}, *s_)));
        return mx::concatenate(y, 0, *s_);
    }
    // x [N, 1, H], N rows of one or of several sequences: each row's result has the bits linear() gives it alone.
    mx::array linear_rows(const mx::array& x, const QLinear& q) const {
        const int N = x.shape(0), H = x.shape(-1);
        auto flat = mx::reshape(x, {N, H}, *s_);
        // The exact product takes each row on its own already, at any count of rows.
        if (exact_) {
            if (tracing_rows_) ++building_.exact;
            return mx::reshape(linear(flat, q), {N, 1, q.weight.shape(0)}, *s_);
        }
        if (!rt::kMlxMetal) return library_rows(x, q);
        // One launch takes every row: a thread of rt_qmv_rows holds the same state at any row count (rt_qmv_rows.h,
        // rebuilt 2026-12-21 for H-ROWS-SPILL), and each row keeps the bits it has alone. Splitting the rows over
        // several launches would be chosen from a measured cost of this kernel by launch width; no such cell exists
        // (ledger row R-042 holds whole passes of the kernel at 659464b, which this one replaced), so the default is
        // one launch.
        // The counts of rows a kernel of their own was measured faster for take that one (rt_qmv_rows_few.h, packet
        // ROWS-FEW). Each row's bits are the same in both, so which one ran changes no reply.
        const bool few = rt::qmv_rows_few_held(q.bits, N) != 0;
        if (tracing_rows_) building_.metal(q.bits, H, q.weight.shape(0), few);
        if (few)
            return mx::reshape(rt_qmv_rows_few(flat, q.weight, q.scales, q.biases, q.bits, *s_),
                               {N, 1, q.weight.shape(0)}, *s_);
        return mx::reshape(rt_qmv_rows(flat, q.weight, q.scales, q.biases, q.bits, *s_),
                           {N, 1, q.weight.shape(0)}, *s_);
    }
    // Empty when the rows pass takes every matrix of the model; otherwise why not, naming the first matrix it does not
    // take (audit 2026-12-28, D3). Until then a model with one such matrix had its rows pass turned off with no word,
    // and every sequence of a multi-stream step ran alone under a kernel registry that had bound the row kernel.
    std::string rows_refusal() const {
        struct Named { std::string name; const QLinear* q; };
        std::vector<Named> all{{"embed_tokens", &w_->embed_tokens}};
        if (w_->lm_head) all.push_back({"lm_head", &*w_->lm_head});
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (layers_[i].mlp_kind != RT_MLP_DENSE)
                return "layer " + std::to_string(i) + ": the feed-forward is not dense (mlp_kind=" +
                       std::to_string(layers_[i].mlp_kind) + "); the rows pass computes a dense one only";
            const LayerWeights& l = w_->layers[i];
            const std::pair<const char*, const std::optional<QLinear>*> named[] = {
                {"q_proj", &l.q_proj},           {"k_proj", &l.k_proj},         {"v_proj", &l.v_proj},
                {"o_proj", &l.o_proj},           {"in_proj_qkv", &l.in_proj_qkv}, {"in_proj_z", &l.in_proj_z},
                {"in_proj_a", &l.in_proj_a},     {"in_proj_b", &l.in_proj_b},   {"out_proj", &l.out_proj},
                {"ff_gate_proj", &l.ff_gate_proj}, {"ff_up_proj", &l.ff_up_proj}, {"ff_down_proj", &l.ff_down_proj}};
            for (const auto& [name, q] : named)
                if (*q) all.push_back({"layers." + std::to_string(i) + "." + name, &**q});
        }
        if (!rt::kMlxMetal) return "";  // off Metal the rows pass is MLX's own product: it takes any matrix
        for (const Named& n : all) {
            if (rt_qmv_rows_takes(n.q->scales, n.q->group, n.q->bits)) continue;
            const mx::array& sc = n.q->scales;
            std::string why = "matrix " + n.name + " (group=" + std::to_string(n.q->group) +
                              ", bits=" + std::to_string(n.q->bits) + ", scales_ndim=" + std::to_string(sc.ndim());
            if (sc.ndim() == 2) {
                const long long out = sc.shape(0), cols = static_cast<long long>(sc.shape(1)) * n.q->group;
                why += ", out=" + std::to_string(out) + ", cols=" + std::to_string(cols);
                std::string offsets = qmv_rows_offsets_refusal(kQmvRowsMax, cols, out, n.q->bits);
                if (!offsets.empty()) why += ", " + offsets;
            }
            return why + "): the row kernel takes group 64, 4 or 8 bits, cols a multiple of 512 and out a multiple "
                         "of 8, within 32-bit offsets";
        }
        return "";
    }

    mx::array rms(const mx::array& x, const mx::array& weight) const {
        return mx::fast::rms_norm(x, weight, cfg_.norm_eps, *s_);
    }

    // RT_MATH_PINNED takes rt_pmath's ops (rt_pmath_mlx.h) in place of the compiled library ones.
    mx::array silu(const mx::array& x) const {
        if (!pinned_) return c_silu_({x})[0];
        ++pinned_nodes_;
        return rt::pinned_silu(x, *s_);
    }
    mx::array swiglu(const mx::array& gate, const mx::array& up) const {
        if (!pinned_) return c_swiglu_({gate, up})[0];
        ++pinned_nodes_;
        return rt::pinned_swiglu(gate, up, *s_);
    }
    mx::array sig_mul(const mx::array& x, const mx::array& gate) const {
        if (!pinned_) return c_sig_mul_({x, gate})[0];
        ++pinned_nodes_;
        return rt::pinned_sig_mul(x, gate, *s_);
    }
    // The gated-delta gates {g float32, beta bfloat16} of a, b [.., Hv].
    std::vector<mx::array> gd_gates(const mx::array& a, const mx::array& b, const LayerWeights& lw) const {
        if (!pinned_) return c_gd_gates_({a, b, *lw.dt_bias, *lw.A_log});
        ++pinned_nodes_;
        return rt::pinned_gd_gates(a, b, *lw.dt_bias, *lw.A_log, *s_);
    }

    // x [1, L, H] bf16
    mx::array embed(const std::vector<uint32_t>& tokens) const {
        return embed(mx::array(tokens.begin(), mx::Shape{int(tokens.size())}, mx::uint32));
    }
    mx::array embed(const mx::array& ids) const {
        const QLinear& e = w_->embed_tokens;
        auto rows = mx::take(e.weight, ids, 0, *s_);
        auto sc = mx::take(e.scales, ids, 0, *s_);
        auto bi = mx::take(e.biases, ids, 0, *s_);
        auto x = mx::dequantize(rows, sc, bi, e.group, e.bits, "affine", {}, mx::bfloat16, *s_);
        return mx::reshape(x, {1, int(ids.size()), hidden_}, *s_);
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
        auto gates = mx::softmax(linear(x, *lw.gate), -1, true, *s_);                         // [1,1,E]
        auto inds = mx::slice(mx::argpartition(gates, E - k, -1, *s_), {0, 0, E - k}, {1, 1, E}, *s_);  // [1,1,k]
        auto scores = mx::take_along_axis(gates, inds, -1, *s_);                              // [1,1,k]
        if (cfg_.moe_norm_topk_prob) scores = c_div_({scores, mx::sum(scores, -1, true, *s_)})[0];
        const std::optional<mx::array> lhs_x = index_const(inds.shape(), false);
        const std::optional<mx::array> lhs_a = index_const(inds.shape(), true);
        auto up = switch_linear(x, inds, *lw.switch_up_proj, false, lhs_x);                    // [1,1,k,1,I]
        auto gate = switch_linear(x, inds, *lw.switch_gate_proj, false, lhs_x);
        auto y = switch_linear(swiglu(gate, up), inds, *lw.switch_down_proj, false, lhs_a);    // [1,1,k,1,H]
        y = c_moe_comb_({y, scores})[0];
        y = mx::sum(y, std::vector<int>{2, 3}, false, *s_);                                   // [1,1,H]
        if (lw.shared_gate_proj) {
            auto sh = linear(swiglu(linear(x, *lw.shared_gate_proj), linear(x, *lw.shared_up_proj)),
                             *lw.shared_down_proj);
            auto g = linear(x, *lw.shared_expert_gate);
            // residual + (routed + sigmoid(g) * shared) as one fused elementwise op; every intermediate stays in
            // bf16 exactly as in the three separate ops (sig_mul, add, residual add).
            // the pinned form keeps the compiled tail's order: resid + (y + sh * sigmoid(g))
            if (resid) return pinned_ ? mx::add(*resid, mx::add(y, sig_mul(sh, g), *s_), *s_)
                                      : c_moe_tail_({sh, g, y, *resid})[0];
            return mx::add(y, sig_mul(sh, g), *s_);
        }
        (void)H;
        return resid ? mx::add(*resid, y, *s_) : y;
    }

    // Model-agnostic MoE + SwitchGLU (sort when >= 64 selections). x [1, L, H].
    mx::array moe(const mx::array& x, const LayerWeights& lw) const {
        if (x.shape(1) == 1 && !moe_general_) return moe_decode(x, lw);
        const int L = x.shape(1), H = hidden_, E = int(cfg_.moe_experts), k = int(cfg_.moe_top_k);
        auto flat = mx::reshape(x, {L, H}, *s_);
        auto gates = mx::softmax(linear(flat, *lw.gate), -1, true, *s_);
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
        auto up = switch_linear(xe, idx, *lw.switch_up_proj, sort);
        auto gate = switch_linear(xe, idx, *lw.switch_gate_proj, sort);
        auto y = switch_linear(swiglu(gate, up), idx, *lw.switch_down_proj, sort);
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

    // NEW CODE, not from the source. Dense SwiGLU feed-forward on x [1, L, H]:
    // down_proj(silu(gate_proj(x)) * up_proj(x)), the form of Qwen3NextMLP in mlx-lm 0.32.2 qwen3_next.py.
    // Same kernels as the shared expert of the MoE path above (linear, swiglu, linear).
    mx::array dense(const mx::array& x, const LayerWeights& lw) const {
        if (fused_ && lw.st_ffn) {
            const auto gu = linear_stacked(x, *lw.st_ffn);
            return linear(swiglu(gu[0], gu[1]), *lw.ff_down_proj);
        }
        return linear(swiglu(linear(x, *lw.ff_gate_proj), linear(x, *lw.ff_up_proj)), *lw.ff_down_proj);
    }

    mx::array sdpa(const mx::array& q, const mx::array& k, const mx::array& v, float scale, const char* mask) const {
#if defined(MLX_VERSION_NUMERIC) && MLX_VERSION_NUMERIC >= 32005
        return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask, std::nullopt, std::nullopt, false, *s_);
#else
        return mx::fast::scaled_dot_product_attention(q, k, v, scale, mask, std::nullopt, std::nullopt, false, *s_);
#endif
    }

    // Full attention. x [1, L, H]. Context is either past_k/past_v [1, Hkv, C, D] (gathered), or kv_pool with
    // block_table_u32 (paged kernel, single-token steps only).
    mx::array attention(const mx::array& x, uint32_t li, uint32_t ctx, const std::optional<mx::array>& past_k,
                        const std::optional<mx::array>& past_v, const mx::array* kv_pool,
                        const mx::array* block_table_u32, uint64_t kv_base,
                        mx::array& new_k, mx::array& new_v, const mx::array* pend_k = nullptr,
                        const mx::array* pend_v = nullptr, const mx::array* pos_in = nullptr,
                        const mx::array* n_ctx_in = nullptr) const {
        // pend_k/pend_v [1, Hkv, 1, D]: the row of token `ctx`, computed by the step before and not yet written to
        // the pool (K-11 arm (a)). This step's own rows then start one position later.
        const int pos = int(ctx) + (pend_k ? pend_k->shape(2) : 0);
        const rt_layer_desc& Ld = layers_[li];
        const LayerWeights& lw = w_->layers[li];
        const int L = x.shape(1), Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
        std::optional<std::vector<mx::array>> st;
        if (fused_ && lw.st_attn) st = linear_stacked(x, *lw.st_attn);
        auto qp = st ? (*st)[0] : linear(x, *lw.q_proj);
        mx::array q = qp, gate = qp;
        if (cfg_.attn_output_gate) {
            auto parts = mx::split(mx::reshape(qp, {1, L, Hq, 2 * D}, *s_), 2, -1, *s_);
            q = parts[0];
            gate = mx::reshape(parts[1], {1, L, Hq * D}, *s_);
        } else {
            q = mx::reshape(qp, {1, L, Hq, D}, *s_);
        }
        auto k = mx::reshape(st ? (*st)[1] : linear(x, *lw.k_proj), {1, L, Hkv, D}, *s_);
        auto v = mx::reshape(st ? (*st)[2] : linear(x, *lw.v_proj), {1, L, Hkv, D}, *s_);
        if (cfg_.attn_qk_norm) {
            q = rms(q, *lw.q_norm);
            k = rms(k, *lw.k_norm);
        }
        // Paged single-token decode: with L == 1 the head-major view [Hq, 1, D] is a plain reshape of [1, 1, Hq, D]
        // (same element order as transpose + reshape), so q goes to rope and the paged kernel without extra views.
        const bool paged_dec = kv_pool && block_table_u32;
        if (paged_dec && L != 1)
            fail(RT_INTERNAL, Diag("mlx executor: the paged kernel was routed a multi-token step").kv("layer", li).kv("rows", L));
        q = paged_dec ? mx::reshape(q, {Hq, 1, D}, *s_) : mx::transpose(q, {0, 2, 1, 3}, *s_);
        k = mx::transpose(k, {0, 2, 1, 3}, *s_);
        v = mx::transpose(v, {0, 2, 1, 3}, *s_);
        // Packet T-S1a: in a step program the position is an input array, so one trace serves every position. MLX's
        // RoPE with an offset array gives the scalar call's bits (checked on the CPU build; the M1 checks Metal).
        if (pos_in) {
            q = mx::fast::rope(q, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, *pos_in, std::nullopt, *s_);
            k = mx::fast::rope(k, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, *pos_in, std::nullopt, *s_);
        } else {
            q = mx::fast::rope(q, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, pos, std::nullopt, *s_);
            k = mx::fast::rope(k, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, pos, std::nullopt, *s_);
        }
        new_k = k;
        new_v = v;
        if (pend_k) {
            k = mx::concatenate({*pend_k, k}, 2, *s_);
            v = mx::concatenate({*pend_v, v}, 2, *s_);
        }
        const int n_new = k.shape(2);
        mx::array y = q;
        if (paged_dec) {
            // The paged kernel (rt_paged_sdpa.h): MLX's vector attention kernels reading the page pool through the
            // block table. S5: a shape it does not have is refused; nothing else is run in its place.
            const auto sel = rt::paged_sdpa_select(arch_, int(ctx) + n_new, Hq, Hkv, L, D);
            if (sel.kind == rt::PagedSdpaSelect::kUnsupported)
                fail(RT_UNSUPPORTED, Diag("mlx executor: attn_read PAGED_DECODE has no kernel for this step")
                                         .kv("layer", li)
                                         .kv("keys", uint32_t(int(ctx) + n_new))
                                         .kv("q_heads", Hq)
                                         .kv("kv_heads", Hkv)
                                         .kv("head_dim", D)
                                         .kv("gpu_architecture", arch_.empty() ? std::string("unknown") : arch_));
            const rt::PagedKvView view{kv_pool, block_table_u32, ctx, layout_.page_tokens,
                                       uint32_t(layout_.page_floats()), uint32_t(kv_base)};
            auto kr = mx::reshape(k, {Hkv, n_new, D}, *s_);
            auto vr = mx::reshape(v, {Hkv, n_new, D}, *s_);
            auto o = rt::paged_sdpa(q, kr, vr, view, Ld.attn_scale, sel, *s_, n_ctx_in);
            y = mx::reshape(o, {1, 1, Hq * D}, *s_);
        } else {
            auto keys = past_k ? mx::concatenate({*past_k, k}, 2, *s_) : k;
            auto vals = past_v ? mx::concatenate({*past_v, v}, 2, *s_) : v;
            y = sdpa(q, keys, vals, Ld.attn_scale, L > 1 ? "causal" : "");
            y = mx::reshape(mx::transpose(y, {0, 2, 1, 3}, *s_), {1, L, Hq * D}, *s_);
        }
        if (cfg_.attn_output_gate) y = sig_mul(y, gate);
        return linear(y, *lw.o_proj);
    }

    // The recurrence's inputs, one token a row: q, k [N, 1, Hk, Dk], v [N, 1, Hv, Dv], g, beta [N, 1, Hv].
    struct GdInputs { mx::array q, k, v, g, beta; };
    // Packet STATE-ADD. What the recurrence takes of one token besides the state, but for q, which reads the state after
    // the update: the arrays of the pass that made them, of which a sequence's are row `row`.
    struct GdAdded { mx::array k, v, g, beta; int row = 0; };

    // Gated Delta Net. conv [1, K-1, cd], state [1, Hv, Dv, Dk] in; updated out. With one token, `added`
    // gets what it adds.
    mx::array gated_delta(const mx::array& x, uint32_t li, mx::array& conv, mx::array& state,
                          std::optional<GdAdded>* added = nullptr) const {
        const LayerWeights& lw = w_->layers[li];
        const int L = x.shape(1), Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads),
                  Dk = int(cfg_.gd_key_dim), Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        const int kd = Hk * Dk, cd = 2 * kd + Hv * Dv;
        std::optional<std::vector<mx::array>> st;
        if (fused_ && lw.st_gd) st = linear_stacked(x, *lw.st_gd);
        auto qkv = st ? (*st)[0] : linear(x, *lw.in_proj_qkv);
        // [1, L, Hv*Dv]; the gated norm output is reshaped to match (one view node)
        auto z = st ? (*st)[1] : linear(x, *lw.in_proj_z);
        auto b = st ? (*st)[2] : linear(x, *lw.in_proj_b);
        auto a = st ? (*st)[3] : linear(x, *lw.in_proj_a);
        auto conv_in = mx::concatenate({conv, qkv}, 1, *s_);
        conv = mx::slice(conv_in, {0, L, 0}, {1, L + K - 1, cd}, *s_);
        auto conv_out = silu(L == 1 ? conv_rows(conv_in, *lw.conv1d_w, cd)
                                    : mx::conv1d(conv_in, *lw.conv1d_w, 1, 0, 1, cd, *s_));
        auto parts = mx::split(conv_out, mx::Shape{kd, 2 * kd}, -1, *s_);
        auto q = mx::reshape(parts[0], {1, L, Hk, Dk}, *s_);
        auto k = mx::reshape(parts[1], {1, L, Hk, Dk}, *s_);
        auto v = mx::reshape(parts[2], {1, L, Hv, Dv}, *s_);
        q = c_scale_({mx::fast::rms_norm(q, std::nullopt, gd_rms_eps_, *s_), *gd_q_scale_})[0];
        k = c_scale_({mx::fast::rms_norm(k, std::nullopt, gd_rms_eps_, *s_), *gd_inv_scale_})[0];
        auto gb = gd_gates(a, b, lw);
        if (added && L == 1) added->emplace(GdAdded{k, v, gb[0], gb[1]});
        auto res = recur({q, k, v, gb[0], gb[1]}, state);
        state = res[1];
        auto o = swiglu(z, mx::reshape(rms(res[0], *lw.gd_norm), {1, L, Hv * Dv}, *s_));
        return linear(o, *lw.out_proj);
    }

    using GdIn = GdInputs;  // one row's, as RT_GDN_VERIFY_REPLAY keeps them
    // A verify pass's rows of one layer as RT_GDN_VERIFY_REPLAY keeps them.
    struct GdRows {
        uint32_t layer = 0;
        mx::array state0 = mx::array(0.0f);  // [1, Hv, Dv, Dk] before row 0
        std::vector<GdIn> rows;               // row r's update inputs
        std::vector<mx::array> convs;         // the conv window after row r
    };
    // The recurrence: its output, then the state after its last token. On CUDA a single token runs the kernel of a pass's
    // tokens (packet ROWS-CUDA), several run MLX's, as elsewhere. Every update of one token comes through here, whatever
    // runs beside it, so gd_one_ changes all of them or none.
    std::vector<mx::array> recur(const GdInputs& in, const mx::array& state) const {
        if constexpr (rt::kMlxCuda)
            if (in.q.shape(1) == 1 && cuda_recurs()) return rt::cuda_gdn_rows(in.q, in.k, in.v, in.g, in.beta, state, *s_);
        if (gd_one_ && in.q.shape(1) == 1) return rt::gdn_one(in.q, in.k, in.v, in.g, in.beta, state, *s_);
        return mx::fast::gated_delta_update(in.q, in.k, in.v, in.g, in.beta, state, std::nullopt, *s_);
    }
    bool cuda_recurs() const {
        return rt::kMlxCuda && rt::cuda_gdn_takes(int(cfg_.gd_key_heads), int(cfg_.gd_value_heads), int(cfg_.gd_key_dim),
                                                  int(cfg_.gd_value_dim));
    }
    // gated_delta for one token of each of N sequences, one call of the recurrence for all (packet GDB). x [N, 1, H],
    // conv [N, K-1, cd], state [N, Hv, Dv, Dk], row r of each being sequence r's. MLX's kernel gives each (row, head)
    // threads of its own that read nothing of another; take_kernel_answer checks the bits at every width.
    mx::array gated_delta_rows(const mx::array& x, uint32_t li, mx::array& conv, mx::array& state,
                               std::optional<GdAdded>* added = nullptr) const {
        const int N = x.shape(0), K = int(cfg_.gd_conv_kernel);
        auto conv_in = mx::concatenate({conv, linear_rows(x, *w_->layers[li].in_proj_qkv)}, 1, *s_);
        conv = mx::slice(conv_in, {0, 1, 0}, {N, K, conv_in.shape(2)}, *s_);
        return gated_delta_windows(x, li, conv_in, [&](const GdInputs& in) {
            if (added) added->emplace(GdAdded{in.k, in.v, in.g, in.beta});
            auto res = recur(in, state);
            state = res[1];
            return res[0];
        });
    }
    // gated_delta for M tokens of one sequence, each row as a single step. x [M, 1, H], conv [1, K-1, cd] and state
    // [1, Hv, Dv, Dk] before row 0; convs[r] and states[r] are the two after row r.
    mx::array gated_delta_verify(const mx::array& x, uint32_t li, const mx::array& conv, mx::array state,
                                 std::vector<mx::array>& convs, std::vector<mx::array>& states) const {
        const int M = x.shape(0), K = int(cfg_.gd_conv_kernel);
        auto qkv = linear_rows(x, *w_->layers[li].in_proj_qkv);
        const int cd = qkv.shape(2);
        auto line = mx::concatenate({conv, mx::reshape(qkv, {1, M, cd}, *s_)}, 1, *s_);
        for (int r = 0; r < M; ++r) convs.push_back(mx::slice(line, {0, r + 1, 0}, {1, r + K, cd}, *s_));
        return gated_delta_windows(x, li, windows_of(line, M), [&](const GdInputs& in) {
            if constexpr (rt::kMlxCuda)
                if (cuda_recurs()) {
                    static_assert(rt::kCudaTokensMost > int(kMaxDrafts));
                    auto line_of = [&](const mx::array& a) {  // [M, 1, ..] as the M tokens of one sequence
                        mx::Shape to = a.shape();
                        std::swap(to[0], to[1]);
                        return mx::reshape(a, to, *s_);
                    };
                    auto res = rt::cuda_gdn_rows(line_of(in.q), line_of(in.k), line_of(in.v), line_of(in.g),
                                                 line_of(in.beta), state, *s_);
                    states.assign(res.begin() + 1, res.end());
                    return line_of(res[0]);
                }
            // MLX's kernel leaves the state of a call's last token alone, and each row starts from the state the row
            // before it left: a call for each.
            std::vector<mx::array> y;
            for (int r = 0; r < M; ++r) {
                auto res = recur({row_of(in.q, r), row_of(in.k, r), row_of(in.v, r), row_of(in.g, r), row_of(in.beta, r)},
                                 r == 0 ? state : states[size_t(r - 1)]);
                y.push_back(res[0]);
                states.push_back(res[1]);
            }
            return mx::concatenate(y, 0, *s_);
        });
    }
    // gated_delta_verify for RT_GDN_VERIFY_REPLAY (packet GDN-REPLAY, ONE_MIND 3.4.5.6): the same rows, the same
    // single-step updates in the same order, but no row's state is kept. rp gets what a replay of rows 0..a needs:
    // the state before row 0 and, per row, the inputs of its update and the conv window after it. The update reads
    // nothing else, so rp's replay of rows 0..a gives the bits row a's state had in this pass.
    mx::array gated_delta_verify_replay(const mx::array& x, uint32_t li, const mx::array& conv, const mx::array& state,
                                        GdRows& rp) const {
        const int M = x.shape(0), K = int(cfg_.gd_conv_kernel);
        auto qkv = linear_rows(x, *w_->layers[li].in_proj_qkv);
        const int cd = qkv.shape(2);
        auto line = mx::concatenate({conv, mx::reshape(qkv, {1, M, cd}, *s_)}, 1, *s_);
        for (int r = 0; r < M; ++r) rp.convs.push_back(mx::slice(line, {0, r + 1, 0}, {1, r + K, cd}, *s_));
        rp.layer = li;
        rp.state0 = state;
        // The same single-step updates in the same order as gated_delta_verify; only the latest row's state is
        // referenced, each row's inputs are kept.
        return gated_delta_windows(x, li, windows_of(line, M), [&](const GdInputs& in) {
            std::vector<mx::array> y;
            mx::array running = state;
            for (int r = 0; r < M; ++r) {
                GdIn gi{row_of(in.q, r), row_of(in.k, r), row_of(in.v, r), row_of(in.g, r), row_of(in.beta, r)};
                auto res = recur(gi, running);
                rp.rows.push_back(std::move(gi));
                y.push_back(res[0]);
                running = res[1];
            }
            return mx::concatenate(y, 0, *s_);
        });
    }
    // What the convolution of M tokens of one sequence reads, line being [1, M + K - 1, cd]: on CUDA the line, whose
    // windows the kernel finds itself, else a window [M, K, cd] for each.
    mx::array windows_of(const mx::array& line, int M) const {
        if (rt::kMlxCuda) return line;
        const int K = int(cfg_.gd_conv_kernel);
        std::vector<mx::array> windows;
        for (int r = 0; r < M; ++r) windows.push_back(mx::slice(line, {0, r, 0}, {1, r + K, line.shape(2)}, *s_));
        return mx::concatenate(windows, 0, *s_);
    }
    // The depthwise convolution of N tokens, over windows [N, K, cd] or, on CUDA, over windows_of's line: one launch of
    // rt_cuda_rows.h there, which gives a token the bits it has alone. MLX's CUDA convolution leaves other bits in
    // a row when rows share the call (scripts/kaggle/row_ops.py on a T4: 1 to 4 values a run, every other operation of
    // the pass equal), so off Metal, without that kernel, each row is the call its own step makes.
    mx::array conv_rows(const mx::array& conv_in, const mx::array& weight, int groups) const {
        if constexpr (rt::kMlxCuda)
            return rt::cuda_conv_rows(conv_in, weight, conv_in.shape(0) * (conv_in.shape(1) - weight.shape(1) + 1), *s_);
        auto one = [&](const mx::array& w) { return mx::conv1d(w, weight, 1, 0, 1, groups, *s_); };
        if (rt::kMlxMetal || conv_in.shape(0) == 1) return one(conv_in);
        std::vector<mx::array> y;
        for (int r = 0; r < conv_in.shape(0); ++r) y.push_back(one(row_of(conv_in, r)));
        return mx::concatenate(y, 0, *s_);
    }
    // The rest of both: conv_in is what conv_rows takes for the N rows, update(GdInputs) the recurrence's output
    // [N, 1, Hv, Dv], its states kept by the caller.
    template <class Update>
    mx::array gated_delta_windows(const mx::array& x, uint32_t li, const mx::array& conv_in, Update&& update) const {
        const LayerWeights& lw = w_->layers[li];
        const int N = x.shape(0), Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads),
                  Dk = int(cfg_.gd_key_dim), Dv = int(cfg_.gd_value_dim);
        const int kd = Hk * Dk, cd = 2 * kd + Hv * Dv;
        auto z = linear_rows(x, *lw.in_proj_z);
        auto b = linear_rows(x, *lw.in_proj_b);
        auto a = linear_rows(x, *lw.in_proj_a);
        auto conv_out = silu(conv_rows(conv_in, *lw.conv1d_w, cd));
        auto parts = mx::split(conv_out, mx::Shape{kd, 2 * kd}, -1, *s_);
        auto q = mx::reshape(parts[0], {N, 1, Hk, Dk}, *s_);
        auto k = mx::reshape(parts[1], {N, 1, Hk, Dk}, *s_);
        auto v = mx::reshape(parts[2], {N, 1, Hv, Dv}, *s_);
        q = c_scale_({mx::fast::rms_norm(q, std::nullopt, gd_rms_eps_, *s_), *gd_q_scale_})[0];
        k = c_scale_({mx::fast::rms_norm(k, std::nullopt, gd_rms_eps_, *s_), *gd_inv_scale_})[0];
        auto gb = gd_gates(a, b, lw);
        auto o = swiglu(z, mx::reshape(rms(update(GdInputs{q, k, v, gb[0], gb[1]}), *lw.gd_norm), {N, 1, Hv * Dv}, *s_));
        return linear_rows(o, *lw.out_proj);
    }

    // N sequences' arrays of one kind ([1, ..] each, their recurrent states for one) as one [N, ..]. When they are the rows of one pass, all of them and in order, that is the
    // pass's own output and nothing is copied: so in steady decode. Else they are copied side by side, once.
    // Sets `joined` in that case.
    mx::array states_of_pass(const std::vector<mx::array>& states, const std::vector<const StateRow*>& at,
                             bool& joined) const {
        bool whole = at[0] && at[0]->pass.shape(0) == int(at.size());
        for (size_t i = 0; whole && i < at.size(); ++i)
            whole = at[i] && at[i]->row == int(i) && at[i]->pass.id() == at[0]->pass.id();
        joined = joined || !whole;
        return whole ? at[0]->pass : mx::concatenate(states, 0, *s_);
    }

    // [rows, vocab] logits to [rows] bool: true where the whole row is finite (StepGraph::finite).
    mx::array rows_finite(const mx::array& logits) const {
        return mx::all(mx::isfinite(logits, *s_), -1, false, *s_);
    }
    // Row r of the first axis, the axis kept.
    mx::array row_of(const mx::array& a, int r) const {
        mx::Shape from(a.ndim(), 0), to = a.shape();
        from[0] = r;
        to[0] = r + 1;
        return mx::slice(a, from, to, *s_);
    }

    // `k_in`, `v_in`: the rows of the pass that made k and v, which are one of them each (packet ATT); unset for a
    // sequence's own step.
    struct KvOut { uint32_t layer; mx::array k, v; std::optional<StateRow> k_in = {}, v_in = {}; };
    // `in`, `conv_in`: the states and the convolution windows of the pass that made `state` and `conv`, which are one
    // row of each (packet GDB); unset for a sequence's own step.
    // `added`: what the step's one token added to `state` (packet STATE-ADD); to `conv` it added the last row.
    struct StOut {
        uint32_t layer;
        mx::array conv, state;
        std::optional<StateRow> in, conv_in = {};
        std::optional<GdAdded> added = {};
    };
    // The graph of one step, built and not evaluated. outs[0] is the token (greedy on the GPU) or the logits.
    struct StepGraph {
        std::vector<KvOut> kv_out;
        std::vector<StOut> st_out;
        std::vector<std::vector<StOut>> st_rows;  // a verify pass: [r] is what st_out would be after row r
        std::vector<GdRows> gd_rows;  // a verify pass under RT_GDN_VERIFY_REPLAY: no row's state, its inputs instead
        std::vector<mx::array> outs;
        // Set when outs[0] is the token picked on the GPU: one bool a row, true where every logit of the row is
        // finite. An argmax over a row holding NaN or Inf is a token like any other, so the host could not tell; this
        // is evaluated with the step (push_state puts it last in outs) and commit() refuses a row that is false
        // (outside audit 2026-12-19 and the necessity check beside it, ONE_MIND.md 8.4.21).
        std::optional<mx::array> finite;
        std::optional<mx::array> hidden;  // emit_logits 2: the final-norm row the logits were read from, float32
        // emit_logits 3 (packet TC-1): for each layer in order, the final row's feed-forward input (after the
        // post-attention norm) and output (before the residual add), each hidden_size float32.
        std::vector<mx::array> ff_rows;
        // rt_engine_set_tops, when outs[0] is the token picked on the GPU: the rows it was picked from, [rows, vocab],
        // and the log of each row's sum of exponentials.
        std::optional<mx::array> ranked, lse;
        double gather_ms = 0.0, state_ms = 0.0;
        uint32_t attn_paged = 0, attn_gather = 0;  // attention read counts
        void push_state() {
            for (auto& o : kv_out) {
                outs.push_back(o.k);
                outs.push_back(o.v);
                for (const auto* in : {&o.k_in, &o.v_in})
                    if (*in && (*in)->row == 0) outs.push_back((*in)->pass);
            }
            for (auto& o : st_out) {
                outs.push_back(o.conv);
                outs.push_back(o.state);
                for (const auto* in : {&o.in, &o.conv_in})
                    if (*in && (*in)->row == 0) outs.push_back((*in)->pass);
                if (o.added && o.added->row == 0)
                    for (const mx::array* a : {&o.added->k, &o.added->v, &o.added->g, &o.added->beta}) outs.push_back(*a);
            }
            for (auto& row : st_rows)
                for (auto& o : row) { outs.push_back(o.conv); outs.push_back(o.state); }
            for (auto& l : gd_rows) {
                outs.push_back(l.state0);
                for (auto& gi : l.rows)
                    for (const mx::array* a : {&gi.q, &gi.k, &gi.v, &gi.g, &gi.beta}) outs.push_back(*a);
                for (auto& c : l.convs) outs.push_back(c);
            }
            if (finite) outs.push_back(*finite);
            if (ranked) {
                outs.push_back(*ranked);
                outs.push_back(*lse);
            }
        }
    };
    // logits [rows, vocab] kept for commit() to rank on the host.
    void keep_ranks(StepGraph& g, const mx::array& logits) const {
        if (!tops_) return;
        g.ranked = mx::contiguous(logits, false, *s_);
        g.lse = mx::logsumexp(mx::astype(logits, mx::float32, *s_), -1, false, *s_);
    }

    // The attention of a rows pass on Metal (packet ATT): one rotation of q, one of k and one read of the pages for all N
    // sequences. q [N, 1, Hq, D]; k, v [N, 1, Hkv, D]. Row i has the bits of sequence i's own call:
    // check_attention_widths(). Returns [N, 1, Hq * D].
    mx::array attention_streams(const rt_layer_desc& Ld, uint32_t li, const KvSlot& slot, const mx::array& q,
                                const mx::array& k, const mx::array& v, const std::vector<StepGraph>* prev,
                                PagePool& pages, rt::PagedKvStreams& streams, std::vector<StepGraph>& so) const {
        using clk = std::chrono::steady_clock;
        const auto host_ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        const auto t_in = clk::now();
        const int N = q.shape(0), Hq = q.shape(2), D = q.shape(3), Hkv = k.shape(2), fresh = prev ? 2 : 1;
        std::vector<int32_t> pos;
        for (const uint32_t ctx : streams.ctx) {
            pos.push_back(int32_t(ctx) + fresh - 1);
            const auto sel = rt::paged_sdpa_select(arch_, pos.back() + 1, Hq, Hkv, 1, D);
            if (sel.kind == rt::PagedSdpaSelect::kUnsupported)
                fail(RT_UNSUPPORTED, Diag("mlx executor: attn_read PAGED_DECODE has no kernel for this step")
                                         .kv("layer", li).kv("keys", uint32_t(pos.back() + 1)).kv("q_heads", Hq)
                                         .kv("kv_heads", Hkv).kv("head_dim", D)
                                         .kv("gpu_architecture", arch_.empty() ? std::string("unknown") : arch_));
        }
        // One token a row: swapping its axis with the heads' moves nothing in memory.
        const auto kn = turn_rows(mx::reshape(k, {N, Hkv, 1, D}, *s_), Ld, pos), vn = mx::reshape(v, {N, Hkv, 1, D}, *s_);
        mx::array kr = kn, vr = vn;
        if (prev) {
            const size_t at = so[0].kv_out.size();
            std::vector<mx::array> ks, vs;
            std::vector<const StateRow*> k_at, v_at;
            for (const StepGraph& g : *prev) {
                const KvOut& p = g.kv_out[at];
                ks.push_back(p.k);
                vs.push_back(p.v);
                k_at.push_back(p.k_in ? &*p.k_in : nullptr);
                v_at.push_back(p.v_in ? &*p.v_in : nullptr);
            }
            bool copied = false;
            kr = mx::concatenate({states_of_pass(ks, k_at, copied), kn}, 2, *s_);
            vr = mx::concatenate({states_of_pass(vs, v_at, copied), vn}, 2, *s_);
        }
        streams.pool = &pages.device_array();
        streams.page_tokens = layout_.page_tokens;
        streams.page_floats = uint32_t(layout_.page_floats());
        streams.slot_base = uint32_t(slot.base);
        const mx::array qr = turn_rows(mx::reshape(q, {N, Hq, 1, D}, *s_), Ld, pos);
        const auto t_sdpa = clk::now();
        const auto o = rt::paged_sdpa_streams(qr, kr, vr, streams, Ld.attn_scale, arch_, *s_);
        sdpa_host_ms_ += host_ms(t_sdpa);
        for (int i = 0; i < N; ++i) {
            so[size_t(i)].kv_out.push_back({li, row_of(kn, i), row_of(vn, i), StateRow{kn, i}, StateRow{vn, i}});
            ++so[size_t(i)].attn_paged;
        }
        attn_host_ms_ += host_ms(t_in);
        return mx::reshape(o, {N, 1, Hq * D}, *s_);
    }
    // a [N, H, 1, D], row i turned by position pos[i].
    mx::array turn_rows(const mx::array& a, const rt_layer_desc& Ld, const std::vector<int32_t>& pos) const {
        return mx::fast::rope(a, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f,
                              mx::array(pos.data(), mx::Shape{int(pos.size())}, mx::int32), std::nullopt, *s_);
    }

    // What one sequence's step needs of the plan, checked.
    struct StepIn {
        const rt_seq_plan* plan;
        std::vector<uint32_t> tokens;
        uint32_t ctx;
        const rt_page_ref* blocks;
        bool has_snap_in, gpu_greedy;
    };

    // K-11 arm (a): the step after the last one run, enqueued before that one's token was read. It reads pages
    // [0, ctx) of the pool before the plan that names them arrives; the plan must then name the same ones.
    // One of these a sequence: a pass of several sequences enqueues the next pass the same way (rows ahead).
    struct Ahead {
        uint64_t seq_id;
        uint32_t ctx;
        std::optional<uint32_t> token;  // none until the step before it has been read: nothing can claim it
        std::vector<rt_page_ref> blocks;
        rt_snapshot_ref snap;
        StepGraph graph;
    };
    // ahead_mu_ held, for this one and the next two.
    bool ahead_finished() const {
        for (const Ahead& a : ahead_)
            for (const mx::array& o : a.graph.outs)
                if (!o.is_available()) return false;
        return true;
    }
    void clear_ahead() const {
        ahead_.clear();
        ahead_route_ = {};
        ahead_void_ = false;
    }
    // No plan can use the pass enqueued ahead from here on. Its K/V rows and recurrent state are arrays of its own
    // graph: nothing of it is in a page or a snapshot. It may go on reading pages that the caller now reuses, and what
    // it makes of them is thrown away. So nobody waits for it here: a caller's thread must come back also when the
    // device hangs. The worker waits, at its next step (drop_ahead).
    void void_ahead() const {
        if (ahead_.empty()) return;
        if (!ahead_void_) counts_.dropped += ahead_.size();
        ahead_void_ = true;
        if (ahead_finished()) clear_ahead();
    }
    // The worker's: discards the pass enqueued ahead and waits until the device has done with it, without the lock.
    void drop_ahead() const {
        std::vector<Ahead> gone;
        {
            std::lock_guard<std::mutex> lk(ahead_mu_);
            void_ahead();
            gone.swap(ahead_);
            ahead_route_ = {};
            ahead_void_ = false;
        }
        if (!gone.empty()) mx::synchronize(*s_);
    }
    static bool ahead_is(const Ahead& a, const StepIn& in) {
        const rt_seq_plan& s = *in.plan;
        if (a.seq_id != s.seq_id || a.ctx != s.context_len || a.token != in.tokens[0] ||
            a.blocks.size() > s.block_count || a.snap.index != s.snapshot_in.index ||
            a.snap.generation != s.snapshot_in.generation)
            return false;
        for (size_t b = 0; b < a.blocks.size(); ++b)
            if (a.blocks[b].index != in.blocks[b].index || a.blocks[b].generation != in.blocks[b].generation)
                return false;
        return true;
    }
    // The pass enqueued ahead, in `in`'s order, if it was built for exactly these sequences and each plan is the one it
    // was built for; else it is discarded and the result is empty. Part of a pass is never claimed: which kernels a
    // pass runs depends on how many rows it has, and the receipt names them from the plan. Nothing is held on return.
    std::vector<StepGraph> take_ahead(const std::vector<StepIn>& in, RowRoute* route = nullptr) const {
        std::vector<StepGraph> out;
        {
            std::lock_guard<std::mutex> lk(ahead_mu_);
            std::vector<size_t> at;
            for (const StepIn& s : in)
                for (size_t i = 0; i < ahead_.size(); ++i)
                    if (s.gpu_greedy && ahead_is(ahead_[i], s)) at.push_back(i);
            if (!ahead_void_ && at.size() == in.size() && ahead_.size() == in.size()) {
                for (size_t i : at) out.push_back(std::move(ahead_[i].graph));
                if (route) *route = std::move(ahead_route_);
                counts_.used += at.size();
                clear_ahead();
                return out;
            }
        }
        drop_ahead();
        return out;
    }
    void enqueue_ahead(std::vector<StepGraph>& next) const {
        std::vector<mx::array> outs;
        for (const StepGraph& g : next) outs.insert(outs.end(), g.outs.begin(), g.outs.end());
        mx::async_eval(outs);
#ifdef RT_TESTING
        // One output more, behind the test's call. (With the call first MLX would hold up this thread instead: with more
        // than ten tasks open in the process it lets nobody evaluate.)
        if (auto* call = g_in_ahead.load(); call && s_->device == mx::Device::cpu) {
            mx::scheduler::enqueue(*s_, call);
            next.back().outs.push_back(mx::negative(mx::astype(next.back().outs[0], mx::int32, *s_), *s_));
            mx::async_eval(next.back().outs.back());
        }
#endif
    }
    // Holds `next`, already enqueued, as the step after the one `in` plans.
    void hold_ahead(const std::vector<StepIn>& in, std::vector<StepGraph> next, RowRoute route = {}) const {
        const uint32_t P = layout_.page_tokens;
        std::lock_guard<std::mutex> lk(ahead_mu_);
        for (size_t i = 0; i < in.size(); ++i) {
            const StepIn& s = in[i];
            ahead_.push_back(Ahead{s.plan->seq_id, s.ctx + 1, std::nullopt,
                                   {s.blocks, s.blocks + (s.ctx + 1 + P - 1) / P}, s.plan->snapshot_out,
                                   std::move(next[i])});
        }
        ahead_route_ = std::move(route);
        counts_.enqueued += in.size();
    }

    // The recurrence runs in float32, as the reference's does (its state starts as float32 zeros and
    // its gates are float32): with bfloat16 gates a decay near 1 has 8 bits and the error grows with
    // the prompt (PR-MLX-1 run 04, p1-1024). The snapshot row is float32 too, so the state crosses
    // steps unrounded (run 05: rounding it to bfloat16 between steps moved the reference itself out of
    // gate 6). The convolution tail is bfloat16 in the graph and is held in the row widened, exactly.
    // Returns {state [1, Hv, Dv, Dk], convolution tail [1, K-1, cd]}; zeros without a snapshot.
    std::pair<mx::array, mx::array> read_state(uint32_t li, const rt_snapshot_ref* snap_in,
                                               const SnapshotStore& snapshots) const {
        const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        const int cd = 2 * Hk * Dk + Hv * Dv;
        if (!snap_in)
            return {mx::zeros({1, Hv, Dv, Dk}, mx::float32, *s_), mx::zeros({1, K - 1, cd}, mx::bfloat16, *s_)};
        if (const HeldState* held = snapshots.held(*snap_in))
            return {held->at(state_off_[li]), held->at(state_off_[li] + uint64_t(Hv) * Dv * Dk)};
        const int row = int(snap_in->index);
        const uint64_t st_at = state_off_[li], cv_at = st_at + uint64_t(Hv) * Dv * Dk, end = cv_at + uint64_t(K - 1) * cd;
        // Packet OWN-STATE. The store is one buffer for every slot, and Metal brings back a whole buffer when a pass
        // names it after a rest: 0.5 to 0.7 s for the one state of 20 MB wanted here (PR-RESTORE-WAIT). So the pass
        // gets this state's bytes as arrays of its own. The row is the host's to read: only the host writes it. With
        // residency off, or content checking on, every step reads the store, which then stays where it is.
        if (snapshots.residency() && !snapshots.content_check()) {
            const float* own = snapshots.data(*snap_in);
            return {mx::array(own + st_at, {1, Hv, Dv, Dk}, mx::float32),
                    mx::astype(mx::array(own + cv_at, {1, K - 1, cd}, mx::float32), mx::bfloat16, *s_)};
        }
        const mx::array& pool = snapshots.device_array();
        return {mx::reshape(mx::slice(pool, {row, int(st_at)}, {row + 1, int(cv_at)}, *s_), {1, Hv, Dv, Dk}, *s_),
                mx::astype(mx::reshape(mx::slice(pool, {row, int(cv_at)}, {row + 1, int(end)}, *s_), {1, K - 1, cd}, *s_),
                           mx::bfloat16, *s_)};
    }

    // read_state in a step program: the row is an input array and the pool an input, so the trace holds no row number.
    // take() of one row then the same column slices: the same copy of the same floats as read_state.
    std::pair<mx::array, mx::array> read_state_at(uint32_t li, const mx::array& pool, const mx::array& row) const {
        const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        const int cd = 2 * Hk * Dk + Hv * Dv;
        const uint64_t st_at = state_off_[li], cv_at = st_at + uint64_t(Hv) * Dv * Dk, end = cv_at + uint64_t(K - 1) * cd;
        const mx::array r = mx::take(pool, row, 0, *s_);  // [1, floats]
        return {mx::reshape(mx::slice(r, {0, int(st_at)}, {1, int(cv_at)}, *s_), {1, Hv, Dv, Dk}, *s_),
                mx::astype(mx::reshape(mx::slice(r, {0, int(cv_at)}, {1, int(end)}, *s_), {1, K - 1, cd}, *s_),
                           mx::bfloat16, *s_)};
    }

    // Packet T-S1a: the inputs of a step program. What the lazy build reads from the host for one step (the position,
    // the snapshot row, the block table, the paged kernel's counts) and the pools it reads are input arrays here, so
    // the traced program holds no value of one step and serves every step of its key (step_key).
    struct ProgIn {
        mx::array pos;                       // int32 [1]: the position of the step's token
        std::optional<mx::array> snap_pool;  // the snapshot pool, with snap_row
        std::optional<mx::array> snap_row;   // int32 [1]: the row the recurrent state is read from
        std::optional<mx::array> kv_pool;    // the K/V page pool, with blocks
        std::optional<mx::array> blocks;     // int32 [pages] (gather read) or uint32 [band] (paged read)
        std::optional<mx::array> n_ctx;      // uint32 [2] = {ctx + 1, ctx}: the paged kernel's counts
    };


    // Rows [0, ctx) of one layer's K and V, [1, Hkv, ctx, D] each, gathered from the pages `table` (int32) names.
    std::pair<mx::array, mx::array> gather_kv(const PagePool& pages, uint64_t base, const mx::array& table, uint32_t ctx,
                                              int Hkv, int D) const {
        const int P = int(layout_.page_tokens), count = int(pages.page_count()), blocks = int(table.size());
        mx::array slot = mx::slice(pages.device_array(), {0, int(base)},
                                   {count, int(base + 2ull * uint64_t(P) * uint64_t(Hkv) * uint64_t(D))}, *s_);
        slot = mx::reshape(slot, {count, 2, P, Hkv, D}, *s_);
        mx::array got = mx::transpose(mx::take(slot, table, 0, *s_), {1, 3, 0, 2, 4}, *s_);
        got = mx::reshape(got, {2, Hkv, blocks * P, D}, *s_);
        return {mx::slice(got, {0, 0, 0, 0}, {1, Hkv, int(ctx), D}, *s_),
                mx::slice(got, {1, 0, 0, 0}, {2, Hkv, int(ctx), D}, *s_)};
    }

    // x [1, L, H] is the embedded input. `ctx` rows are in the pool. With `prev`, the step before this one is still
    // unevaluated: its K/V row is row `ctx`, its recurrent state is this step's, and the snapshot is not read.
    StepGraph build_step(mx::array x, uint32_t ctx, uint32_t L, bool gpu_greedy,
                         const rt_page_ref* blocks, const rt_snapshot_ref* snap_in, PagePool& pages,
                         SnapshotStore& snapshots, const StepGraph* prev, const ProgIn* pin = nullptr,
                         bool tap = false, bool ff_tap = false) const {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const uint32_t P = layout_.page_tokens;
        StepGraph so;
        // S2: the read of past K/V is the setting's rule and nothing else decides it.
        const bool paged_step = attn_read_ == RT_MLX_ATTN_PAGED_DECODE && ctx > 0 && L == 1;
        std::optional<mx::array> idx_arr;
        std::optional<mx::array> block_table_u32;
        if (pin && ctx > 0 && pin->blocks) {
            // Packet T-S1a: the block table is the program's input; `blocks` is not read.
            if (paged_step) block_table_u32.emplace(*pin->blocks);
            else idx_arr.emplace(*pin->blocks);
        } else if (ctx > 0) {
            const uint32_t num_blocks = (ctx + P - 1) / P;
            if (paged_step) {
                std::vector<uint32_t> b_idx(num_blocks);
                for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = blocks[b].index;
                block_table_u32.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::uint32);
            } else {
                std::vector<int32_t> b_idx(num_blocks);
                for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = int32_t(blocks[b].index);
                idx_arr.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::int32);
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
                const bool paged_layer = paged_step;
                std::optional<mx::array> pk, pv;
                if (ctx > 0 && !paged_layer) {
                    const auto tg = clk::now();
                    const mx::array& pool = pin && pin->kv_pool ? *pin->kv_pool : pages.device_array();
                    const uint32_t num_blocks = (ctx + P - 1) / P;
                    if (!idx_arr) {
                        std::vector<int32_t> b_idx(num_blocks);
                        for (uint32_t b = 0; b < num_blocks; ++b) b_idx[b] = int32_t(blocks[b].index);
                        idx_arr.emplace(b_idx.data(), mx::Shape{int(num_blocks)}, mx::int32);
                    }
                    mx::array slot_slice = mx::slice(pool, {0, int(kv_s.base)},
                                                     {pool.shape(0), int(kv_s.base + 2ull * P * Hkv * D)}, *s_);
                    slot_slice = mx::reshape(slot_slice, {pool.shape(0), 2, int(P), Hkv, D}, *s_);
                    mx::array gathered = mx::take(slot_slice, *idx_arr, 0, *s_);
                    gathered = mx::transpose(gathered, {1, 3, 0, 2, 4}, *s_);
                    gathered = mx::reshape(gathered, {2, Hkv, int(num_blocks * P), D}, *s_);
                    pk.emplace(mx::slice(gathered, {0, 0, 0, 0}, {1, Hkv, int(ctx), D}, *s_));
                    pv.emplace(mx::slice(gathered, {1, 0, 0, 0}, {2, Hkv, int(ctx), D}, *s_));
                    so.gather_ms += ms(tg, clk::now());
                }
                if (paged_layer) ++so.attn_paged;
                else ++so.attn_gather;
                mx::array nk = h, nv = h;
                const mx::array* kv_pool = pin && pin->kv_pool ? &*pin->kv_pool : &pages.device_array();
                r = attention(h, li, ctx, pk, pv, paged_layer ? kv_pool : nullptr,
                              paged_layer ? &(*block_table_u32) : nullptr, kv_s.base, nk, nv,
                              prev ? &prev->kv_out[so.kv_out.size()].k : nullptr,
                              prev ? &prev->kv_out[so.kv_out.size()].v : nullptr, pin ? &pin->pos : nullptr,
                              pin && pin->n_ctx ? &*pin->n_ctx : nullptr);
                so.kv_out.push_back({li, nk, nv});
            } else {
                const auto ts = clk::now();
                auto [state, conv] = prev ? std::pair(prev->st_out[so.st_out.size()].state, prev->st_out[so.st_out.size()].conv)
                                     : pin && pin->snap_row ? read_state_at(li, *pin->snap_pool, *pin->snap_row)
                                                            : read_state(li, pin ? nullptr : snap_in, snapshots);
                so.state_ms += ms(ts, clk::now());
                std::optional<GdAdded> added;
                r = gated_delta(h, li, conv, state, &added);
                so.st_out.push_back({li, conv, state, std::nullopt, std::nullopt, std::move(added)});
            }
            x = mx::add(x, r, *s_);
            if (Ld.mlp_kind == RT_MLP_DENSE) {
                auto ff_in = rms(x, lw.post_attn_norm);
                auto ff_out = dense(ff_in, lw);
                if (ff_tap) {
                    // Packet TC-1: the block's input and output on the row the logits are read from. The step's own
                    // arrays are read, so the tap adds no arithmetic to the step.
                    auto row = [&](const mx::array& a) {
                        return mx::contiguous(
                            mx::astype(mx::reshape(mx::slice(a, {0, int(L) - 1, 0}, {1, int(L), hidden_}, *s_),
                                                   {hidden_}, *s_),
                                       mx::float32, *s_),
                            false, *s_);
                    };
                    so.ff_rows.push_back(row(ff_in));
                    so.ff_rows.push_back(row(ff_out));
                }
                x = mx::add(x, ff_out, *s_);
            } else if (L == 1 && !moe_general_) x = moe_decode(rms(x, lw.post_attn_norm), lw, &x);
            else x = mx::add(x, moe(rms(x, lw.post_attn_norm), lw), *s_);
        }
        auto last = mx::slice(rms(x, w_->final_norm), {0, int(L) - 1, 0}, {1, int(L), hidden_}, *s_);
        mx::array logits = linear(last, w_->lm_head ? *w_->lm_head : w_->embed_tokens);
        mx::array flat_logits = mx::reshape(logits, {1, int(vocab_)}, *s_);
        if (gpu_greedy) {
            so.finite = rows_finite(flat_logits);
            keep_ranks(so, flat_logits);
        }
        so.outs.push_back(gpu_greedy
            ? mx::argmax(flat_logits, -1, false, *s_)
            : mx::contiguous(mx::astype(flat_logits, mx::float32, *s_), false, *s_));
        // The row the logits were read from (emit_logits 2, packet DIST-5). Nothing is added to any other step.
        if (tap || ff_tap)
            so.hidden = mx::contiguous(mx::astype(mx::reshape(last, {hidden_}, *s_), mx::float32, *s_), false, *s_);
        so.push_state();
        if (so.hidden) so.outs.push_back(*so.hidden);
        for (const mx::array& r : so.ff_rows) so.outs.push_back(r);
        return so;
    }

    // ---- one token of each of several sequences, in one pass (packet S-7c) --
    // Attention and the recurrence read each sequence's own pages and state, one call a sequence. The matrices, which
    // are what a step reads most of, are read once for all. Returns one graph a sequence, as build_step would.
    // With `prev`, the pass this one follows, still unevaluated and in `in`'s order: each sequence's token is the one
    // prev picks, its K/V row `ctx` and its recurrent state are prev's, and no snapshot is read (build_step's `prev`).
    std::vector<StepGraph> build_rows(const std::vector<StepIn>& in, PagePool& pages, SnapshotStore& snapshots,
                                      const std::vector<StepGraph>* prev) const {
        const int N = int(in.size());
        const uint32_t P = layout_.page_tokens;
        std::vector<StepGraph> so(in.size());
        std::vector<uint32_t> tokens;
        std::vector<mx::array> tables;  // off Metal: the pages each sequence's gather reads
        rt::PagedKvStreams streams;     // on Metal: the same for the one launch
        for (const StepIn& s : in) {
            tokens.push_back(s.tokens[0]);
            std::vector<uint32_t> idx((s.ctx + P - 1) / P);
            for (size_t b = 0; b < idx.size(); ++b) idx[b] = s.blocks[b].index;
            if (!rt::kMlxMetal) tables.emplace_back(idx.data(), mx::Shape{int(idx.size())}, mx::int32);
            streams.block_tables.push_back(std::move(idx));
            streams.ctx.push_back(s.ctx);
        }
        bool joined = false;
        auto picked = [&] {
            std::vector<mx::array> t;
            for (const StepGraph& g : *prev) t.push_back(mx::reshape(g.outs[0], {1}, *s_));
            return mx::concatenate(t, 0, *s_);
        };
        mx::array x = mx::reshape(prev ? embed(picked()) : embed(tokens), {N, 1, hidden_}, *s_);
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            const rt_layer_desc& Ld = layers_[li];
            const LayerWeights& lw = w_->layers[li];
            auto h = rms(x, lw.input_norm);
            mx::array r = h;
            if (Ld.kind == RT_LAYER_FULL_ATTENTION) {
                const KvSlot& kv_s = layout_.slots[uint32_t(layout_.layer_slot[li])];
                const int Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
                auto qp = linear_rows(h, *lw.q_proj);
                mx::array q = qp, gate = qp;
                if (cfg_.attn_output_gate) {
                    auto parts = mx::split(mx::reshape(qp, {N, 1, Hq, 2 * D}, *s_), 2, -1, *s_);
                    q = parts[0];
                    gate = mx::reshape(parts[1], {N, 1, Hq * D}, *s_);
                } else {
                    q = mx::reshape(qp, {N, 1, Hq, D}, *s_);
                }
                auto k = mx::reshape(linear_rows(h, *lw.k_proj), {N, 1, Hkv, D}, *s_);
                auto v = mx::reshape(linear_rows(h, *lw.v_proj), {N, 1, Hkv, D}, *s_);
                if (cfg_.attn_qk_norm) {
                    q = rms(q, *lw.q_norm);
                    k = rms(k, *lw.k_norm);
                }
                // Rows not in the pool: this step's own, after prev's when there is one.
                const int fresh = prev ? 2 : 1;
                if (rt::kMlxMetal) {
                    r = attention_streams(Ld, li, kv_s, q, k, v, prev, pages, streams, so);
                } else {
                    // As attention() reads a gathered past, one sequence a call.
                    std::vector<mx::array> y;
                    for (int i = 0; i < N; ++i) {
                        const int ctx = int(in[size_t(i)].ctx);
                        auto turn = [&](const mx::array& a) {
                            return mx::fast::rope(mx::transpose(row_of(a, i), {0, 2, 1, 3}, *s_), int(Ld.rope_dims), false,
                                                  Ld.rope_theta, 1.0f, ctx + fresh - 1, std::nullopt, *s_);
                        };
                        auto ki = turn(k), vi = mx::transpose(row_of(v, i), {0, 2, 1, 3}, *s_);
                        auto past = gather_kv(pages, kv_s.base, tables[size_t(i)], uint32_t(ctx), Hkv, D);
                        std::vector<mx::array> ks{past.first}, vs{past.second};
                        if (prev) {
                            const KvOut& p = (*prev)[size_t(i)].kv_out[so[size_t(i)].kv_out.size()];
                            ks.push_back(p.k);
                            vs.push_back(p.v);
                        }
                        ks.push_back(ki);
                        vs.push_back(vi);
                        auto o = sdpa(turn(q), mx::concatenate(ks, 2, *s_), mx::concatenate(vs, 2, *s_), Ld.attn_scale, "");
                        y.push_back(mx::reshape(mx::transpose(o, {0, 2, 1, 3}, *s_), {1, 1, Hq * D}, *s_));
                        so[size_t(i)].kv_out.push_back({li, ki, vi});
                        ++so[size_t(i)].attn_gather;
                    }
                    r = mx::concatenate(y, 0, *s_);
                }
                if (cfg_.attn_output_gate) r = sig_mul(r, gate);
                r = linear_rows(r, *lw.o_proj);
            } else {
                std::vector<mx::array> convs, states;
                std::vector<const StateRow*> at, conv_at;  // where each lies, null when it is no pass's row
                for (size_t i = 0; i < in.size(); ++i) {
                    if (prev) {
                        const StOut& p = (*prev)[i].st_out[so[i].st_out.size()];
                        states.push_back(p.state);
                        convs.push_back(p.conv);
                        at.push_back(p.in ? &*p.in : nullptr);
                        conv_at.push_back(p.conv_in ? &*p.conv_in : nullptr);
                        continue;
                    }
                    const StepIn& s = in[i];
                    const rt_snapshot_ref* snap = s.has_snap_in ? &s.plan->snapshot_in : nullptr;
                    auto [state, conv] = read_state(li, snap, snapshots);
                    states.push_back(state);
                    convs.push_back(conv);
                    const HeldState* held = snap ? snapshots.held(*snap) : nullptr;
                    at.push_back(held ? held->row_at(state_off_[li]) : nullptr);
                    conv_at.push_back(held ? held->row_at(state_off_[li] + state.size()) : nullptr);
                }
                mx::array conv = states_of_pass(convs, conv_at, joined);
                mx::array state = states_of_pass(states, at, joined);
                std::optional<GdAdded> added;
                r = gated_delta_rows(h, li, conv, state, &added);
                for (int i = 0; i < N; ++i) {
                    added->row = i;
                    so[size_t(i)].st_out.push_back({li, row_of(conv, i), row_of(state, i), StateRow{state, i},
                                                    StateRow{conv, i}, added});
                }
            }
            x = mx::add(x, r, *s_);
            auto m = rms(x, lw.post_attn_norm);
            x = mx::add(x, linear_rows(swiglu(linear_rows(m, *lw.ff_gate_proj), linear_rows(m, *lw.ff_up_proj)),
                                       *lw.ff_down_proj), *s_);
        }
        auto logits = mx::reshape(linear_rows(rms(x, w_->final_norm), w_->lm_head ? *w_->lm_head : w_->embed_tokens),
                                  {N, int(vocab_)}, *s_);
        auto top = mx::argmax(logits, -1, false, *s_);
        const mx::array fin = rows_finite(logits);
        for (int i = 0; i < N; ++i) {
            StepGraph& g = so[size_t(i)];
            if (in[size_t(i)].gpu_greedy) {
                g.finite = row_of(fin, i);
                keep_ranks(g, row_of(logits, i));
            }
            g.outs.push_back(in[size_t(i)].gpu_greedy
                ? row_of(top, i)
                : mx::contiguous(mx::astype(row_of(logits, i), mx::float32, *s_), false, *s_));
            g.push_state();
        }
        if (joined) ++row_joined_;
        return so;
    }

    // ---- the step's token and its drafts, in one pass (packet U-1) --------
    // M = 1 + drafts rows of one sequence, row i at position ctx + i. Each row is to have the bits of a single step:
    // the matrices go through the row kernel, and attention and the recurrence run once a row, in order, with the
    // kernel a single step takes at that position. Row i reads the K/V of rows 0..i of this pass and the recurrent
    // state row i - 1 left. The state after every row is kept, so a rejection picks one and computes nothing.
    // Off Metal the pool's rows are gathered once for the pass, as a single step gathers them.
    StepGraph build_verify(const StepIn& in, PagePool& pages, SnapshotStore& snapshots) const {
        const int M = int(in.tokens.size());
        const uint32_t P = layout_.page_tokens;
        std::vector<uint32_t> idx((in.ctx + P - 1) / P);
        for (size_t b = 0; b < idx.size(); ++b) idx[b] = in.blocks[b].index;
        const mx::array table(idx.data(), mx::Shape{int(idx.size())}, rt::kMlxMetal ? mx::uint32 : mx::int32);
        StepGraph so;
        const bool replay = gdn_verify_ == RT_GDN_VERIFY_REPLAY;
        if (snapshot_floats_ > 0 && !replay) so.st_rows.resize(size_t(M));
        mx::array x = mx::reshape(embed(in.tokens), {M, 1, hidden_}, *s_);
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            const rt_layer_desc& Ld = layers_[li];
            const LayerWeights& lw = w_->layers[li];
            auto h = rms(x, lw.input_norm);
            mx::array r = h;
            if (Ld.kind == RT_LAYER_FULL_ATTENTION) {
                const KvSlot& kv_s = layout_.slots[uint32_t(layout_.layer_slot[li])];
                const int Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
                auto qp = linear_rows(h, *lw.q_proj);
                mx::array q = qp, gate = qp;
                if (cfg_.attn_output_gate) {
                    auto parts = mx::split(mx::reshape(qp, {M, 1, Hq, 2 * D}, *s_), 2, -1, *s_);
                    q = parts[0];
                    gate = mx::reshape(parts[1], {M, 1, Hq * D}, *s_);
                } else {
                    q = mx::reshape(qp, {M, 1, Hq, D}, *s_);
                }
                auto k = mx::reshape(linear_rows(h, *lw.k_proj), {M, 1, Hkv, D}, *s_);
                auto v = mx::reshape(linear_rows(h, *lw.v_proj), {M, 1, Hkv, D}, *s_);
                if (cfg_.attn_qk_norm) {
                    q = rms(q, *lw.q_norm);
                    k = rms(k, *lw.k_norm);
                }
                const rt::PagedKvView view{&pages.device_array(), &table, in.ctx, P, uint32_t(layout_.page_floats()),
                                           uint32_t(kv_s.base)};
                std::vector<mx::array> y, ks, vs;  // ks, vs: [1, Hkv, 1, D] a row
                std::optional<std::pair<mx::array, mx::array>> past;
                if (!rt::kMlxMetal) past = gather_kv(pages, kv_s.base, table, in.ctx, Hkv, D);
                for (int i = 0; i < M; ++i) {
                    const int pos = int(in.ctx) + i;
                    if (past) {
                        // build_rows's read of one sequence, with this pass's rows before row i after the pool's.
                        auto turn = [&](const mx::array& a) {
                            return mx::fast::rope(mx::transpose(row_of(a, i), {0, 2, 1, 3}, *s_), int(Ld.rope_dims), false,
                                                  Ld.rope_theta, 1.0f, pos, std::nullopt, *s_);
                        };
                        ks.push_back(turn(k));
                        vs.push_back(mx::transpose(row_of(v, i), {0, 2, 1, 3}, *s_));
                        std::vector<mx::array> kr{past->first}, vr{past->second};
                        kr.insert(kr.end(), ks.begin(), ks.end());
                        vr.insert(vr.end(), vs.begin(), vs.end());
                        auto o = sdpa(turn(q), mx::concatenate(kr, 2, *s_), mx::concatenate(vr, 2, *s_), Ld.attn_scale, "");
                        y.push_back(mx::reshape(mx::transpose(o, {0, 2, 1, 3}, *s_), {1, 1, Hq * D}, *s_));
                        continue;
                    }
                    const auto sel = rt::paged_sdpa_select(arch_, pos + 1, Hq, Hkv, 1, D);
                    if (sel.kind == rt::PagedSdpaSelect::kUnsupported)
                        fail(RT_UNSUPPORTED, Diag("mlx executor: attn_read PAGED_DECODE has no kernel for this step")
                                                 .kv("layer", li).kv("keys", uint32_t(pos + 1)).kv("q_heads", Hq)
                                                 .kv("kv_heads", Hkv).kv("head_dim", D)
                                                 .kv("gpu_architecture", arch_.empty() ? std::string("unknown") : arch_));
                    auto turn = [&](const mx::array& a) {
                        return mx::fast::rope(a, int(Ld.rope_dims), false, Ld.rope_theta, 1.0f, pos, std::nullopt, *s_);
                    };
                    auto qi = turn(mx::reshape(row_of(q, i), {Hq, 1, D}, *s_));
                    ks.push_back(turn(mx::transpose(row_of(k, i), {0, 2, 1, 3}, *s_)));
                    vs.push_back(mx::transpose(row_of(v, i), {0, 2, 1, 3}, *s_));
                    auto upto = [&](const std::vector<mx::array>& a) {
                        return mx::reshape(i == 0 ? a[0] : mx::concatenate(a, 2, *s_), {Hkv, i + 1, D}, *s_);
                    };
                    auto o = rt::paged_sdpa(qi, upto(ks), upto(vs), view, Ld.attn_scale, sel, *s_);
                    y.push_back(mx::reshape(o, {1, 1, Hq * D}, *s_));
                }
                so.kv_out.push_back({li, mx::concatenate(ks, 2, *s_), mx::concatenate(vs, 2, *s_)});
                ++(past ? so.attn_gather : so.attn_paged);
                r = mx::concatenate(y, 0, *s_);
                if (cfg_.attn_output_gate) r = sig_mul(r, gate);
                r = linear_rows(r, *lw.o_proj);
            } else {
                auto [state, conv] = read_state(li, in.has_snap_in ? &in.plan->snapshot_in : nullptr, snapshots);
                if (replay) {
                    so.gd_rows.emplace_back();
                    r = gated_delta_verify_replay(h, li, conv, state, so.gd_rows.back());
                } else {
                    std::vector<mx::array> convs, states;
                    r = gated_delta_verify(h, li, conv, state, convs, states);
                    for (int i = 0; i < M; ++i)
                        so.st_rows[size_t(i)].push_back({li, convs[size_t(i)], states[size_t(i)], std::nullopt});
                }
            }
            x = mx::add(x, r, *s_);
            auto m = rms(x, lw.post_attn_norm);
            x = mx::add(x, linear_rows(swiglu(linear_rows(m, *lw.ff_gate_proj), linear_rows(m, *lw.ff_up_proj)),
                                       *lw.ff_down_proj), *s_);
        }
        auto logits = mx::reshape(linear_rows(rms(x, w_->final_norm), w_->lm_head ? *w_->lm_head : w_->embed_tokens),
                                  {M, int(vocab_)}, *s_);
        if (in.gpu_greedy) {
            so.finite = rows_finite(logits);
            keep_ranks(so, logits);
        }
        so.outs.push_back(in.gpu_greedy ? mx::argmax(logits, -1, false, *s_)
                                        : mx::contiguous(mx::astype(logits, mx::float32, *s_), false, *s_));
        so.push_state();
        return so;
    }

    // Whether a sequence's step can be a row of such a pass.
    bool is_row(const rt_seq_plan& s) const {
        return rows_ && s.query_len == 1 && s.context_len > 0 && s.draft_count == 0 &&
               s.emit_logits < 2;
    }

    // The timing of one pass of several rows, filled by run_rows and printed by the caller after the rows' commits
    // (packet GAP-0, throughput gap assessment 2026-12-22): the same split as run_seq's RT_PROFILE line, so a step of
    // N streams can be read as build, encode, GPU wait and write-back. With the next pass enqueued ahead (`ahead`),
    // encode holds this pass's encode (0 when it was enqueued by the step before) plus the next pass's build and
    // encode, and wait is what the host then waited for this pass's outputs.
    struct RowsProfile {
        RowRoute consumed;
        uint64_t next_generation = 0;
        double next_build_ms = 0, next_enqueue_ms = 0;
        double build_ms = 0, encode_ms = 0, wait_ms = 0, host_cpu_ms = 0;
        // Inside build_ms: the host's time in attention_streams over all layers, and of that in paged_sdpa_streams
        // (its checks, block tables, launch groups and pipeline lookups, which every layer repeats).
        double attn_host_ms = 0, sdpa_host_ms = 0;
        size_t graph_nodes = 0;
        uint32_t attn_paged = 0;
        bool ahead = false, hit = false;
    };

    // `whole`: these sequences are the whole plan. Only then is the next pass enqueued ahead, as run_seq does for a
    // plan of one sequence: another sequence's step in the plan would run after it and discard it.
    std::vector<StepGraph> run_rows(const std::vector<StepIn>& in, PagePool& pages, SnapshotStore& snapshots,
                                    bool whole, uint64_t plan_id, RowsProfile* prof) const {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto cpu_ms = [] {
            timespec t{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
            return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
        };
        auto outs_of = [](const std::vector<StepGraph>& graphs) {
            std::vector<mx::array> outs;
            for (const StepGraph& g : graphs) outs.insert(outs.end(), g.outs.begin(), g.outs.end());
            return outs;
        };
        const auto t0 = clk::now();
        const double c0 = prof ? cpu_ms() : 0;
        // Only the worker builds. Disarm counting even if MLX throws.
        auto build = [&](const std::vector<StepGraph>* prev) {
            if (!prof) return build_rows(in, pages, snapshots, prev);
            struct Reset {
                bool& active;
                ~Reset() { active = false; }
            } reset{tracing_rows_};
            building_ = {};
            building_.generation = ++generation_;
            building_.producer = plan_id;
            tracing_rows_ = true;
            return build_rows(in, pages, snapshots, prev);
        };
        std::vector<StepGraph> graphs = take_ahead(in, prof ? &prof->consumed : nullptr);
        const bool hit = !graphs.empty();
        attn_host_ms_ = sdpa_host_ms_ = 0;
        if (!hit) {
            graphs = build(nullptr);
            if (prof) prof->consumed = std::move(building_);
        }
        std::vector<mx::array> outs = outs_of(graphs);
        const auto t_built = clk::now();
        const double attn_host = attn_host_ms_, sdpa_host = sdpa_host_ms_;  // before a pass built ahead adds its own
        double count_cpu = 0;
        if (prof) {
            const double k0 = cpu_ms();
            prof->graph_nodes = rt_count_graph_nodes(outs);
            count_cpu = cpu_ms() - k0;
            for (const StepGraph& g : graphs) prof->attn_paged += g.attn_paged;
        }
        const bool arm = overlap_ && !hold_ && whole &&
                         std::all_of(in.begin(), in.end(), [](const StepIn& s) { return s.gpu_greedy; });
        // As run_seq: async_eval's wall time is the host's encode and commit (MLX encodes a GPU stream's commands on
        // the calling thread), the wait after it the GPU time the host did not hide.
        const auto t_enc0 = clk::now();
        clk::time_point t_enc1;
        if (arm) {
            if (!hit) mx::async_eval(outs);
            const auto start = prof ? clk::now() : clk::time_point{};
            std::vector<StepGraph> next = build(&graphs);
            const auto built = prof ? clk::now() : clk::time_point{};
            enqueue_ahead(next);
            if (prof) prof->next_generation = building_.generation;
            hold_ahead(in, std::move(next), std::move(building_));
            if (prof) {
                prof->next_build_ms = ms(start, built);
                prof->next_enqueue_ms = ms(built, clk::now());
            }
            t_enc1 = clk::now();
            for (mx::array& o : outs) o.wait();
        } else {
            mx::async_eval(outs);
            t_enc1 = clk::now();
            mx::eval(outs);
            mx::synchronize(*s_);
        }
        const auto t_done = clk::now();
        ++row_passes_;
        row_rows_ += in.size();
        if (prof) {
            prof->ahead = arm;
            prof->hit = hit;
            prof->build_ms = ms(t0, t_built);
            prof->attn_host_ms = attn_host;
            prof->sdpa_host_ms = sdpa_host;
            prof->encode_ms = ms(t_enc0, t_enc1);
            prof->wait_ms = ms(t_enc1, t_done);
            prof->host_cpu_ms = cpu_ms() - c0 - count_cpu;
        }
        return graphs;
    }

    // ---- one sequence ----------------------------------------------------
    // Checks one sequence of the plan against the pools and reads out what its step needs.
    StepIn prepare(const OwnedPlan& plan, size_t i, const PagePool& pages, const SnapshotStore& snapshots) const {
        const rt_seq_plan& s = plan.seqs[i];
        const uint32_t b0 = plan.cu_seqlens[i], e0 = plan.cu_seqlens[i + 1];
        if (e0 < b0 || e0 > plan.tokens.size() || e0 - b0 != s.query_len || s.query_len == 0)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the token range does not match query_len")
                                          .kv("begin", b0).kv("end", e0).kv("query_len", s.query_len));
        const uint32_t D_draft = s.draft_count;
        if (uint64_t(s.draft_offset) + D_draft > plan.draft_tokens.size())
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the draft range is outside draft_tokens")
                                          .kv("draft_offset", s.draft_offset).kv("draft_count", D_draft));
        std::vector<uint32_t> tokens(plan.tokens.begin() + b0, plan.tokens.begin() + e0);
        if (D_draft > 0) {
            tokens.insert(tokens.end(), plan.draft_tokens.begin() + s.draft_offset,
                          plan.draft_tokens.begin() + s.draft_offset + D_draft);
        }
        const uint32_t ctx = s.context_len, L = uint32_t(tokens.size()), P = layout_.page_tokens;
        if (uint64_t(s.block_offset) + s.block_count > plan.block_table.size() ||
            uint64_t(s.block_count) * P < uint64_t(ctx) + L)
            fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the sequence has fewer pages than its tokens need")
                                          .kv("block_count", s.block_count).kv("page_tokens", P).kv("tokens", uint64_t(ctx) + L));
        (void)checked_int(uint64_t(s.block_count) * P, "mlx executor: positions in the sequence's pages (block_count * page_tokens)");
        const rt_page_ref* blocks = plan.block_table.data() + s.block_offset;
        const bool recurrent = snapshot_floats_ > 0;
        const bool has_snap_in = (recurrent && s.snapshot_in.generation);
        // S4, S14: the K/V pool is bfloat16 and the snapshot pool float32. Any other is refused.
        if (!pages.is_bf16())
            fail(RT_UNSUPPORTED, Diag("mlx executor: the K/V page pool is not bfloat16")
                                     .kv("page_dtype", pages.dtype())
                                     .kv("need", RT_DTYPE_BF16));
        if (recurrent && snapshots.is_bf16())
            fail(RT_UNSUPPORTED, Diag("mlx executor: the snapshot pool is not float32").kv("need", RT_DTYPE_F32));
        // The graph reads this row from the device array, past the store's own checked reads (packet SV-7b).
        if (has_snap_in) snapshots.check_read(s.snapshot_in);
        const bool gpu_greedy = (!s.emit_logits && s.sample.kind == RT_SAMPLE_GREEDY);
        return StepIn{&s, std::move(tokens), ctx, blocks, has_snap_in, gpu_greedy};
    }

    // ---- the step program (packet T-S1a, ONE_MIND.md 3.4.5.2) ------------------------------------------------
    // One single-token greedy step of one sequence. The key names everything the graph's structure depends on;
    // everything that changes from step to step is an input. The first step of a key traces build_step with the
    // inputs as arrays (mx::compile); every later step of that key replays the trace, so nothing of the model is
    // built again: the weights are held in the program, and only its inputs are new.
    StepGraph run_program(const StepIn& in, PagePool& pages, SnapshotStore& snapshots) const {
        const rt_seq_plan& s = *in.plan;
        const uint32_t ctx = in.ctx, P = layout_.page_tokens;
        const bool snap = in.has_snap_in;
        const bool attn = ctx > 0 && attention_layers_ > 0;
        const bool paged = attn && attn_read_ == RT_MLX_ATTN_PAGED_DECODE;
        const uint32_t pages_read = attn ? (ctx + P - 1) / P : 0;
        uint32_t band = pages_read;
        std::string key = std::string("s") + (snap ? "1" : "0") + "c" + (ctx > 0 ? "1" : "0");
        if (paged) {
            // The block table is padded to a power of two: one program serves every context of the band. The
            // kernel reads only the entries the context needs (rt_paged_kv_fast), so the padding is never read.
            band = 1;
            while (band < pages_read) band *= 2;
            key += "p" + std::to_string(band);
            for (const rt_layer_desc& Ld : layers_) {
                if (Ld.kind != RT_LAYER_FULL_ATTENTION) continue;
                const auto sel = rt::paged_sdpa_select(arch_, int(ctx) + 1, int(Ld.q_heads), int(Ld.kv_heads), 1,
                                                       int(Ld.head_dim));
                key += "k" + std::to_string(int(sel.kind)) + "b" + std::to_string(sel.blocks);
            }
        } else if (attn) {
            // The gather read slices the gathered pages to the context: its shapes move with it, so the context
            // is in the key and such a program serves one step. It exists so that a machine without the paged
            // kernel (the cloud's CPU build) runs the attention layers through the same path; the M1 serves the
            // paged read.
            key += "g" + std::to_string(ctx);
        }

        // The inputs, in the order the program reads them (prog_inputs).
        std::vector<mx::array> args;
        args.push_back(mx::array(in.tokens.data(), mx::Shape{1}, mx::uint32));
        const int32_t pos = int32_t(ctx);
        args.push_back(mx::array(&pos, mx::Shape{1}, mx::int32));
        if (snap) {
            const int32_t row = int32_t(s.snapshot_in.index);
            // Packet RES: a state kept as the step's arrays is written to its row first, since the program reads
            // the row from the pool array (read_state_at), not the held arrays read_state takes.
            snapshots.settle_row(s.snapshot_in);
            args.push_back(snapshots.device_array());
            args.push_back(mx::array(&row, mx::Shape{1}, mx::int32));
        }
        if (attn) {
            args.push_back(pages.device_array());
            if (paged) {
                std::vector<uint32_t> table(band, 0u);
                for (uint32_t b = 0; b < pages_read; ++b) table[b] = in.blocks[b].index;
                args.emplace_back(table.data(), mx::Shape{int(band)}, mx::uint32);
                const uint32_t n_ctx[2] = {ctx + 1, ctx};
                args.emplace_back(n_ctx, mx::Shape{2}, mx::uint32);
            } else {
                std::vector<int32_t> table(pages_read);
                for (uint32_t b = 0; b < pages_read; ++b) table[b] = int32_t(in.blocks[b].index);
                args.emplace_back(table.data(), mx::Shape{int(pages_read)}, mx::int32);
            }
        }

        auto it = programs_.find(key);
        if (it == programs_.end()) {
            // `this` outlives the program: programs_ is the executor's, and MLX drops a compiled function's trace
            // when the function is destroyed. Pages and snapshots are the engine's, alive as long as it is.
            PagePool* pp = &pages;
            SnapshotStore* sp = &snapshots;
            const uint32_t trace_ctx = ctx;
            CompiledFn traced = [this, pp, sp, snap, attn, paged, trace_ctx](const std::vector<mx::array>& a) {
                ++prog_traces_;
                size_t k = 0;
                const mx::array ids = a[k++];
                ProgIn pin{a[k++], std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt};
                if (snap) {
                    pin.snap_pool.emplace(a[k++]);
                    pin.snap_row.emplace(a[k++]);
                }
                if (attn) {
                    pin.kv_pool.emplace(a[k++]);
                    pin.blocks.emplace(a[k++]);
                    if (paged) pin.n_ctx.emplace(a[k++]);
                }
                // `trace_ctx` decides only what the key fixes (whether there is context and, for the gather read,
                // its length); the position and the paged counts are inputs. snapshot_in is read only through pin.
                const rt_snapshot_ref marker{};
                StepGraph g = build_step(embed(ids), trace_ctx, 1, true, nullptr, snap ? &marker : nullptr, *pp, *sp,
                                         nullptr, &pin);
                return g.outs;
            };
            it = programs_.emplace(key, mx::compile(std::move(traced))).first;
            ++prog_count_;
        }
        // A second trace of a key means MLX's cache missed (PR-TS1A-1 gate 1 wants none); this names the key and
        // both input signatures, so a cause other than the default stream above is read, not guessed.
        // MLX's compile cache matches an entry on the calling thread's default stream as well as on the inputs'
        // shapes and dtypes (compile.cpp, CompileCache::find), and that stream is thread-local and made only when
        // an op first asks for it. A key traced before any op on this thread had asked was missed by the next
        // call after one had, and traced again: MC-T-S1a's one retrace a run (key s1c1p1..., identical inputs).
        // So the stream is made here, before the first lookup, and never changes after.
        (void)mx::default_stream(mx::default_device());
        std::string sig = prog_signature(args);
        const uint64_t traces_before = prog_traces_.load();
        const auto seen = prog_sigs_.find(key);
        std::vector<mx::array> outs = it->second(args);
        if (prog_traces_.load() != traces_before && seen != prog_sigs_.end()) {
            ++prog_retraces_;
            std::fprintf(stderr, "RT_STEP_PROGRAM retrace key=%s first=[%s] now=[%s]\n", key.c_str(),
                         seen->second.c_str(), sig.c_str());
        }
        if (seen == prog_sigs_.end()) prog_sigs_.emplace(key, std::move(sig));
        ++prog_steps_;

        // The outputs are build_step's, in push_state's order: the token, each attention layer's new K and V, each
        // recurrent layer's conv, state and what its token added (k, v, g, beta), then the finite flags.
        StepGraph g;
        size_t k = 1;
        for (uint32_t li = 0; li < layers_.size(); ++li)
            if (layers_[li].kind == RT_LAYER_FULL_ATTENTION) {
                g.kv_out.push_back({li, outs.at(k), outs.at(k + 1)});
                k += 2;
            }
        for (uint32_t li = 0; li < layers_.size(); ++li)
            if (layers_[li].kind != RT_LAYER_FULL_ATTENTION) {
                g.st_out.push_back({li, outs.at(k), outs.at(k + 1), std::nullopt, std::nullopt,
                                    GdAdded{outs.at(k + 2), outs.at(k + 3), outs.at(k + 4), outs.at(k + 5)}});
                k += 6;
            }
        if (k + 1 != outs.size())
            fail(RT_INTERNAL, Diag("mlx executor: the step program's outputs are not the step's")
                                  .kv("outputs", uint64_t(outs.size()))
                                  .kv("expected", uint64_t(k + 1)));
        g.finite = outs.back();
        if (paged) g.attn_paged = attention_layers_;
        else if (attn) g.attn_gather = attention_layers_;
        g.outs = std::move(outs);
        return g;
    }

    void run_seq(const OwnedPlan& plan, size_t i, PagePool& pages, SnapshotStore& snapshots,
                 SeqOutput& so) const {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto t_start = clk::now();
        timespec cpu0{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu0);
        uint64_t bytes_in = 0, bytes_out = 0;

        const StepIn in = prepare(plan, i, pages, snapshots);
        const rt_seq_plan& s = *in.plan;
        const std::vector<uint32_t>& tokens = in.tokens;
        const uint32_t ctx = in.ctx, L = uint32_t(tokens.size());
        const rt_page_ref* blocks = in.blocks;
        const bool has_snap_in = in.has_snap_in, gpu_greedy = in.gpu_greedy;
        if (s.draft_count > 0) {
            drop_ahead();
            StepGraph g = build_verify(in, pages, snapshots);
            mx::eval(g.outs);
            mx::synchronize(*s_);
            commit(plan, in, g, pages, snapshots, so, bytes_out);
            return;
        }
        // Packet T-S1a: a single-token greedy step of one sequence runs through its step program when one is on.
        const bool by_program = program_ != RT_STEP_PROGRAM_OFF && !overlap_ && !tops_ && gpu_greedy && L == 1;
        if (by_program) {
            StepGraph g = run_program(in, pages, snapshots);
            mx::eval(g.outs);
            mx::synchronize(*s_);
            commit(plan, in, g, pages, snapshots, so, bytes_out);
            if (profile_) {
                const auto t_end = clk::now();
                std::fprintf(stderr, "RT_PROFILE seq=%llu ctx=%u L=%u program=1 step_ms=%.3f\n",
                             (unsigned long long)s.seq_id, ctx, L, ms(t_start, t_end));
            }
            return;
        }
        mx::array x = embed(tokens);
        const bool arm_step = gpu_greedy && L == 1 && plan.seqs.size() == 1;
        std::vector<StepGraph> held;
        if (arm_step) held = take_ahead({in});
        else drop_ahead();
        const bool hit = !held.empty();
        StepGraph g = hit ? std::move(held[0])
                          : build_step(x, ctx, L, gpu_greedy, blocks, has_snap_in ? &s.snapshot_in : nullptr,
                                       pages, snapshots, nullptr, nullptr, s.emit_logits >= 2, s.emit_logits == 3);
        const std::vector<mx::array>& outs = g.outs;
        mx::array head_out = outs[0];
        const auto t_built = clk::now();
        timespec cnt0{}, cnt1{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cnt0);
        const size_t graph_nodes = profile_ ? rt_count_graph_nodes(outs) : 0;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cnt1);
        const double count_cpu_ms = (cnt1.tv_sec - cnt0.tv_sec) * 1e3 + (cnt1.tv_nsec - cnt0.tv_nsec) / 1e6;
        // Command-buffer profile (ONE_MIND.md 3.4.5.5 H-FX-5, coordinator's plan 2026-12-20 22:09Z): MLX encodes a GPU
        // stream's Metal commands on the calling thread inside eval/async_eval (transforms.cpp eval_impl -> gpu::eval),
        // so the wall time of async_eval is the CPU encode and commit of the step, and the wait after it is GPU time
        // the host did not hide. encode_ms is this step's own encode when it ran here, the next step's under overlap.
        clk::time_point t_enc0{}, t_enc1{};
        const bool ahead = overlap_ && !hold_ && arm_step;
        if (ahead) {
            if (!hit) mx::async_eval(outs);
            std::vector<StepGraph> next;
            next.push_back(build_step(embed(mx::reshape(head_out, {1}, *s_)), ctx, 1, true, blocks, nullptr, pages,
                                      snapshots, &g));
            t_enc0 = clk::now();
            enqueue_ahead(next);
            t_enc1 = clk::now();
            hold_ahead({in}, std::move(next));
            for (mx::array o : outs) o.wait();
        } else {
            t_enc0 = clk::now();
            mx::async_eval(outs);
            t_enc1 = clk::now();
            mx::eval(outs);
            mx::synchronize(*s_);
        }
        const auto t_evaled = clk::now();
        timespec cpu1{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu1);
        const double host_cpu_ms = (cpu1.tv_sec - cpu0.tv_sec) * 1e3 + (cpu1.tv_nsec - cpu0.tv_nsec) / 1e6 - count_cpu_ms;

        commit(plan, in, g, pages, snapshots, so, bytes_out);
        const auto t_written = clk::now();
        if (profile_) {
            const auto t_end = clk::now();
            std::fprintf(stderr,
                         "RT_PROFILE seq=%llu ctx=%u L=%u gather_kv_ms=%.3f read_state_ms=%.3f build_ms=%.3f "
                         "eval_ms=%.3f writeback_ms=%.3f sample_ms=%.3f host_bytes_in=%llu host_bytes_out=%llu "
                         "attn_paged=%u attn_gather=%u host_cpu_ms=%.3f graph_nodes=%zu encode_ms=%.3f wait_ms=%.3f "
                         "overlap=%d\n",
                         (unsigned long long)s.seq_id, ctx, L, g.gather_ms, g.state_ms,
                         ms(t_start, t_built) - g.gather_ms - g.state_ms, ms(t_built, t_evaled), ms(t_evaled, t_written),
                         ms(t_written, t_end), (unsigned long long)bytes_in, (unsigned long long)bytes_out, g.attn_paged,
                         g.attn_gather, host_cpu_ms, graph_nodes, ms(t_enc0, t_enc1),
                         ms(t_enc1, t_evaled), int(ahead));
        }
    }

    // A logit row that is empty or holds a non-finite value is refused before it is sampled and before anything of the
    // step is written (rt_sampling.h check_logits; outside audit 2026-12-19, ONE_MIND.md 8.4.21). A token picked on
    // the GPU reads no logits on the host: refuse_bad_gpu_rows covers it.
    // The same refusal for a token picked on the GPU, read from the step's own finite flags. Every row of the pass is
    // checked, the rows after a rejected draft too: a non-finite row means the pass is not to be trusted.
    void refuse_bad_gpu_rows(const StepGraph& g, const rt_seq_plan& s, uint32_t rows) const {
        if (!g.finite)
            fail(RT_INTERNAL, Diag("mlx executor: a GPU-picked token came without its finite flags").kv("seq_id", s.seq_id));
        if (g.finite->dtype() != mx::bool_ || g.finite->size() != size_t(rows))
            fail(RT_INTERNAL, Diag("mlx executor: the finite flags of a GPU-picked token are not one bool a row")
                                  .kv("seq_id", s.seq_id)
                                  .kv("rows", rows)
                                  .kv("flags", uint64_t(g.finite->size())));
        const bool* ok = g.finite->data<bool>();
        for (uint32_t j = 0; j < rows; ++j)
            if (!ok[j])
                fail(RT_INTERNAL, Diag("mlx executor: a logit row holds a non-finite value and its GPU-picked token is "
                                       "not taken")
                                      .kv("seq_id", s.seq_id)
                                      .kv("row", j)
                                      .kv("vocab", uint64_t(vocab_)));
    }
    void refuse_bad_logits(const float* row, const rt_seq_plan& s, uint32_t verify_row) const {
        size_t bad = 0;
        if (check_logits(row, size_t(vocab_), &bad) == RT_OK) return;
        fail(RT_INTERNAL, Diag("mlx executor: a logit row is empty or holds a non-finite value and is not sampled")
                              .kv("seq_id", s.seq_id)
                              .kv("row", verify_row)
                              .kv("index", uint64_t(bad))
                              .kv("vocab", uint64_t(vocab_)));
    }

    // The final-norm row of the step, after its logits (rt_abi.h, emit_logits 2). A row that is missing, of another
    // size or not finite is refused before anything of the step is written.
    void append_hidden(const StepGraph& g, const rt_seq_plan& s, std::vector<float>& out, uint64_t& bytes_out) const {
        if (!g.hidden || g.hidden->dtype() != mx::float32 || g.hidden->size() != size_t(hidden_))
            fail(RT_INTERNAL, Diag("mlx executor: the step has no hidden row of hidden_size float32")
                                  .kv("seq_id", s.seq_id)
                                  .kv("hidden_size", uint64_t(hidden_)));
        const float* h = g.hidden->data<float>();
        for (int j = 0; j < hidden_; ++j)
            if (!std::isfinite(h[j]))
                fail(RT_INTERNAL, Diag("mlx executor: the hidden row holds a non-finite value")
                                      .kv("seq_id", s.seq_id)
                                      .kv("index", uint64_t(j)));
        out.insert(out.end(), h, h + hidden_);
        bytes_out += 4ull * uint64_t(hidden_);
    }

    // The feed-forward rows of the step, after the hidden row (rt_abi.h, emit_logits 3, packet TC-1): input then output
    // of every layer in order. A model with a layer that is not dense is refused: its block has no one input and
    // output pair of this form, and a tap that skipped it would misnumber the layers after it.
    void append_ff_rows(const StepGraph& g, const rt_seq_plan& s, std::vector<float>& out, uint64_t& bytes_out) const {
        if (g.ff_rows.size() != 2 * layers_.size())
            fail(RT_UNSUPPORTED, Diag("mlx executor: emit_logits 3 taps a dense feed-forward in every layer, and this "
                                      "model has a layer that is not dense")
                                     .kv("seq_id", s.seq_id)
                                     .kv("layers", uint64_t(layers_.size()))
                                     .kv("tapped_rows", uint64_t(g.ff_rows.size())));
        for (size_t r = 0; r < g.ff_rows.size(); ++r) {
            const mx::array& a = g.ff_rows[r];
            if (a.dtype() != mx::float32 || a.size() != size_t(hidden_))
                fail(RT_INTERNAL, Diag("mlx executor: a feed-forward tap row is not hidden_size float32")
                                      .kv("seq_id", s.seq_id)
                                      .kv("layer", uint64_t(r / 2))
                                      .kv("part", r % 2 ? "output" : "input"));
            const float* v = a.data<float>();
            for (int j = 0; j < hidden_; ++j)
                if (!std::isfinite(v[j]))
                    fail(RT_INTERNAL, Diag("mlx executor: a feed-forward tap row holds a non-finite value")
                                          .kv("seq_id", s.seq_id)
                                          .kv("layer", uint64_t(r / 2))
                                          .kv("part", r % 2 ? "output" : "input")
                                          .kv("index", uint64_t(j)));
            out.insert(out.end(), v, v + hidden_);
            bytes_out += 4ull * uint64_t(hidden_);
        }
    }

    // rt_engine_set_tops: the ranks of the row of every token kept. so.tokens is set. A row whose best is not the token
    // the GPU picked is refused: one of the two read it wrongly.
    void rank_tokens(const StepGraph& g, const rt_seq_plan& s, SeqOutput& so) const {
        const size_t V = vocab_, rows = so.tokens.size();
        auto rank = [&](const auto* row, size_t r, auto&& lse) {
            const auto keep = [&](const auto& ids) {
                if (ids[0] != so.tokens[r])
                    fail(RT_INTERNAL, Diag("mlx executor: a row's best on the host is not the token picked from it")
                                          .kv("seq_id", s.seq_id).kv("row", uint64_t(r))
                                          .kv("host", ids[0]).kv("picked", so.tokens[r]));
                so.top_ids.insert(so.top_ids.end(), ids.begin(), ids.begin() + RT_TOP_IDS);
            };
            if (r + 1 < rows) return keep(top_ids<RT_TOP_IDS>(row, V));
            so.top_last = top_ids<RT_TOP_LAST>(row, V);
            so.top_odds = top_odds(row, so.top_last, lse());
            keep(so.top_last);
        };
        so.top_ids.clear();
        for (size_t r = 0; r < rows; ++r) {
            if (!g.ranked) {  // the logits came to the host as float32
                const float* row = g.outs[0].data<float>() + r * V;
                rank(row, r, [&] { return log_sum_exp(row, V); });
                continue;
            }
            auto lse = [&] { return double(g.lse->data<float>()[r]); };
            if (g.ranked->dtype() == mx::bfloat16) rank(g.ranked->data<uint16_t>() + r * V, r, lse);
            else if (g.ranked->dtype() == mx::float32) rank(g.ranked->data<float>() + r * V, r, lse);
            else fail(RT_INTERNAL, Diag("mlx executor: logits of neither bfloat16 nor float32 are not ranked")
                                       .kv("dtype_bytes", size_t(g.ranked->itemsize())));
        }
    }

    // RT_GDN_VERIFY_REPLAY: each layer's state after row `last`, from the state before the pass by the same single-step
    // updates the pass ran, on the inputs it kept (packet GDN-REPLAY). Lazy: commit() evaluates them with the conv
    // windows. Bit-equal to the state the pass computed at row `last`: same kernel, same inputs, same order.
    std::vector<StOut> replay_rows(const std::vector<GdRows>& gd, uint32_t last) const {
        std::vector<StOut> out;
        out.reserve(gd.size());
        for (const GdRows& l : gd) {
            if (size_t(last) >= l.rows.size() || l.convs.size() != l.rows.size())
                fail(RT_INTERNAL, Diag("mlx executor: a replay names a row the verify pass did not keep")
                                      .kv("layer", l.layer).kv("row", last).kv("rows", uint64_t(l.rows.size())));
            mx::array st = l.state0;
            for (uint32_t r = 0; r <= last; ++r) {
                const GdIn& gi = l.rows[r];
                st = recur(gi, st)[1];
            }
            out.push_back({l.layer, l.convs[last], st, std::nullopt});
        }
        replayed_rows_ += uint64_t(last) + 1;
        ++replays_;
        return out;
    }

    // Packet STATE-ADD. What a step of one token added to the recurrent state, layer by layer in the row's order: the
    // convolution's new row, then the recurrence's k, v, g and beta, each in its own type. The state after the step is
    // a function of the state before it, these bytes and nothing else.
    static StateUpdate added_by(const std::vector<StOut>& st_out, const rt_seq_plan& s) {
        StateUpdate out;
        for (const StOut& o : st_out) {
            if (!o.added)
                fail(RT_INTERNAL, Diag("mlx executor: a step of one token does not say what it added to the state")
                                      .kv("layer", o.layer).kv("seq_id", s.seq_id));
            const GdAdded& a = *o.added;
            rt_append_bytes_at(o.conv, {0, o.conv.shape(1) - 1}, out);
            for (const mx::array* p : {&a.k, &a.v, &a.g, &a.beta}) rt_append_bytes_at(*p, {a.row}, out);
        }
        return out;
    }

    // Takes the token from an evaluated step and writes its K/V rows and recurrent state to the sequence's own page
    // and snapshot.
    void commit(const OwnedPlan& plan, const StepIn& in, const StepGraph& g, PagePool& pages, SnapshotStore& snapshots,
                SeqOutput& so, uint64_t& bytes_out) const {
#if defined(RT_MLX_DEVICE_CUDA)
        // Before any host read below. On CUDA a buffer's first host read copies it to managed memory and frees the
        // device copy (cuda/allocator.cpp, Buffer::raw_ptr), and a pass ahead that is still running reads this step's
        // token, K/V and states there. 4ccce40b waited before the states only; the token and the K/V were read earlier
        // (code audit 2026-12-23, B2 item 1).
        std::unique_lock<std::mutex> lk(ahead_mu_);
        const bool running = !ahead_.empty();
        lk.unlock();
        if (running) mx::synchronize(*s_);
#endif
        const rt_seq_plan& s = *in.plan;
        const uint32_t ctx = in.ctx, Q_len = s.query_len, D_draft = s.draft_count, P = layout_.page_tokens;
        const rt_page_ref* blocks = in.blocks;
        const bool gpu_greedy = in.gpu_greedy;
        const std::vector<KvOut>& kv_out = g.kv_out;
        mx::array head_out = g.outs[0];
        const int verify_rows = int(1 + D_draft);
        uint32_t accepted = 0;
        if (D_draft == 0) {
            if (gpu_greedy) {
                refuse_bad_gpu_rows(g, s, 1);
                const uint32_t tok = head_out.item<uint32_t>();
                {
                    std::lock_guard<std::mutex> lk(ahead_mu_);
                    for (Ahead& a : ahead_)
                        if (a.seq_id == s.seq_id) a.token = tok;
                }
                bytes_out += sizeof(uint32_t);
                so.tokens.assign(1, tok);
            } else {
                std::vector<float> lg(head_out.data<float>(), head_out.data<float>() + vocab_);
                bytes_out += 4ull * vocab_;
                refuse_bad_logits(lg.data(), s, 0);
                so.tokens.assign(1, sample_token(lg, s.sample, s.seq_id, ctx + Q_len - 1));
                if (s.emit_logits >= 2) append_hidden(g, s, lg, bytes_out);
                if (s.emit_logits == 3) append_ff_rows(g, s, lg, bytes_out);
                if (s.emit_logits) so.logits = std::move(lg);
            }
        } else {
            so.tokens.clear();
            if (gpu_greedy) {
                refuse_bad_gpu_rows(g, s, uint32_t(verify_rows));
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
                if (s.emit_logits) so.logits.assign(all_lg, all_lg + uint64_t(verify_rows) * vocab_);
                bytes_out += 4ull * vocab_ * uint64_t(verify_rows);
                for (uint32_t j = 0; j < uint32_t(verify_rows); ++j) {
                    std::vector<float> row_lg(all_lg + uint64_t(j) * vocab_, all_lg + uint64_t(j + 1) * vocab_);
                    refuse_bad_logits(row_lg.data(), s, j);
                    const uint32_t tok = sample_token(row_lg, s.sample, s.seq_id, ctx + Q_len - 1 + j);
                    so.tokens.push_back(tok);
                    if (j < D_draft && tok == plan.draft_tokens[s.draft_offset + j]) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
            }
        }
        so.accepted_drafts = accepted;
        if (tops_) rank_tokens(g, s, so);
        const uint32_t commit_len = Q_len + accepted;
        // After a rejection the state is the last accepted row's own: nothing of a rejected row is in it.
        std::vector<StOut> replayed;
        if (D_draft > 0 && !g.gd_rows.empty()) replayed = replay_rows(g.gd_rows, accepted);
        const std::vector<StOut>& st_out = !replayed.empty()                        ? replayed
                                           : D_draft > 0 && !g.st_rows.empty() ? g.st_rows[accepted]
                                                                                : g.st_out;

        // S1, S13: committed K/V rows go straight into the persistent PagePool rows on the host (the pool array is
        // never taken, re-formed or re-evaluated). Addressing is per page: one block-table entry, slot = t % P; no
        // contiguity between entries is assumed. There is no other writeback.
        if (!kv_out.empty()) {
            for (const KvOut& o : kv_out)
                if (o.k.dtype() != mx::bfloat16 || o.v.dtype() != mx::bfloat16)
                    fail(RT_INTERNAL, Diag("mlx executor: new K/V is not bfloat16 and the host row write cannot take it")
                                          .kv("layer", o.layer));
            const uint32_t first_b = ctx / P, last_b = (ctx + commit_len - 1) / P;
            if (last_b >= s.block_count)
                fail(RT_INVALID_ARGUMENT, Diag("mlx executor: committed K/V would pass the sequence's pages")
                                              .kv("last_block", last_b)
                                              .kv("block_count", s.block_count));
            // Each page's row address is taken here, on this thread, once. host_row() checks the page and marks it
            // write-open (a plain bool of the slot): calling it from the workers below wrote that flag from several
            // threads at once for one page, a data race (outside audit 2026-12-19, ONE_MIND.md 8.4.21). The
            // workers only write through the addresses; they touch no slot bookkeeping and cannot throw.
            std::vector<uint16_t*> page_row(size_t(last_b - first_b) + 1);
            for (uint32_t b = first_b; b <= last_b; ++b)
                page_row[b - first_b] = static_cast<uint16_t*>(pages.host_row(blocks[b].index));
            auto write_layer = [&](size_t oi) {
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
                    uint16_t* r = page_row[b - first_b];
                    const uint64_t k_off = kv_s.base + uint64_t(slot_start) * Hkv * D;
                    const uint64_t v_off = kv_s.base + uint64_t(P + slot_start) * Hkv * D;
                    rt_scatter_kv_rows(o.k, Hkv, D, local_start, count, r + k_off);
                    rt_scatter_kv_rows(o.v, Hkv, D, local_start, count, r + v_off);
                }
            };
            if (rt_serial_kv(commit_len, layout_.page_floats() / P)) {
                for (size_t i = 0; i < kv_out.size(); ++i) write_layer(i);
            } else {
                rt_parallel_for(kv_out.size(), std::move(write_layer));
            }
        }
        if (!st_out.empty()) {
            std::vector<std::pair<mx::array, mx::array>> commits;  // {state, conv}
            commits.reserve(st_out.size());
            for (const StOut& o : st_out) commits.emplace_back(o.state, o.conv);
            const int s_idx = int(s.snapshot_out.index);
            // The row is float32; bfloat16 values widen into it exactly, any other type is refused.
            for (size_t ci = 0; ci < commits.size(); ++ci)
                for (const mx::array* c : {&commits[ci].first, &commits[ci].second})
                    if (c->dtype() != mx::bfloat16 && c->dtype() != mx::float32)
                        fail(RT_INTERNAL,
                             Diag("mlx executor: recurrent state is neither bfloat16 nor float32 and the host row "
                                  "write cannot take it")
                                 .kv("layer", st_out[ci].layer)
                                 .kv("dtype_bytes", size_t(c->itemsize())));
            std::vector<mx::array> pend;
            for (const auto& c : commits) {
                if (!c.first.is_available()) pend.push_back(c.first);
                if (!c.second.is_available()) pend.push_back(c.second);
            }
            if (!pend.empty()) {
                mx::eval(pend);
                mx::synchronize(*s_);
            }
            // Packet RES: the slot keeps the arrays themselves; the store writes its row only when something needs it.
            HeldState held;
            held.parts.reserve(2 * st_out.size());
            for (size_t ci = 0; ci < st_out.size(); ++ci) {
                const uint64_t off = state_off_[st_out[ci].layer];
                held.parts.push_back({off, commits[ci].first, st_out[ci].in});
                held.parts.push_back({off + commits[ci].first.size(), commits[ci].second, st_out[ci].conv_in});
            }
            snapshots.hold(uint32_t(s_idx), std::move(held));
            if (D_draft == 0 && Q_len == 1) snapshots.set_update(uint32_t(s_idx), added_by(st_out, s));
            if (is_row(s)) {
                const StOut& o = st_out.back();
                kept_.push_back({o.in ? o.in->pass.shape(0) : 1, (o.in ? o.in->pass : o.state).data_shared_ptr()});
            }
        }
        so.status = RT_OK;
    }

    // ---- RT_MATH_FIXED (packet FX-5a, ONE_MIND.md 3.4.5.5) -------------------------------------------------
    // The served step in block fixed point, one sequence and one token at a time, built from the FX ops
    // (rt_fx_qmv_mlx.h, rt_fx_ops_mlx.h, rt_fx_attn_mlx.h, rt_fx_gdn_mlx.h) in the order build_step runs the float
    // ops. What FX-5a does not build is refused here by name; nothing falls back to the float ops.

    static rtfx_u32 f32_bits(float f) {
        rtfx_u32 b = 0;
        std::memcpy(&b, &f, sizeof b);
        return b;
    }

    // What can be seen from the descriptors, before the weights are loaded.
    void refuse_unbuilt_fixed(const rt_model_desc& m, const rt_mlx_settings& st) const {
        if (st.test_arm != RT_MLX_ARM_NONE)
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED has no verify arm (FX-5a builds no draft verification)")
                                     .kv("test_arm", st.test_arm));
        for (uint32_t i = 0; i < m.layer_count; ++i) {
            const rt_layer_desc& L = m.layers[i];
            if (L.mlp_kind != RT_MLP_DENSE)
                fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED has no MoE feed-forward (FX-5a builds the dense "
                                          "one only)")
                                         .kv("layer", i)
                                         .kv("mlp_kind", L.mlp_kind));
            if (L.kind == RT_LAYER_FULL_ATTENTION && !cfg_.attn_output_gate)
                // Without the gate the attention's output keeps one exponent a head, and no FX op joins those into
                // the one-exponent vector o_proj reads (fx_attn_gate is the op that does).
                fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED needs the attention output gate: no FX op joins "
                                          "the per-head exponents of an ungated attention output for o_proj")
                                         .kv("layer", i));
        }
    }

    // What can be seen from a sequence of the plan, before anything runs.
    void refuse_unbuilt_fixed_step(const rt_seq_plan& s) const {
        auto refuse = [&](const char* what, const char* field, uint64_t v) {
            fail(RT_UNSUPPORTED, Diag(std::string("mlx executor: RT_MATH_FIXED refuses ") + what)
                                     .kv("seq_id", s.seq_id)
                                     .kv(field, v));
        };
        if (s.draft_count > 0) refuse("draft tokens: FX-5a builds no draft verification", "draft_count", s.draft_count);
        if (s.sample.kind != RT_SAMPLE_GREEDY)
            refuse("seeded sampling: the fixed-point step picks the exact argmax only", "kind", s.sample.kind);
        if (s.emit_logits != 0)
            refuse("emit_logits: the fixed-point step's logits are exact 128-bit rows, not float32", "emit_logits",
                   s.emit_logits);
    }

    // Freezes at load what every FX step reads: each matrix's row exponents, each attention layer's RoPE table,
    // scale and FX K/V slot, each gated-delta layer's frozen integers. A refusal names the layer and the tensor.
    void fx_freeze() {
        // The FX kernel bodies launch on Metal and, through rt::gpu_kernel, on MLX CUDA (rt_mlx_kernel.h); any
        // other GPU has no launcher.
#if !defined(__APPLE__) && !defined(RT_MLX_DEVICE_CUDA)
        if (s_->device == mx::Device(mx::Device::gpu))
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED has no launcher for the FX kernel bodies on this "
                                      "build's GPU; build with OM_MLX_DEVICE=cuda (CUDA kernels) or cpu (the twins)"));
#endif
        fx_eps_ = f32_bits(cfg_.norm_eps);
        if (!rt::fx_eps_ok(fx_eps_))
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED cannot take norm_eps: not a positive normal float32")
                                     .kv("norm_eps_bits", fx_eps_));
        if (hidden_ >= (1 << 16))
            fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED norms take vectors below 2^16").kv("hidden_size", hidden_));
        auto freeze = [&](const std::string& name, const QLinear& q) {
            const long long k = (long long)q.scales.shape(1) * q.group;
            if (const std::string why = rt::fx_qmv_refusal(k, q.weight.shape(0), q.bits, q.group, q.weight.shape(1),
                                                           q.scales.shape(0), q.scales.shape(1));
                !why.empty())
                fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED cannot take a matrix: " + why).kv("matrix", name));
            try {
                fx_emin_.insert_or_assign(&q, rt::fx_row_exponents(q.scales, q.biases));
            } catch (const std::invalid_argument& e) {
                fail(RT_UNSUPPORTED,
                     Diag(std::string("mlx executor: RT_MATH_FIXED cannot take a matrix: ") + e.what()).kv("matrix", name));
            }
        };
        freeze(w_->lm_head ? "lm_head" : "embed_tokens (tied lm_head)", w_->lm_head ? *w_->lm_head : w_->embed_tokens);
        fx_attn_.assign(layers_.size(), std::nullopt);
        fx_gdn_.assign(layers_.size(), std::nullopt);
        fx_state_off_.assign(layers_.size(), 0);
        uint64_t state_bytes = 0;
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            const rt_layer_desc& Ld = layers_[li];
            const LayerWeights& lw = w_->layers[li];
            const std::string at = "layers." + std::to_string(li) + ".";
            auto refuse = [&](const std::string& why) {
                fail(RT_UNSUPPORTED, Diag("mlx executor: RT_MATH_FIXED cannot take layer " + std::to_string(li) + ": " + why)
                                         .kv("layer", li));
            };
            if (Ld.kind == RT_LAYER_FULL_ATTENTION) {
                const int Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
                if (std::string why = rt::fx_attn_refusal(Hq, Hkv, D, 1); !why.empty()) refuse(why);
                FxAttnLayer A;
                // The float step's rope is mx::fast::rope(traditional = false): pairs (i, i + rope_dims/2), the
                // half-split layout validate_weights already requires.
                if (std::string why = rt::fx_rope_spec(D, int(Ld.rope_dims), false, f32_bits(Ld.rope_theta), A.rope);
                    !why.empty())
                    refuse(why);
                if (std::string why = rt::fx_attn_scale(f32_bits(Ld.attn_scale), A.sc); !why.empty()) refuse(why);
                const uint32_t slot = uint32_t(layout_.layer_slot[li]);
                A.kv.page_tokens = layout_.page_tokens;
                A.kv.kv_heads = Ld.kv_heads;
                A.kv.head_dim = Ld.head_dim;
                A.kv.base = layout_.fx_base(slot);
                A.kv.page_words = layout_.fx_page_words();
                if (std::string why = rt::fx_kv_refusal(A.kv); !why.empty()) refuse(why);
                fx_attn_[li] = A;
                freeze(at + "self_attn.q_proj", *lw.q_proj);
                freeze(at + "self_attn.k_proj", *lw.k_proj);
                freeze(at + "self_attn.v_proj", *lw.v_proj);
                freeze(at + "self_attn.o_proj", *lw.o_proj);
            } else {
                const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                          Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
                const int cd = 2 * Hk * Dk + Hv * Dv;
                // The resident weights as the float step reads them: conv1d [cd, K, 1] (tap K-1 this token), the
                // gated norm with its offset folded, A_log and dt_bias float32.
                const mx::array cw = mx::contiguous(mx::view(*lw.conv1d_w, mx::uint16));
                const mx::array nw = mx::contiguous(mx::view(*lw.gd_norm, mx::uint16));
                const mx::array al = mx::contiguous(mx::view(*lw.A_log, mx::uint32));
                const mx::array dt = mx::contiguous(mx::view(*lw.dt_bias, mx::uint32));
                if (lw.conv1d_w->dtype() != mx::bfloat16 || lw.conv1d_w->size() != size_t(cd) * size_t(K) ||
                    lw.gd_norm->dtype() != mx::bfloat16 || lw.gd_norm->size() != size_t(Dv) ||
                    lw.A_log->dtype() != mx::float32 || lw.dt_bias->dtype() != mx::float32 ||
                    lw.A_log->size() != size_t(Hv) || lw.dt_bias->size() != size_t(Hv))
                    refuse("the gated-delta weights are not the resident types (conv1d and norm bfloat16, A_log and "
                           "dt_bias float32) of the layer's widths");
                mx::eval({cw, nw, al, dt});
                rt::FxGdnSpec spec;
                spec.key_heads = Hk;
                spec.value_heads = Hv;
                spec.key_dim = Dk;
                spec.value_dim = Dv;
                spec.conv_kernel = K;
                spec.conv_w = cw.data<rtfx_u16>();
                spec.norm_w = nw.data<rtfx_u16>();
                spec.A_log = al.data<rtfx_u32>();
                spec.dt_bias = dt.data<rtfx_u32>();
                spec.l2_eps = f32_bits(conv_.gd_l2_eps);
                spec.rms_eps = fx_eps_;  // the float step's gated norm is rms() with norm_eps
                rt::FxGdnLayer L;
                if (const char* why = rt::fx_gdn_load(spec, L)) refuse(why);
                try {
                    fx_gdn_[li] = rt::fx_gdn_mlx_layer(L);
                } catch (const std::invalid_argument& e) {
                    refuse(e.what());
                }
                fx_state_off_[li] = state_bytes;
                state_bytes += 8ull * Hv * Dv * Dk + 4ull * Hv + 4ull * (K - 1) * cd + 4ull * (K - 1);
                freeze(at + "linear_attn.in_proj_qkv", *lw.in_proj_qkv);
                freeze(at + "linear_attn.in_proj_z", *lw.in_proj_z);
                freeze(at + "linear_attn.in_proj_b", *lw.in_proj_b);
                freeze(at + "linear_attn.in_proj_a", *lw.in_proj_a);
                freeze(at + "linear_attn.out_proj", *lw.out_proj);
            }
            freeze(at + "mlp.gate_proj", *lw.ff_gate_proj);
            freeze(at + "mlp.up_proj", *lw.ff_up_proj);
            freeze(at + "mlp.down_proj", *lw.ff_down_proj);
        }
        // An FX snapshot row: per gated-delta layer, S int64 [Hv, Dv, Dk], S_e int32 [Hv], the conv history int32
        // [K-1, cd] and its exponents int32 [K-1], in that order (fx_gdn's state, byte for byte). Every part is a
        // whole number of 4-byte elements of the float32 store, which holds the bytes and reads none of them.
        snapshot_floats_ = state_bytes / 4;
    }

    // x (int32 [1, k], e [1]) through one matrix: the exact rows, then one requantisation.
    rt::FxArr fx_lin(const rt::FxArr& x, const QLinear& q) const {
        const mx::array& emin = fx_emin_.at(&q);
        return rt::fx_requant(rt::fx_qmv_rows(x, q.weight, q.scales, q.biases, emin, q.group, q.bits, *s_), emin, x.e,
                              *s_);
    }
    // One exponent a vector of a [1, n] block, repeated for its `heads` heads.
    mx::array fx_heads_e(const mx::array& e, int heads) const {
        return mx::broadcast_to(mx::reshape(e, {1, 1}, *s_), {1, heads}, *s_);
    }

    // One sequence's step under RT_MATH_FIXED: its tokens one at a time (a prefill of N is N decode steps; the K/V
    // row of token t is in the pool before token t's attention reads it), greedy argmax of the last.
    void run_fx_seq(const OwnedPlan& plan, size_t i, PagePool& pages, SnapshotStore& snapshots, SeqOutput& so) const {
        const StepIn in = prepare(plan, i, pages, snapshots);
        const rt_seq_plan& s = *in.plan;
        refuse_unbuilt_fixed_step(s);
        const uint32_t P = layout_.page_tokens, L = uint32_t(in.tokens.size());
        const int H = hidden_;
        // The recurrent state: the snapshot_in row's FX bytes, or zero.
        std::vector<std::optional<rt::FxGdnMlxState>> st(layers_.size());
        const float* snap_row =
            in.has_snap_in ? static_cast<const SnapshotStore&>(snapshots).data(s.snapshot_in) : nullptr;
        for (uint32_t li = 0; li < layers_.size(); ++li) {
            if (!fx_gdn_[li]) continue;
            const rt::FxGdnLayer& G = *fx_gdn_[li]->L;
            if (!snap_row) {
                st[li] = rt::fx_gdn_mlx_state_zero(G, 1);
                continue;
            }
            rt::FxGdnState h;
            rt::fx_gdn_state_init(G, h);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(snap_row) + fx_state_off_[li];
            auto take = [&b](auto& v) {
                std::memcpy(v.data(), b, v.size() * sizeof(v[0]));
                b += v.size() * sizeof(v[0]);
            };
            take(h.S);
            take(h.S_e);
            take(h.conv_m);
            take(h.conv_e);
            st[li] = rt::fx_gdn_mlx_state(G, {&h});
        }
        // The boundary: the token embeddings, bfloat16 as the float step has them, to block fixed point.
        const rt::FxArr x0 = rt::fx_from_bf16(mx::reshape(embed(in.tokens), {int(L), H}, *s_), *s_);
        uint32_t token = RTFX_NO_TOKEN;
        for (uint32_t t = 0; t < L; ++t) {
            const uint32_t pos = in.ctx + t;
            const mx::array pos_a(&pos, {1}, mx::uint32);
            rt::FxArr r{mx::astype(mx::slice(x0.m, {int(t), 0}, {int(t) + 1, H}, *s_), mx::int64, *s_),
                        mx::slice(x0.e, {int(t)}, {int(t) + 1}, *s_)};
            std::vector<mx::array> layer_e;  // the residual's exponent after each layer, to name a BAD one
            for (uint32_t li = 0; li < layers_.size(); ++li) {
                const rt_layer_desc& Ld = layers_[li];
                const LayerWeights& lw = w_->layers[li];
                const rt::FxArr h = rt::fx_norm(r.m, r.e, lw.input_norm, fx_eps_, true, *s_);
                rt::FxArr o{h.m, h.e};
                if (Ld.kind == RT_LAYER_FULL_ATTENTION) {
                    const FxAttnLayer& A = *fx_attn_[li];
                    const int Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
                    // q_proj yields q and the output gate, the first and second D of each head (attention()).
                    const rt::FxArr qp = fx_lin(h, *lw.q_proj);
                    const mx::array qp3 = mx::reshape(qp.m, {1, Hq, 2 * D}, *s_);
                    rt::FxArr q{mx::slice(qp3, {0, 0, 0}, {1, Hq, D}, *s_), fx_heads_e(qp.e, Hq)};
                    const rt::FxArr gate{mx::reshape(mx::slice(qp3, {0, 0, D}, {1, Hq, 2 * D}, *s_), {1, Hq * D}, *s_),
                                         qp.e};
                    const rt::FxArr kp = fx_lin(h, *lw.k_proj), vp = fx_lin(h, *lw.v_proj);
                    rt::FxArr k{mx::reshape(kp.m, {1, Hkv, D}, *s_), fx_heads_e(kp.e, Hkv)};
                    const rt::FxArr v{mx::reshape(vp.m, {1, Hkv, D}, *s_), fx_heads_e(vp.e, Hkv)};
                    if (cfg_.attn_qk_norm) {
                        q = rt::fx_norm(mx::astype(q.m, mx::int64, *s_), q.e, *lw.q_norm, fx_eps_, true, *s_);
                        k = rt::fx_norm(mx::astype(k.m, mx::int64, *s_), k.e, *lw.k_norm, fx_eps_, true, *s_);
                    }
                    q = rt::fx_rope(q, pos_a, A.rope, *s_);
                    k = rt::fx_rope(k, pos_a, A.rope, *s_);
                    // This token's K and V rows into its page, before its attention reads them.
                    const mx::array km = mx::contiguous(k.m, false, *s_), ke = mx::contiguous(k.e, false, *s_),
                                    vm = mx::contiguous(v.m, false, *s_), ve = mx::contiguous(v.e, false, *s_);
                    mx::eval({km, ke, vm, ve});
                    mx::synchronize(*s_);
                    rtfx_i32* page = static_cast<rtfx_i32*>(pages.host_row(in.blocks[pos / P].index));
                    for (int g = 0; g < Hkv; ++g) {
                        rt::fx_kv_write(page, A.kv, 0, pos % P, 0, uint32_t(g), km.data<rtfx_i32>() + size_t(g) * D,
                                        ke.data<rtfx_i32>()[g]);
                        rt::fx_kv_write(page, A.kv, 0, pos % P, 1, uint32_t(g), vm.data<rtfx_i32>() + size_t(g) * D,
                                        ve.data<rtfx_i32>()[g]);
                    }
                    // The pool is the engine's two-byte array of opaque storage; its pages are FX words.
                    const mx::array pool = mx::view(pages.device_array(), mx::int32);
                    const uint32_t nb = pos / P + 1;
                    std::vector<int32_t> bt(nb);
                    for (uint32_t b = 0; b < nb; ++b) bt[b] = int32_t(in.blocks[b].index);
                    const int32_t len = int32_t(pos + 1);
                    const rt::FxAttnOut y = rt::fx_attn_decode(q, pool, mx::array(bt.begin(), {1, int(nb)}, mx::int32),
                                                               mx::array(&len, {1}, mx::int32), A.kv, A.sc, 1, *s_);
                    mx::eval({y.m, y.e, y.why});
                    for (int hq = 0; hq < Hq; ++hq)
                        if (const int why = y.why.data<int32_t>()[hq]; why != rt::kFxAttnOk)
                            fail(RT_INTERNAL, Diag(std::string("mlx executor: RT_MATH_FIXED attention has no value: ") +
                                                   rt::fx_attn_why_text(why))
                                                  .kv("seq_id", s.seq_id)
                                                  .kv("layer", li)
                                                  .kv("head", hq)
                                                  .kv("position", pos)
                                                  .kv("why", why));
                    o = fx_lin(rt::fx_attn_gate({y.m, y.e}, gate, *s_), *lw.o_proj);
                } else {
                    const int Hv = int(cfg_.gd_value_heads), Dv = int(cfg_.gd_value_dim);
                    auto row = [&](const rt::FxArr& a) {
                        return rt::FxArr{mx::reshape(a.m, {1, 1, a.m.shape(-1)}, *s_), mx::reshape(a.e, {1, 1}, *s_)};
                    };
                    const rt::FxArr qkv = fx_lin(h, *lw.in_proj_qkv), z = fx_lin(h, *lw.in_proj_z),
                                    b = fx_lin(h, *lw.in_proj_b), a = fx_lin(h, *lw.in_proj_a);
                    rt::FxGdnMlxOut g = rt::fx_gdn(*fx_gdn_[li], row(qkv), row(z), row(a), row(b), *st[li], *s_);
                    st[li] = g.state;
                    o = fx_lin(rt::FxArr{mx::reshape(g.y.m, {1, Hv * Dv}, *s_), mx::reshape(g.y.e, {1}, *s_)},
                               *lw.out_proj);
                }
                r = rt::fx_residual_add(r, o, *s_);
                // The dense feed-forward (build_step's): down(swiglu(gate(x), up(x))) of the post-attention norm.
                const rt::FxArr h2 = rt::fx_norm(r.m, r.e, lw.post_attn_norm, fx_eps_, true, *s_);
                const rt::FxArr d = fx_lin(rt::fx_swiglu(fx_lin(h2, *lw.ff_gate_proj), fx_lin(h2, *lw.ff_up_proj), *s_),
                                           *lw.ff_down_proj);
                r = rt::fx_residual_add(r, d, *s_);
                layer_e.push_back(r.e);
            }
            std::vector<mx::array> outs = layer_e;
            outs.push_back(r.m);
            std::optional<mx::array> pick;
            if (t + 1 == L) {  // only the last token's choice is the step's (build_step slices the last row)
                const rt::FxArr hf = rt::fx_norm(r.m, r.e, w_->final_norm, fx_eps_, true, *s_);
                const QLinear& head = w_->lm_head ? *w_->lm_head : w_->embed_tokens;
                const mx::array& emin = fx_emin_.at(&head);
                pick = rt::fx_argmax(rt::fx_qmv_rows(hf, head.weight, head.scales, head.biases, emin, head.group,
                                                     head.bits, *s_),
                                     emin, hf.e, *s_);
                outs.push_back(*pick);
            }
            for (const std::optional<rt::FxGdnMlxState>& sl : st)
                if (sl) outs.insert(outs.end(), {sl->conv_m, sl->conv_e, sl->S, sl->S_e});
            mx::eval(outs);
            mx::synchronize(*s_);
            for (uint32_t li = 0; li < layer_e.size(); ++li)
                if (layer_e[li].item<int32_t>() == RTFX_BAD)
                    fail(RT_INTERNAL, Diag("mlx executor: RT_MATH_FIXED residual is RTFX_BAD (a non-finite value entered "
                                           "the step; the fixed-point ops carry it, they make none)")
                                          .kv("seq_id", s.seq_id)
                                          .kv("layer", li)
                                          .kv("position", pos));
            if (pick) token = pick->item<uint32_t>();
        }
        if (token == RTFX_NO_TOKEN || token >= vocab_)
            fail(RT_INTERNAL, Diag("mlx executor: RT_MATH_FIXED argmax has no token").kv("seq_id", s.seq_id).kv("got", token));
        // Commit: the K/V rows are in their pages already (written token by token above, at positions from
        // context_len on); the state goes to snapshot_out as FX bytes.
        if (snapshot_floats_ > 0) {
            uint8_t* row = static_cast<uint8_t*>(snapshots.host_row(s.snapshot_out.index));
            for (uint32_t li = 0; li < layers_.size(); ++li) {
                if (!st[li]) continue;
                const rt::FxGdnState h = rt::fx_gdn_state_host(*fx_gdn_[li]->L, *st[li], 0);
                uint8_t* b = row + fx_state_off_[li];
                auto put = [&b](const auto& v) {
                    std::memcpy(b, v.data(), v.size() * sizeof(v[0]));
                    b += v.size() * sizeof(v[0]);
                };
                put(h.S);
                put(h.S_e);
                put(h.conv_m);
                put(h.conv_e);
            }
        }
        so.tokens.assign(1, token);
        so.status = RT_OK;
    }

    rt_weights_desc cfg_;  // scalars only; pointers cleared after load
    rt_weight_conventions conv_;  // packet MC-1; plain values, validated at construction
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
                // g stays float32 (see the state read in run_seq).
                auto g = mx::exp(mx::negative(mx::multiply(mx::exp(in[3], s), softplus, s), s), s);
                return {g, beta};
            },
            true);
    }

    // MLX 0.32.5 chooses the chunk of its gated-delta kernel at the first call in the process and keeps it: 8 if that
    // call has more than 8 tokens, else 1. The two give different bits, so without this call the length of the first
    // request would decide the bits of every later reply. R-030 judged chunk 8. The call must be the first one.
    void fix_gated_delta_chunk() {
        for (const char* name : {"MLX_GATED_DELTA_CHUNK", "MLX_GATED_DELTA_FALLBACK"})
            if (std::getenv(name))
                fail(RT_UNSUPPORTED, Diag("mlx executor: an environment variable replaces MLX's gated-delta kernel, and "
                                          "no parity run judged the other one")
                                         .kv("variable", name));
        const int L = 64, Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim);
        auto qk = mx::zeros({1, L, Hk, Dk}, mx::bfloat16, *s_);
        auto res = mx::fast::gated_delta_update(
            qk, qk, mx::zeros({1, L, Hv, Dv}, mx::bfloat16, *s_), mx::zeros({1, L, Hv}, mx::float32, *s_),
            mx::zeros({1, L, Hv}, mx::bfloat16, *s_), mx::zeros({1, Hv, Dv, Dk}, mx::float32, *s_), std::nullopt, *s_);
        mx::eval(res);
        mx::synchronize(*s_);
    }

    // Runs each compiled function the model's layer kinds use once, on single-token shapes, so that its trace and
    // its fused kernel exist before the first step. MLX's own primitives (quantized matmul, attention, RoPE,
    // the gated-delta update) still build their kernels at first use: 3.4.5 K-R4 is not met by this.
    void warm_compiled() {
        const std::string built = std::to_string(MLX_VERSION_MAJOR) + "." + std::to_string(MLX_VERSION_MINOR) + "." +
                                  std::to_string(MLX_VERSION_PATCH);
        if (built != mx::version())
            fail(RT_UNSUPPORTED, Diag("mlx executor: the MLX library loaded is not the version this was built with")
                                     .kv("built", built).kv("loaded", mx::version()));
        auto x = mx::zeros({1, 1, hidden_}, mx::bfloat16, *s_);
        std::vector<mx::array> outs{c_silu_({x})[0], c_swiglu_({x, x})[0], c_sig_mul_({x, x})[0]};
        if (cfg_.gd_key_dim > 0) {
            const int Hv = int(cfg_.gd_value_heads);
            fix_gated_delta_chunk();
            outs.push_back(c_scale_({x, *gd_inv_scale_})[0]);
            auto a = mx::zeros({1, 1, Hv}, mx::bfloat16, *s_);
            auto f = mx::zeros({Hv}, mx::float32, *s_);
            auto gb = c_gd_gates_({a, a, f, f});
            outs.push_back(gb[0]);
            outs.push_back(gb[1]);
        }
        mx::eval(outs);
        mx::synchronize(*s_);
    }

    // The next values of the known-answer inputs' fixed integer sequence, `at` being the place in it.
    mx::array fixed_input(uint32_t& at, const mx::Shape& shape, mx::Dtype type) const {
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        std::vector<float> v(n);
        for (float& f : v) f = (float((++at * 2654435761u) >> 24) - 128.0f) / 128.0f;
        return mx::astype(mx::array(v.data(), shape, mx::float32), type, *s_);
    }

    // Packet GDN-ONE: rt_gdn_one.h is the recurrence MLX's kernel computes. Its sums are in another order, so on fixed inputs
    // the two are held to 1 % of the largest value and not to equal bits; the pin and parity judge the bits.
    void check_gd_one() const {
        if (std::none_of(layers_.begin(), layers_.end(), [](const auto& l) { return l.kind == RT_LAYER_GATED_DELTA; }))
            fail(RT_UNSUPPORTED, Diag("mlx executor: settings.gd_token = ONE_TOKEN, and the model has no gated-delta layer"));
        const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim);
        if (!rt::gdn_one_takes(Hk, Hv, Dk, Dv))
            fail(RT_UNSUPPORTED, Diag("mlx executor: settings.gd_token = ONE_TOKEN has no kernel for this model's shapes")
                                     .kv("key_heads", Hk).kv("value_heads", Hv).kv("key_dim", Dk).kv("value_dim", Dv));
        uint32_t at = 0;
        const auto in = [&](const mx::Shape& shape, mx::Dtype type) {
            return mx::divide(fixed_input(at, shape, type), mx::array(16.0f, type), *s_);
        };
        const int n = kQmvRowsMax;
        const auto q = in({n, 1, Hk, Dk}, mx::bfloat16), k = in({n, 1, Hk, Dk}, mx::bfloat16),
                   v = in({n, 1, Hv, Dv}, mx::bfloat16), beta = mx::abs(in({n, 1, Hv}, mx::bfloat16), *s_),
                   g = mx::abs(in({n, 1, Hv}, mx::float32), *s_), state = in({n, Hv, Dv, Dk}, mx::float32);
        const auto ours = rt::gdn_one(q, k, v, g, beta, state, *s_);
        const auto theirs = mx::fast::gated_delta_update(q, k, v, g, beta, state, std::nullopt, *s_);
        for (size_t i : {0, 1}) {
            const auto a = mx::astype(ours[i], mx::float32, *s_), b = mx::astype(theirs[i], mx::float32, *s_);
            const float off = mx::max(mx::abs(mx::subtract(a, b, *s_), *s_), *s_).item<float>(),
                        size = mx::max(mx::abs(b, *s_), *s_).item<float>();
            if (!(size > 0 && off <= 0.01f * size))
                fail(RT_UNSUPPORTED, Diag("mlx executor: the one-token recurrence is over 1 % from MLX's on fixed inputs")
                                         .kv("of", i ? "state" : "output").kv("off", off).kv("largest", size));
        }
    }

    // rt_engine_kernel_answer. The inputs are multiples of 1/128 from a fixed integer sequence, exact in bfloat16; the
    // state is not zero, since from a zero state both kernels give the same bits for one token.
    void take_kernel_answer() {
        uint32_t li = 0;
        while (li < layers_.size() && layers_[li].kind != RT_LAYER_GATED_DELTA) ++li;
        if (li == layers_.size()) return;
        const int Hk = int(cfg_.gd_key_heads), Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim),
                  Dv = int(cfg_.gd_value_dim), K = int(cfg_.gd_conv_kernel);
        uint32_t at = 0;
        auto fixed = [&](const mx::Shape& shape, mx::Dtype type) { return fixed_input(at, shape, type); };
        Sha256 h;
        for (int L : {1, 13}) {
            auto conv = fixed({1, K - 1, 2 * Hk * Dk + Hv * Dv}, mx::bfloat16);
            auto state = fixed({1, Hv, Dv, Dk}, mx::float32);
            auto y = gated_delta(fixed({1, L, hidden_}, mx::bfloat16), li, conv, state);
            std::vector<mx::array> outs;
            for (const mx::array& a : {y, conv, state}) outs.push_back(mx::contiguous(a, false, *s_));
            mx::eval(outs);
            mx::synchronize(*s_);
            for (const mx::array& a : outs) h.update(a.data<uint8_t>(), a.nbytes());
        }
        kernel_answer_ = h.finish();
    }
    std::optional<std::array<uint8_t, 32>> kernel_answer_;

    // Packet ATT: at every width a pass may have, the shared rotation and the shared read give each row the bits
    // rope and paged_sdpa give its sequence alone, or the engine does not start. The lengths lie on both sides of a
    // page's end and of the key counts where MLX changes kernel (1,024 and 4,096); all read the same pages, each in
    // an order of its own.
    void check_attention_widths() {
        uint32_t li = 0;
        while (li < layers_.size() && layers_[li].kind != RT_LAYER_FULL_ATTENTION) ++li;
        if (li == layers_.size()) return;
        const rt_layer_desc& Ld = layers_[li];
        const int Hq = int(Ld.q_heads), Hkv = int(Ld.kv_heads), D = int(Ld.head_dim);
        const uint32_t P = layout_.page_tokens;
        const std::vector<uint32_t> ctxs{4100, P, 4095, 1023, P + 1, 4096, 1024, 0};
        static_assert(kQmvRowsMax == 8);
        const uint32_t pages = (4100 + P - 1) / P;
        const char* const what = "mlx executor: the row check's pool (pages * 2 * page_tokens * kv_heads * head_dim)";
        const uint32_t slot = uint32_t(checked_int(checked_mul(checked_mul(2ull * P, Ld.kv_heads, what), Ld.head_dim, what), what));
        (void)checked_int(checked_mul(pages, slot, what), what);
        uint32_t at = 0;
        const mx::array pool = fixed_input(at, {int(pages), int(slot)}, mx::bfloat16),
                        q = fixed_input(at, {kQmvRowsMax, Hq, 1, D}, mx::bfloat16),
                        k = fixed_input(at, {kQmvRowsMax, Hkv, 1, D}, mx::bfloat16),
                        v = fixed_input(at, {kQmvRowsMax, Hkv, 1, D}, mx::bfloat16);
        std::vector<std::vector<uint32_t>> tables;
        std::vector<mx::array> alone;
        for (int r = 0; r < kQmvRowsMax; ++r) {
            const uint32_t ctx = ctxs[size_t(r)];
            const auto sel = rt::paged_sdpa_select(arch_, int(ctx) + 1, Hq, Hkv, 1, D);
            if (sel.kind == rt::PagedSdpaSelect::kUnsupported) return;  // a step of that length is refused by name
            std::vector<uint32_t> bt((ctx + P - 1) / P);
            for (size_t b = 0; b < bt.size(); ++b) bt[b] = uint32_t((b + size_t(r)) % pages);
            const uint32_t none = 0;
            const mx::array table(bt.empty() ? &none : bt.data(), mx::Shape{std::max(int(bt.size()), 1)}, mx::uint32);
            const auto turn = [&](const mx::array& a) {
                return mx::fast::rope(mx::contiguous(row_of(a, r), false, *s_), int(Ld.rope_dims), false, Ld.rope_theta,
                                      1.0f, int(ctx), std::nullopt, *s_);
            };
            alone.push_back(rt::paged_sdpa(mx::reshape(turn(q), {Hq, 1, D}, *s_), mx::reshape(turn(k), {Hkv, 1, D}, *s_),
                                           mx::reshape(row_of(v, r), {Hkv, 1, D}, *s_),
                                           rt::PagedKvView{&pool, &table, ctx, P, slot, 0}, Ld.attn_scale, sel, *s_));
            mx::eval(alone.back());
            tables.push_back(std::move(bt));
        }
        for (int n = 2; n <= kQmvRowsMax; ++n) {
            const auto first = [&](const mx::array& a) {
                mx::Shape to = a.shape();
                to[0] = n;
                return mx::slice(a, mx::Shape(a.ndim(), 0), to, *s_);
            };
            const std::vector<int32_t> pos(ctxs.begin(), ctxs.begin() + n);
            auto got = rt::paged_sdpa_streams(
                turn_rows(first(q), Ld, pos), turn_rows(first(k), Ld, pos), first(v),
                rt::PagedKvStreams{&pool, {tables.begin(), tables.begin() + n}, {ctxs.begin(), ctxs.begin() + n}, P, slot, 0},
                Ld.attn_scale, arch_, *s_);
            got = mx::contiguous(got, false, *s_);
            mx::eval(got);
            mx::synchronize(*s_);
            for (int r = 0; r < n; ++r) {
                const size_t len = alone[size_t(r)].nbytes();
                if (std::memcmp(got.data<uint8_t>() + size_t(r) * len, alone[size_t(r)].data<uint8_t>(), len))
                    fail(RT_UNSUPPORTED, Diag("mlx executor: the attention layer gives a row of a pass other bits than "
                                              "the row has alone")
                                             .kv("layer", li).kv("rows", n).kv("row", r)
                                             .kv("cached", ctxs[size_t(r)]).kv("mlx", mx::version()));
            }
        }
    }

    // Off Metal: linear_rows over 2 to kQmvRowsMax rows gives each row the bits it has alone, for every shape and
    // width of matrix the step has. Refused by name otherwise.
    void check_linear_widths() {
        std::vector<const QLinear*> all{w_->lm_head ? &*w_->lm_head : &w_->embed_tokens};
        for (const LayerWeights& l : w_->layers)
            for (const std::optional<QLinear>* q :
                 {&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.in_proj_qkv, &l.in_proj_z, &l.in_proj_a, &l.in_proj_b,
                  &l.out_proj, &l.ff_gate_proj, &l.ff_up_proj, &l.ff_down_proj})
                if (*q) all.push_back(&**q);
        std::set<std::vector<int>> seen;
        uint32_t at = 0;
        for (const QLinear* q : all) {
            const int out = q->weight.shape(0), H = q->scales.shape(1) * q->group;
            if (!seen.insert({out, H, q->bits, q->group}).second) continue;
            const mx::array x = fixed_input(at, {kQmvRowsMax, 1, H}, mx::bfloat16);
            std::vector<mx::array> alone;
            for (int r = 0; r < kQmvRowsMax; ++r) alone.push_back(linear(row_of(x, r), *q));
            mx::eval(alone);
            for (int n = 2; n <= kQmvRowsMax; ++n) {
                mx::array got = mx::contiguous(linear_rows(mx::slice(x, {0, 0, 0}, {n, 1, H}, *s_), *q), false, *s_);
                mx::eval(got);
                mx::synchronize(*s_);
                for (int r = 0; r < n; ++r) {
                    const size_t len = alone[size_t(r)].nbytes();
                    if (std::memcmp(got.data<uint8_t>() + size_t(r) * len, alone[size_t(r)].data<uint8_t>(), len))
                        fail(RT_UNSUPPORTED, Diag("mlx executor: a product over several rows gives a row other bits than "
                                                  "the row has alone")
                                                 .kv("rows", n).kv("row", r).kv("outputs", out).kv("inputs", H)
                                                 .kv("bits", q->bits).kv("mlx", mx::version()));
                }
            }
        }
    }

    // Packet GDB, H-KERNEL-PIN-01. The answer above pins the recurrent layer at one row. Here every width a pass may
    // have must give each row the bits it has alone, on the loaded weights, or the engine does not start.
    void check_gated_delta_widths() {
        uint32_t li = 0;
        while (li < layers_.size() && layers_[li].kind != RT_LAYER_GATED_DELTA) ++li;
        if (li == layers_.size()) return;
        const int Hv = int(cfg_.gd_value_heads), Dk = int(cfg_.gd_key_dim), Dv = int(cfg_.gd_value_dim),
                  cd = 2 * int(cfg_.gd_key_heads) * Dk + Hv * Dv, K = int(cfg_.gd_conv_kernel);
        uint32_t at = 0;
        const mx::array x = fixed_input(at, {kQmvRowsMax, 1, hidden_}, mx::bfloat16),
                        conv = fixed_input(at, {kQmvRowsMax, K - 1, cd}, mx::bfloat16),
                        state = fixed_input(at, {kQmvRowsMax, Hv, Dv, Dk}, mx::float32);
        auto rows = [&](const mx::array& a, int from, int to) {
            mx::Shape lo(a.ndim(), 0), hi = a.shape();
            lo[0] = from;
            hi[0] = to;
            return mx::slice(a, lo, hi, *s_);
        };
        // The layer over rows [from, to): output, convolution tail, state.
        auto run = [&](int from, int to) {
            mx::array c = rows(conv, from, to), st = rows(state, from, to);
            auto y = gated_delta_rows(rows(x, from, to), li, c, st);
            std::vector<mx::array> outs;
            for (const mx::array& a : {y, c, st}) outs.push_back(mx::contiguous(a, false, *s_));
            mx::eval(outs);
            mx::synchronize(*s_);
            return outs;
        };
        std::vector<std::vector<mx::array>> alone;
        for (int r = 0; r < kQmvRowsMax; ++r) alone.push_back(run(r, r + 1));
        const char* const what[] = {"output", "convolution tail", "state"};
        for (int n = 2; n <= kQmvRowsMax; ++n) {
            const auto got = run(0, n);
            for (int r = 0; r < n; ++r)
                for (size_t o = 0; o < got.size(); ++o) {
                    const size_t len = alone[size_t(r)][o].nbytes();
                    if (std::memcmp(got[o].data<uint8_t>() + size_t(r) * len, alone[size_t(r)][o].data<uint8_t>(), len))
                        fail(RT_UNSUPPORTED, Diag("mlx executor: the recurrent layer gives a row of a pass other bits "
                                                  "than the row has alone")
                                                 .kv("layer", li).kv("rows", n).kv("row", r).kv("of", what[o])
                                                 .kv("mlx", mx::version()));
                }
        }
        if (!rt::kMlxCuda) return;
        // Packet ROWS-CUDA: the tokens of one sequence share the launches of a verify pass there; each must have what
        // its own step would leave.
        std::vector<mx::array> convs, states, steps;
        const mx::array line = gated_delta_verify(x, li, rows(conv, 0, 1), rows(state, 0, 1), convs, states);
        mx::array c = rows(conv, 0, 1), st = rows(state, 0, 1);
        for (int r = 0; r < kQmvRowsMax; ++r) {
            const mx::array y = gated_delta_rows(rows(x, r, r + 1), li, c, st);
            for (const mx::array& a : {row_of(line, r), convs[size_t(r)], states[size_t(r)], y, c, st})
                steps.push_back(mx::contiguous(a, false, *s_));
        }
        mx::eval(steps);
        mx::synchronize(*s_);
        for (size_t i = 0; i < steps.size(); ++i) {
            if (i % 6 > 2) continue;
            const mx::array &a = steps[i], &b = steps[i + 3];
            if (a.nbytes() != b.nbytes() || std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()))
                fail(RT_UNSUPPORTED, Diag("mlx executor: the recurrent layer gives a token of a verify pass other bits "
                                          "than its own step")
                                         .kv("layer", li).kv("row", int(i / 6)).kv("of", what[i % 6])
                                         .kv("mlx", mx::version()));
        }
    }

    using CompiledFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    CompiledFn c_silu_, c_swiglu_, c_sig_mul_, c_gd_gates_, c_scale_, c_div_, c_moe_comb_, c_moe_tail_;
    // Settings (rt_mlx_settings), fixed at construction.
    uint32_t attn_read_ = 0;
    bool gd_one_ = false;
    bool moe_general_ = false;
    bool profile_ = false;
    // Worker only. The held copy follows the pass under ahead_mu_.
    mutable uint64_t generation_ = 0;
    mutable RowRoute building_;
    mutable bool tracing_rows_ = false;
    // Packet S-7b. `overlap_` is fixed before the first step. ahead_mu_ guards the held pass: a step runs on
    // the engine's worker, the end of a sequence comes from the caller's thread. Nobody waits for the device or runs a
    // step while holding it.
    bool prefill_pipeline_ = false;
    std::atomic<uint64_t> prefill_pipelined_{0};
    bool overlap_ = false;
    mutable std::mutex ahead_mu_;
    mutable RowRoute ahead_route_;
    mutable std::vector<Ahead> ahead_;  // of one pass, one a sequence
    mutable bool ahead_void_ = false;   // no plan may use what ahead_ holds
    mutable OverlapCounts counts_;
    // The host's time in the attention of the pass being built; run_rows clears and reads them on the stepping thread.
    mutable double attn_host_ms_ = 0, sdpa_host_ms_ = 0;
    // Packet GDB, the buffers of a pass's states. A layer's states of N sequences are one buffer, and MLX reuses a
    // freed buffer only for a size at most two pages under its own. So when the number of sequences changes, the old
    // buffers fit nothing and MLX would keep every width's. return_buffers gives MLX's freed buffers back whenever
    // some are of a width that no pass of the last decoding plan has: in steady decode never, after a change for the
    // steps in which the old passes' states go. `kept_` names one buffer of each pass committed, `freed_` the widths
    // of those gone since. Only the thread that steps touches the three.
    struct KeptPass { int width; std::weak_ptr<mx::array::Data> buffer; };
    mutable std::vector<KeptPass> kept_;
    std::vector<int> freed_, widths_;  // widths_: of the last plan's passes that decoded
    void return_buffers() {
        std::erase_if(kept_, [&](const KeptPass& k) {
            if (!k.buffer.expired()) return false;
            if (std::find(freed_.begin(), freed_.end(), k.width) == freed_.end()) freed_.push_back(k.width);
            return true;
        });
        if (std::all_of(freed_.begin(), freed_.end(), [&](int w) {
                return std::find(widths_.begin(), widths_.end(), w) != widths_.end();
            }))
            return;
        CacheBound::hand_back();
        freed_.clear();
    }
    // Packet S-7c: the passes that computed several sequences' rows, and those rows.
    bool rows_ = false;
    std::chrono::steady_clock::time_point last_exec_exit_{};  // --step-profile gap_ms
    bool verify_arm_ = false;  // packet U-1: RT_MLX_ARM_VERIFY
    bool tops_ = false;        // rt_engine_set_tops, changed between steps
    std::atomic<bool> hold_{false};  // rt_engine_hold_ahead
    // Packet T-S1a. `program_` is fixed before the first step; the programs are made and run on the engine's worker.
    uint32_t program_ = RT_STEP_PROGRAM_OFF;
    bool pinned_ = false;
    bool exact_ = false;  // RT_MATH_EXACT: the exact quantized product in linear() (packet T-S1d)
    // Packet FX-5a, RT_MATH_FIXED: fixed at creation; what fx_freeze froze at load.
    bool fixed_ = false;
    struct FxAttnLayer {
        rt::FxRope rope;
        rt::FxAttnScale sc;
        rt::FxKvLayout kv;
    };
    std::vector<std::optional<FxAttnLayer>> fx_attn_;     // by model layer
    std::vector<std::optional<rt::FxGdnMlxLayer>> fx_gdn_;  // by model layer
    std::unordered_map<const QLinear*, mx::array> fx_emin_;  // each matrix's row exponents (fx_row_exponents)
    std::vector<uint64_t> fx_state_off_;                     // bytes into a snapshot row, by model layer
    rtfx_u32 fx_eps_ = 0;                                    // norm_eps's float32 bits
    bool nofuse_set_ = false;  // this executor turned MLX fusion off (pinned math on the CPU)  // RT_MATH_PINNED
    mutable std::atomic<uint64_t> pinned_nodes_{0};
    bool fused_ = false;           // RT_STEP_PROGRAM_FUSED: single-sequence steps read the stacked projections
    uint64_t stacked_groups_ = 0;  // projection groups stacked by stack_projections()
    uint32_t attention_layers_ = 0;
    mutable std::unordered_map<std::string, CompiledFn> programs_;
    mutable std::unordered_map<std::string, std::string> prog_sigs_;  // each key's inputs at its first step
    mutable std::atomic<uint64_t> prog_retraces_{0};
    // What MLX's compile cache can tell inputs apart by: dtype (as MLX's enum value), shape, layout flags.
    static std::string prog_signature(const std::vector<mx::array>& a) {
        std::string out;
        for (const mx::array& x : a) {
            out += "t" + std::to_string(int(x.dtype().val())) + "(";
            for (size_t d = 0; d < x.shape().size(); ++d) out += (d ? "," : "") + std::to_string(x.shape()[d]);
            out += ")";
            if (x.flags().row_contiguous) out += "r";
            if (!x.is_available()) out += "l";
            out += " ";
        }
        return out;
    }
    mutable std::atomic<uint64_t> prog_count_{0}, prog_steps_{0}, prog_traces_{0};
    mutable std::atomic<uint64_t> row_passes_{0}, row_rows_{0}, row_joined_{0};
    std::atomic<uint32_t> gdn_verify_{RT_GDN_VERIFY_KEEP};  // rt_engine_set_gdn_verify (packet GDN-REPLAY)
    mutable std::atomic<uint64_t> replays_{0}, replayed_rows_{0};
    std::vector<std::string> ignored_;
    mutable std::unordered_set<std::string> read_;  // tensors the forward's checks named; cleared after construction
    // GPU family string the paged kernel's selection reads (it mirrors MLX's own routing). Off Metal it names the
    // backend, and paged_sdpa_select refuses every shape there (rt_paged_sdpa_portable.cpp).
    std::string arch_ = [] {
        rt::mlx_device_check("mlx executor");
        if (!rt::kMlxMetal) return std::string(rt::kMlxBackendName);
        const auto info = mx::device_info(mx::Device::gpu);  // a copy: gcc's dangling-reference check
        auto it = info.find("architecture");
        if (it == info.end()) return std::string();
        if (const auto* a = std::get_if<std::string>(&it->second)) return *a;
        return std::string();
    }();
    std::optional<StreamLease> lease_;
    std::optional<mx::Stream> s_;  // the lease's GPU stream, taken at construction, not tied to a thread
};

void MlxModelExecutor::execute(const OwnedPlan& plan, PagePool& pages, SnapshotStore& snapshots,
                               ExecOutput& out) {
    const size_t n = plan.seqs.size();
    // --step-profile (throughput gap assessment 2026-12-22): one line per call, after the per-pass lines. exec_ms is
    // this call's wall time; gap_ms the wall time since the previous call returned, which is time the executor did
    // not have: the driver's planning, sampling and delivery between steps. The GPU is idle in it unless a step was
    // enqueued ahead (overlap).
    const auto t_exec0 = std::chrono::steady_clock::now();
    struct ExecLine {
        MlxModelExecutor& e;
        std::chrono::steady_clock::time_point t0;
        size_t seqs;
        ~ExecLine() {
            const auto t1 = std::chrono::steady_clock::now();
            if (e.profile_) {
                const double gap = e.last_exec_exit_.time_since_epoch().count() == 0
                                       ? -1.0
                                       : std::chrono::duration<double, std::milli>(t0 - e.last_exec_exit_).count();
                std::fprintf(stderr, "RT_PROFILE exec seqs=%zu exec_ms=%.3f gap_ms=%.3f\n", seqs,
                             std::chrono::duration<double, std::milli>(t1 - t0).count(), gap);
            }
            e.last_exec_exit_ = t1;
        }
    } exec_line{*this, t_exec0, n};
    if (plan.cu_seqlens.size() != n + 1)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: cu_seqlens does not have seq_count + 1 entries")
                                      .kv("cu_seqlens", uint64_t(plan.cu_seqlens.size()))
                                      .kv("seq_count", uint64_t(n)));
    const bool recurrent = snapshot_floats_ > 0;
    if (recurrent && snapshots.floats_per_snapshot() != snapshot_floats_)
        fail(RT_INVALID_ARGUMENT, Diag("mlx executor: the snapshot store's size is not the model's recurrent state")
                                      .kv("store_floats", snapshots.floats_per_snapshot())
                                      .kv("model_floats", snapshot_floats_));
    out.gpu_ns = 0;  // this executor reads no GPU timestamps
    out.seqs.assign(n, SeqOutput{});
    // F5: a sequence that fails says why. The message leaves with the status.
    auto refuse = [&](size_t i, int32_t status, std::string why) {
        // A sequence that fails leaves nothing enqueued: neither a pass held, nor one claimed or being built when
        // something threw, which ahead_ no longer names.
        if (overlap_) {
            drop_ahead();
            mx::synchronize(*s_);
        }
        SeqOutput& so = out.seqs[i];
        so.status = status;
        so.error = std::move(why);
        so.tokens.clear();
        so.logits.clear();
    };
    // Runs f; what it throws refuses the sequences named.
    auto guard = [&](std::initializer_list<size_t> one, const std::vector<size_t>& many, auto&& f) {
        std::vector<size_t> who(one);
        who.insert(who.end(), many.begin(), many.end());
        try {
            f();
            return true;
        } catch (const Failure& e) {
            for (size_t i : who) refuse(i, e.status, e.what());
        } catch (const std::exception& e) {
            for (size_t i : who)
                refuse(i, RT_INTERNAL, Diag("mlx executor: MLX raised while running a sequence")
                                           .kv("seq_id", plan.seqs[i].seq_id)
                                           .kv("sequences_in_pass", uint64_t(who.size()))
                                           .kv("mlx", e.what()));
        }
        return false;
    };
    std::vector<size_t> alone, rows;  // plan indices
    for (size_t i = 0; i < n; ++i) {
        const rt_seq_plan& s = plan.seqs[i];
        SeqOutput& so = out.seqs[i];
        so.seq_id = s.seq_id;
        so.snapshot_out = s.snapshot_out;
        if (recurrent && s.snapshot_out.generation == 0) {
            refuse(i, RT_INVALID_ARGUMENT,
                   Diag("mlx executor: the model has recurrent layers and the sequence names no snapshot_out")
                       .kv("seq_id", s.seq_id));
            continue;
        }
        if (const int32_t st = check_sample_spec(s.sample); st != RT_OK) {
            refuse(i, st, Diag("mlx executor: the sampling spec is malformed")
                              .kv("seq_id", s.seq_id)
                              .kv("kind", s.sample.kind));
            continue;
        }
        if (guard({i}, {}, [&] {
                if (fixed_) refuse_unbuilt_fixed_step(s);
                validate_mlx_step(s, verify_arm_, n);
            }))
            (is_row(s) ? rows : alone).push_back(i);
    }
    // Packet S-7c: single-token steps go through the model together, kQmvRowsMax at most. The plan validator lets a
    // page or snapshot that one sequence writes appear nowhere else in the plan, so computing every row before any is
    // written changes no read.
    if (!rows.empty()) {
        widths_.clear();
        for (size_t at = 0; at < rows.size(); at += kQmvRowsMax)
            widths_.push_back(int(std::min(rows.size() - at, size_t(kQmvRowsMax))));
    }
    return_buffers();
    for (size_t at = 0; at < rows.size(); at += kQmvRowsMax) {
        std::vector<size_t> who;
        std::vector<StepIn> in;
        for (size_t k = at; k < std::min(rows.size(), at + size_t(kQmvRowsMax)); ++k)
            if (guard({rows[k]}, {}, [&] { in.push_back(prepare(plan, rows[k], pages, snapshots)); }))
                who.push_back(rows[k]);
        if (who.size() < 2) {
            alone.insert(alone.end(), who.begin(), who.end());
            continue;
        }
        std::vector<StepGraph> graphs;
        RowsProfile prof;
        if (!guard({}, who, [&] {
                graphs = run_rows(in, pages, snapshots, who.size() == n, plan.plan_id, profile_ ? &prof : nullptr);
            }))
            continue;
        const auto t_commit0 = std::chrono::steady_clock::now();
        uint64_t rows_bytes_out = 0;
        for (size_t k = 0; k < who.size(); ++k)
            guard({who[k]}, {}, [&] {
                uint64_t bytes_out = 0;
                commit(plan, in[k], graphs[k], pages, snapshots, out.seqs[who[k]], bytes_out);
                rows_bytes_out += bytes_out;
            });
        if (profile_) {
            uint32_t ctx_min = in[0].ctx, ctx_max = in[0].ctx;
            for (const StepIn& x : in) {
                ctx_min = std::min(ctx_min, x.ctx);
                ctx_max = std::max(ctx_max, x.ctx);
            }
            const double writeback_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_commit0).count();
            const auto& route = prof.consumed;
            std::fprintf(stderr,
                         "RT_PROFILE rows_in_one_pass=%zu ctx_min=%u ctx_max=%u build_ms=%.3f encode_ms=%.3f "
                         "wait_ms=%.3f writeback_ms=%.3f host_bytes_out=%llu attn_paged=%u host_cpu_ms=%.3f "
                         "graph_nodes=%zu overlap=%d ahead_hit=%d attn_host_ms=%.3f sdpa_host_ms=%.3f "
                         "plan=%llu generation=%llu producer=%llu next_generation=%llu next_build_ms=%.3f "
                         "next_enqueue_ms=%.3f qmv4=%u few4=%u qmv8=%u few8=%u exact=%u library=%u cuda=%u metal_shapes=%s\n",
                         who.size(), ctx_min, ctx_max, prof.build_ms, prof.encode_ms, prof.wait_ms, writeback_ms,
                         (unsigned long long)rows_bytes_out, prof.attn_paged, prof.host_cpu_ms, prof.graph_nodes,
                         int(prof.ahead), int(prof.hit), prof.attn_host_ms, prof.sdpa_host_ms,
                         (unsigned long long)plan.plan_id, (unsigned long long)route.generation,
                         (unsigned long long)route.producer, (unsigned long long)prof.next_generation,
                         prof.next_build_ms, prof.next_enqueue_ms, route.generic4, route.few4, route.generic8,
                         route.few8, route.exact, route.library, route.cuda, route.signature().c_str());
        }
    }
    // Fresh prompts have no K/V or recurrent inputs. Their output slots
    // are disjoint by plan validation. Issue the next graph before waiting
    // for the prior one, preserving per-sequence arithmetic and commit order.
    // Keep only two in flight and drain the stream before leaving the plan.
    if (prefill_pipeline_ && overlap_ && !hold_ && !tops_ && n >= 2 && n <= kQmvRowsMax &&
        alone.size() == n && std::all_of(plan.seqs.begin(), plan.seqs.end(), [](const rt_seq_plan& s) {
            return s.context_len == 0 && s.snapshot_in.generation == 0 && s.query_len >= 2 && s.query_len <= 64 &&
                   s.draft_count == 0 && !s.emit_logits && s.sample.kind == RT_SAMPLE_GREEDY;
        })) {
        drop_ahead();
        struct PendingPrompt {
            size_t index;
            StepIn input;
            StepGraph graph;
        };
        std::optional<PendingPrompt> pending;
        auto finish = [&] {
            if (!pending) return;
            auto& p = *pending;
            guard({p.index}, {}, [&] {
                for (mx::array& o : p.graph.outs) o.wait();
                uint64_t bytes = 0;
                commit(plan, p.input, p.graph, pages, snapshots, out.seqs[p.index], bytes);
            });
            pending.reset();
        };
        for (size_t i : alone) {
            std::optional<PendingPrompt> next;
            if (guard({i}, {}, [&] {
                    auto input = prepare(plan, i, pages, snapshots);
                    auto graph = build_step(embed(input.tokens), 0, input.plan->query_len, true, input.blocks,
                                            nullptr, pages, snapshots, nullptr);
                    mx::async_eval(graph.outs);
                    next.emplace(PendingPrompt{i, std::move(input), std::move(graph)});
                }) && pending)
                prefill_pipelined_.fetch_add(1, std::memory_order_relaxed);
            finish();
            pending = std::move(next);
        }
        finish();
        mx::synchronize(*s_);
        return;
    }
    for (size_t i : alone)
        guard({i}, {}, [&] {
            if (fixed_) run_fx_seq(plan, i, pages, snapshots, out.seqs[i]);
            else run_seq(plan, i, pages, snapshots, out.seqs[i]);
        });
}

}  // namespace

std::unique_ptr<Executor> make_mlx_model_executor(const rt_model_desc& model, const rt_weights_desc& weights,
                                                  const rt_weight_conventions& conventions,
                                                  const rt_mlx_settings& settings, uint32_t page_tokens) {
#ifdef RT_MLX_FILES
    static const std::string why = [] {  // read once a process: the library does not change under it
        Dl_info at{};
        if (!dladdr(reinterpret_cast<const void*>(&mx::version), &at) || !at.dli_fname)
            return std::string("mlx executor: the file of the MLX library this process runs is not known");
        std::vector<std::string> loaded{at.dli_fname};
        const std::string shaders = loaded[0].substr(0, loaded[0].find_last_of('/') + 1) + "mlx.metallib";
        if (std::ifstream(shaders)) loaded.push_back(shaders);
#ifdef __linux__
        dl_iterate_phdr(
            [](dl_phdr_info* one, size_t, void* to) {
                if (one->dlpi_name && *one->dlpi_name) static_cast<std::vector<std::string>*>(to)->push_back(one->dlpi_name);
                return 0;
            },
            &loaded);
#endif
        return mlx_library_refusal(loaded, RT_MLX_FILES);
    }();
    if (!why.empty()) fail(RT_UNSUPPORTED, why);
#endif
    return std::make_unique<MlxModelExecutor>(model, weights, conventions, settings, page_tokens);
}

}  // namespace rt

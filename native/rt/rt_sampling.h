// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_sampling.h
// (copy of sandbox/mlx-executor, unchanged apart from this header).
// Intake IR-A-MLX-01 (ONE_MIND.md 4.6).
// Token sampling shared by real-weight executors. PROPOSED.
// Same algorithm as rt_reference_executor.cpp (the oracle keeps its own copy):
// greedy = argmax, lowest index on ties; seeded = softmax at `temperature`,
// top_k then top_p, drawn with splitmix64(seed ^ seq_id * golden ^ position).
#pragma once
#include "rt_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rt {

inline uint64_t sampling_splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// RT_OK, or RT_INVALID_ARGUMENT for a malformed sampling spec.
inline int32_t check_sample_spec(const rt_sample_spec& sp) {
    if (sp.kind == RT_SAMPLE_GREEDY) return RT_OK;
    if (sp.kind != RT_SAMPLE_SEEDED) return RT_INVALID_ARGUMENT;
    if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) return RT_INVALID_ARGUMENT;
    if (!(sp.top_p > 0.0f && sp.top_p <= 1.0f)) return RT_INVALID_ARGUMENT;
    return RT_OK;
}

// RT_OK when `logits` can be sampled: at least one entry and every entry finite. RT_INTERNAL otherwise, with the
// first offending index in *at (0 for an empty row). A NaN breaks the strict weak order the seeded sort needs
// (undefined behaviour in std::stable_sort), pins the greedy argmax to whatever index it started from, and +Inf
// turns the softmax into NaN, so a row that fails here is refused by the caller and never sampled (outside audit,
// 2026-12-19, ONE_MIND.md 8.4.21). One pass over the row; the caller pays it once a sampled row.
inline int32_t check_logits(const float* logits, size_t n, size_t* at) {
    if (at) *at = 0;
    if (n == 0) return RT_INTERNAL;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(logits[i])) {
            if (at) *at = i;
            return RT_INTERNAL;
        }
    return RT_OK;
}
inline int32_t check_logits(const std::vector<float>& logits, size_t* at) {
    return check_logits(logits.data(), logits.size(), at);
}

// `sp` must have passed check_sample_spec and `logits` check_logits.
inline uint32_t sample_token(const std::vector<float>& logits, const rt_sample_spec& sp, uint64_t seq_id,
                             uint32_t position) {
    const uint32_t V = uint32_t(logits.size());
    if (sp.kind == RT_SAMPLE_GREEDY) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < V; ++i)
            if (logits[i] > logits[best]) best = i;
        return best;
    }
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    uint32_t keep = (sp.top_k == 0 || sp.top_k > V) ? V : sp.top_k;
    const double t = sp.temperature;
    const double top = double(logits[idx[0]]) / t;
    std::vector<double> p(keep);
    double z = 0.0;
    for (uint32_t i = 0; i < keep; ++i) z += (p[i] = std::exp(double(logits[idx[i]]) / t - top));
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
    const uint64_t r = sampling_splitmix64(sp.seed ^ (seq_id * 0x9E3779B97F4A7C15ull) ^ uint64_t(position));
    const double u = double(r >> 11) * (1.0 / 9007199254740992.0) * zk;
    double cum = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        cum += p[i];
        if (u < cum) return idx[i];
    }
    return idx[keep - 1];
}

}  // namespace rt

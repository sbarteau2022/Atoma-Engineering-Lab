// Provenance: written in this repository, 2026-12-28 (packet DRAFT-M1, ONE_MIND.md 3.7.21). PROPOSED.
// What a model ranked next after a token it gave (rt_engine_set_tops): the N likeliest tokens of the logit row, best first, the lower id first on a tie, which is the order the greedy pick has. The row is read on the host:
// MLX's partition on Metal sorts the whole row (248,320 values for Qwen3.5), and one pass over it here is cheaper.
#pragma once
#include "rt_abi.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rt {

// A key that orders bfloat16 bits as their values: two's complement of the sign and magnitude. The row is finite.
inline int16_t top_key(uint16_t bits) { return int16_t(bits ^ (uint16_t(int16_t(bits) >> 15) >> 1)); }
inline float top_key(float x) { return x; }
inline float top_value(uint16_t bits) {
    const uint32_t wide = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &wide, sizeof f);
    return f;
}
inline float top_value(float x) { return x; }

template <size_t N, class T>
std::array<uint32_t, N> top_ids(const T* row, size_t n) {
    using Key = decltype(top_key(T{}));
    constexpr size_t kBlock = 256;
    std::array<uint32_t, N> ids{};
    std::array<Key, N> keys{};
    size_t have = 0;
    for (size_t b = 0; b < n; b += kBlock) {
        const size_t end = b + kBlock < n ? b + kBlock : n;
        // The block's largest key first, in a loop the compiler makes vectors of: few blocks hold one of the best.
        Key most = top_key(row[b]);
        for (size_t i = b; i < end; ++i) {
            const Key k = top_key(row[i]);
            most = k > most ? k : most;
        }
        if (have == N && !(most > keys[have - 1])) continue;
        for (size_t i = b; i < end; ++i) {
            const Key k = top_key(row[i]);
            if (have == N && !(k > keys[have - 1])) continue;
            size_t at = have < N ? have++ : have - 1;
            for (; at > 0 && k > keys[at - 1]; --at) {
                keys[at] = keys[at - 1];
                ids[at] = ids[at - 1];
            }
            keys[at] = k;
            ids[at] = uint32_t(i);
        }
    }
    return ids;
}

// How unlikely the tokens `ids` of a row were: minus the log-probability in 1/1000, at most 65,535.
// `lse` is the log of the sum of the row's exponentials.
template <size_t N, class T>
std::array<uint32_t, N> top_odds(const T* row, const std::array<uint32_t, N>& ids, double lse) {
    std::array<uint32_t, N> out{};
    for (size_t j = 0; j < N; ++j) {
        const double p = std::floor((lse - double(top_value(row[ids[j]]))) * 1000.0 + 0.5);
        out[j] = p > 0.0 ? p < 65535.0 ? uint32_t(p) : 65535u : 0u;
    }
    return out;
}

// The log of the sum of exponentials of a row held as float32 on the host.
inline double log_sum_exp(const float* row, size_t n) {
    float most = row[0];
    for (size_t i = 1; i < n; ++i) most = row[i] > most ? row[i] : most;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(double(row[i]) - double(most));
    return double(most) + std::log(sum);
}

}  // namespace rt

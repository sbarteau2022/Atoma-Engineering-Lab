// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart.
// PROPOSED.
//
// The sweep and the digest of crates/om-pmath/tests/pmath.rs, for the C++ suites: every 4099th float32 bit pattern,
// then 12 special values; FNV-1a 64 over the outputs' bits, little end first, every NaN read as 0x7fc00000. And
// the file native/rt/pmath_digests.txt that holds the digests, read from the repository root.
#pragma once

#include "rt_pmath.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

inline std::vector<uint32_t> pmath_sweep() {
    static const uint32_t special[12] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x00800000u,
                                         0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u};
    std::vector<uint32_t> in;
    for (uint64_t i = 0; i <= 0xffffffffull / 4099; ++i) in.push_back(uint32_t(i * 4099));
    for (uint32_t s : special) in.push_back(s);
    return in;
}

inline uint64_t pmath_fnv(const float* y, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t k = 0; k < n; ++k) {
        const uint32_t b = std::isnan(y[k]) ? 0x7fc00000u : rtpm_bits(y[k]);
        for (int i = 0; i < 4; ++i) {
            h ^= (b >> (8 * i)) & 0xffu;
            h *= 0x00000100000001b3ull;
        }
    }
    return h;
}

template <typename F>
uint64_t pmath_digest(F f) {
    const std::vector<uint32_t> in = pmath_sweep();
    std::vector<float> y(in.size());
    for (size_t i = 0; i < in.size(); ++i) y[i] = f(rtpm_f(in[i]));
    return pmath_fnv(y.data(), y.size());
}

inline std::map<std::string, uint64_t> pmath_digests_file() {
    std::map<std::string, uint64_t> out;
    std::ifstream in("native/rt/pmath_digests.txt");
    if (!in) {
        std::fprintf(stderr, "  cannot open native/rt/pmath_digests.txt (run from the repository root)\n");
        return out;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string name, hex;
        ls >> name >> hex;
        out[name] = std::stoull(hex, nullptr, 16);
    }
    return out;
}

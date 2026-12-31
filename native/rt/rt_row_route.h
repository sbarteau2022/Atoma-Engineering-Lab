// Provenance: written in this repository for the HyperCore rows profile.
// A generation identifies one constructed graph within one executor.
// These are graph construction counts, never GPU completion timestamps.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <tuple>

namespace rt {
struct RowRoute {
    uint64_t generation = 0, producer = 0;
    uint32_t generic4 = 0, few4 = 0, generic8 = 0, few8 = 0;
    uint32_t exact = 0, library = 0, cuda = 0;

    // Profile only, one entry per distinct matrix shape in the pass.
    // The input and output widths distinguish projections at the same row count.
    std::map<std::tuple<int, int, int, bool>, uint32_t> shapes;
    void metal(int bits, int cols, int out, bool few) {
        if (bits == 4) ++(few ? few4 : generic4);
        if (bits == 8) ++(few ? few8 : generic8);
        ++shapes[{bits, cols, out, few}];
    }
    std::string signature() const {
        std::string text;
        for (const auto& [shape, count] : shapes) {
            const auto& [bits, cols, out, few] = shape;
            if (!text.empty()) text += ',';
            text += std::to_string(bits) + ':' + std::to_string(cols) + ':' + std::to_string(out) +
                    (few ? ":few:" : ":generic:") + std::to_string(count);
        }
        return text.empty() ? "-" : text;
    }
};
}  // namespace rt

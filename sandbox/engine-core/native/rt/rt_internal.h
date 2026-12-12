// Internal helpers shared by every rt engine translation unit. PROPOSED.
#pragma once
#include "rt_abi.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

// Every internal failure carries an RT_* status; the C ABI layer converts it.
class Failure : public std::runtime_error {
public:
    Failure(int32_t status, const std::string& message)
        : std::runtime_error(message), status(status) {}
    int32_t status;
};

[[noreturn]] inline void fail(int32_t status, const std::string& message) {
    throw Failure(status, message);
}

inline void write_error(rt_error* err, int32_t status, const char* message) noexcept {
    if (!err) return;
    err->status = status;
    size_t i = 0;
    if (message) {
        for (; message[i] != '\0' && i + 1 < sizeof(err->message); ++i) err->message[i] = message[i];
    }
    err->message[i] = '\0';
}

inline void clear_error(rt_error* err) noexcept { write_error(err, RT_OK, ""); }

// Overflow-checked ceil(a / b); b must be non-zero.
inline uint64_t ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

// Upper bounds enforced by the validator (ABI v1).
inline constexpr uint32_t kMaxSeqsPerPlan = 256;
inline constexpr uint32_t kMaxTokensPerPlan = 1u << 20;
inline constexpr uint32_t kMaxBlockTableLen = 1u << 22;
inline constexpr uint32_t kMaxDrafts = 16;
inline constexpr uint32_t kMaxInFlight = 3;

// K/V layout inside one page (f32 storage in the first draft), ABI v2.
// Every attention layer that owns KV (kv_source == -1) gets a slot; a slot
// holds [kv: 0=K, 1=V][slot in page][kv_head][head_dim] with that layer's
// own kv_heads and head_dim. Slots are concatenated in model-layer order.
// Layers with kv_source >= 0 map to their source layer's slot.
struct KvSlot {
    uint64_t base = 0;      // float offset of this slot inside a page
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t model_layer = 0;
};

struct KvLayout {
    uint32_t page_tokens = 0;
    std::vector<KvSlot> slots;
    std::vector<int32_t> layer_slot;  // model layer -> slot index, -1 if no KV

    uint64_t page_floats() const {
        uint64_t n = 0;
        for (const KvSlot& s : slots) n += 2ull * page_tokens * s.kv_heads * s.head_dim;
        return n;
    }
    // Offset of the first float of (kv, slot-in-page, head) for KV slot `slot`.
    uint64_t offset(uint32_t slot, uint32_t kv, uint32_t page_slot, uint32_t head) const {
        const KvSlot& s = slots[slot];
        return s.base + ((uint64_t(kv) * page_tokens + page_slot) * s.kv_heads + head) * s.head_dim;
    }
};

}  // namespace rt

// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_internal.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Internal helpers shared by every rt engine translation unit. PROPOSED.
#pragma once
#include "rt_abi.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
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

// Diagnostic message builder. Every failure message in the engine follows one
// shape so a developer can act on it without a debugger:
//
//   <site>: <what is wrong> (<key>=<value>, <key>=<value>)
//
// <site> is the ABI function or the component that refused, the middle names
// the field or rule, and the tail carries the offending value next to the
// value that was expected. No stack traces, no prose. Checked by test_diag.
class Diag {
public:
    explicit Diag(std::string head) : s_(std::move(head)) {}
    Diag& kv(const char* key, const std::string& value) {
        s_ += open_ ? ", " : " (";
        open_ = true;
        s_ += key;
        s_ += '=';
        s_ += value;
        return *this;
    }
    Diag& kv(const char* key, const char* value) { return kv(key, std::string(value ? value : "NULL")); }
    template <typename T>
    Diag& kv(const char* key, T value) {
        return kv(key, std::to_string(value));
    }
    std::string str() const { return open_ ? s_ + ")" : s_; }
    operator std::string() const { return str(); }

private:
    std::string s_;
    bool open_ = false;
};

[[noreturn]] inline void fail(int32_t status, const Diag& d) { throw Failure(status, d.str()); }

// Name of an RT_* status for messages.
inline const char* status_name(int32_t status) noexcept {
    switch (status) {
        case RT_OK: return "RT_OK";
        case RT_INVALID_ARGUMENT: return "RT_INVALID_ARGUMENT";
        case RT_STALE_REF: return "RT_STALE_REF";
        case RT_OUT_OF_PAGES: return "RT_OUT_OF_PAGES";
        case RT_BUSY: return "RT_BUSY";
        case RT_NOT_READY: return "RT_NOT_READY";
        case RT_UNSUPPORTED: return "RT_UNSUPPORTED";
        case RT_INTERNAL: return "RT_INTERNAL";
        case RT_SHUTDOWN: return "RT_SHUTDOWN";
        case RT_UNKNOWN_TICKET: return "RT_UNKNOWN_TICKET";
        default: return "RT_?";
    }
}

// Copies `message` into the fixed ABI buffer. A message that does not fit is
// cut and ends in "..." so the reader can tell it was cut.
inline void write_error(rt_error* err, int32_t status, const char* message) noexcept {
    if (!err) return;
    err->status = status;
    const size_t cap = sizeof(err->message);
    size_t i = 0;
    if (message) {
        for (; message[i] != '\0' && i + 1 < cap; ++i) err->message[i] = message[i];
        if (message[i] != '\0') {
            err->message[cap - 4] = '.';
            err->message[cap - 3] = '.';
            err->message[cap - 2] = '.';
        }
    }
    err->message[i] = '\0';
}

inline void clear_error(rt_error* err) noexcept { write_error(err, RT_OK, ""); }

// a + b, refused in the same way as checked_mul when the sum does not fit in 64 bits (packet MEM-1).
inline uint64_t checked_add(uint64_t a, uint64_t b, const char* what) {
    if (b > UINT64_MAX - a) fail(RT_INVALID_ARGUMENT, Diag(std::string(what) + ": the sum is above 64 bits").kv("a", a).kv("b", b));
    return a + b;
}

// a * b, refused (RT_INVALID_ARGUMENT, naming `what`) when the product does not fit in 64 bits. For byte and element
// counts made from caller-chosen sizes (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
inline uint64_t checked_mul(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > UINT64_MAX / a)
        fail(RT_INVALID_ARGUMENT, Diag(std::string(what) + ": the product does not fit in 64 bits").kv("a", a).kv("b", b));
    return a * b;
}

// `v` as an int: an MLX shape dimension or slice bound is an int, and a larger value narrowed silently would name
// another element. Refused (RT_INVALID_ARGUMENT, naming `what`) above INT32_MAX.
inline int checked_int(uint64_t v, const char* what) {
    if (v > uint64_t(INT32_MAX))
        fail(RT_INVALID_ARGUMENT, Diag(std::string(what) + ": does not fit a 32-bit signed dimension")
                                      .kv("got", v)
                                      .kv("limit", uint64_t(INT32_MAX)));
    return int(v);
}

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
    // Packet FX-5a (ONE_MIND.md 3.4.5.5). Under RT_MATH_FIXED a K/V row is head_dim int32 mantissas and one int32
    // exponent (rt_fx_attn.h's FxKvLayout), so a slot is 2 P Hkv (D + 1) words, the slots in the order above.
    uint64_t fx_slot_words(uint32_t slot) const {
        const KvSlot& s = slots[slot];
        return 2ull * page_tokens * s.kv_heads * (uint64_t(s.head_dim) + 1);
    }
    uint64_t fx_base(uint32_t slot) const {  // the slot's first word inside an FX page
        uint64_t n = 0;
        for (uint32_t i = 0; i < slot; ++i) n += fx_slot_words(i);
        return n;
    }
    uint64_t fx_page_words() const { return fx_base(uint32_t(slots.size())); }
    // The page in the pool's elements: the pool stays a bfloat16 (two-byte) array of opaque storage under every math,
    // so an FX page of W words is 2 W elements. The engine and the executor both size the pool with this.
    uint64_t page_elements(uint32_t math) const { return math == RT_MATH_FIXED ? 2 * fx_page_words() : page_floats(); }
};

}  // namespace rt

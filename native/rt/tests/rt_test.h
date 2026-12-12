// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/rt_test.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Minimal test harness shared by native/rt/tests/*.cpp. No framework.
#pragma once
#include "../rt_internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace rt_test {

inline int& failures() { static int n = 0; return n; }
inline std::vector<std::pair<const char*, std::function<void()>>>& registry() {
    static std::vector<std::pair<const char*, std::function<void()>>> r;
    return r;
}
struct Register {
    Register(const char* name, std::function<void()> fn) { registry().emplace_back(name, std::move(fn)); }
};

inline int run_all() {
    for (auto& [name, fn] : registry()) {
        int before = failures();
        try {
            fn();
        } catch (const rt::Failure& e) {
            std::fprintf(stderr, "  unexpected rt::Failure(%d): %s\n", e.status, e.what());
            ++failures();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unexpected exception: %s\n", e.what());
            ++failures();
        }
        std::printf("%s %s\n", failures() == before ? "PASS" : "FAIL", name);
    }
    std::printf("%zu tests, %d failures\n", registry().size(), failures());
    return failures() == 0 ? 0 : 1;
}

}  // namespace rt_test

#define RT_TEST(name)                                                   \
    static void name();                                                 \
    static rt_test::Register name##_reg(#name, name);                   \
    static void name()

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "  CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++rt_test::failures();                                                   \
        }                                                                            \
    } while (0)

// Expects `expr` to throw rt::Failure with the given RT_* status.
#define CHECK_FAILS(expr, want_status)                                               \
    do {                                                                             \
        bool threw_ = false;                                                         \
        try { (void)(expr); } catch (const rt::Failure& e_) {                        \
            threw_ = true;                                                           \
            if (e_.status != (want_status)) {                                        \
                std::fprintf(stderr, "  %s:%d: status %d, want %d (%s)\n", __FILE__, \
                             __LINE__, e_.status, (want_status), e_.what());         \
                ++rt_test::failures();                                               \
            }                                                                        \
        }                                                                            \
        if (!threw_) {                                                               \
            std::fprintf(stderr, "  %s:%d: no rt::Failure from %s\n", __FILE__, __LINE__, #expr); \
            ++rt_test::failures();                                                   \
        }                                                                            \
    } while (0)

// ABI v2 layer builders shared by the tests.
inline rt_layer_desc rt_attn_layer(uint32_t q, uint32_t kv, uint32_t hd, uint32_t rope_dims,
                                   uint32_t window = 0, uint32_t mlp = RT_MLP_DENSE) {
    rt_layer_desc l{};
    l.kind = window ? RT_LAYER_SLIDING_ATTENTION : RT_LAYER_FULL_ATTENTION;
    l.mlp_kind = mlp;
    l.window = window;
    l.q_heads = q;
    l.kv_heads = kv;
    l.head_dim = hd;
    l.attn_scale = 1.0f / std::sqrt(float(hd));
    l.kv_source = -1;
    if (rope_dims) {  // v1 semantics: interleaved pairs, exponent over rope_dims
        l.position_scheme = RT_POS_ROPE;
        l.rope_dims = rope_dims;
        l.rope_freq_dims = rope_dims;
        l.rope_layout = RT_ROPE_INTERLEAVED;
        l.rope_theta = 10000.0f;
    }
    return l;
}

inline rt_layer_desc rt_state_layer(uint64_t state_bytes, uint32_t kind = RT_LAYER_GATED_DELTA) {
    rt_layer_desc l{};
    l.kind = kind;
    l.mlp_kind = RT_MLP_DENSE;
    l.kv_source = -1;
    l.state_bytes = state_bytes;
    return l;
}

#define RT_TEST_MAIN() \
    int main() { return rt_test::run_all(); }

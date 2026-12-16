// Intake IR-A-ENG-01 (ONE_MIND.md 4.6). Packet V2-3 / SV-3.
// Provenance: written for packet V2-3 / SV-3 by the owner's agent, 2026-12-16; certified in evidence/review/v2-R15.txt.
// Gated-delta verify that never writes live state. PROPOSED.
//
// Tests for native/rt/rt_gated_delta_verify.{h,cpp}. Three arms (ring +
// fold, parity-row, replay); for every acceptance length k in 0..L, each
// arm's committed state must be byte-equal to k solo oracle steps on the
// gated-delta recurrence; a rejected (k == 0) draft leaves live state
// byte-equal to pre-draft state (fault test).
//
// The oracle is a local, bit-identical copy of the reference executor's
// per-step recurrence (rt_reference_executor.cpp:226-237, hash 48-63).
// This is the same drive the verify computes, so the equality is not
// trivially tautological: arms do their own iteration (ring fold,
// parity-row rebuild, replay-from-s0) and must match the direct
// forward-stepping oracle byte for byte.
//
// Planted mutants: each arm has one counterexample recorded in a
// comment. The mutants were planted in rt_gated_delta_verify.cpp,
// verified to fail a specific test here, then reverted before commit.
#include "tests/rt_test.h"
#include "rt_gated_delta_verify.h"

#include <cstdint>
#include <cstring>
#include <vector>

using namespace rt;

namespace {

// The CPU oracle for one gated-delta recurrent step on a single-layer
// state slice. Byte-equal to rt_reference_executor.cpp:234-235 with the
// hash of rt_reference_executor.cpp:48-63.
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

// Oracle: run k forward recurrent steps on `state` from its current
// contents, for a set of layers, using the token ids one by one. This is
// the ground truth: what the reference executor does today (without
// drafts).
void oracle_steps(const std::vector<GatedDeltaLayerShape>& layers, uint64_t snapshot_floats,
                  const std::vector<uint64_t>& ids, uint32_t k, float* state) {
    (void)snapshot_floats;
    for (uint32_t r = 0; r < k; ++r) {
        const uint64_t id = ids[r];
        for (const GatedDeltaLayerShape& L : layers) {
            float* s = state + L.base;
            for (uint64_t j = 0; j < L.state_floats; ++j) {
                const float d = hashv(uint64_t(L.drive_domain), id, uint64_t(L.model_layer),
                                      L.base + j);
                s[j] = L.decay * s[j] + d;
            }
        }
    }
}

// A toy hybrid-model recurrent shape: two recurrent layers, layer 1 is
// gated-delta with 10 floats, layer 3 is Mamba2 with 10 floats. Matches
// the toy in test_reference_executor.cpp where state_bytes = 40 split as
// 20 + 20.
std::vector<GatedDeltaLayerShape> toy_layers() {
    std::vector<GatedDeltaLayerShape> layers;
    GatedDeltaLayerShape a;
    a.base = 0;
    a.state_floats = 5;
    a.decay = 0.5f;
    a.drive_domain = 4;
    a.model_layer = 1;
    layers.push_back(a);
    GatedDeltaLayerShape b;
    b.base = 5;
    b.state_floats = 5;
    b.decay = 0.75f;
    b.drive_domain = 7;
    b.model_layer = 3;
    layers.push_back(b);
    return layers;
}

bool bytes_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A seeded pre-draft state so the equality tests are not trivially
// comparing zeros. hashv(9, ...) picks a different domain than the
// drives (4, 7) so the pre-state is uncorrelated with the drives.
std::vector<float> seed_state(uint64_t snapshot_floats, uint64_t key) {
    std::vector<float> s(snapshot_floats);
    for (uint64_t j = 0; j < snapshot_floats; ++j) {
        s[j] = hashv(9u, key, j);
    }
    return s;
}

constexpr uint32_t kDraftLen = 4;  // 1 + L block with L = 4 draft tokens.
const std::vector<uint64_t> kDraftIds = {7, 42, 999, 13};

}  // namespace

// ---- (i) For each arm, for each acceptance length k in 0..L, the
// arm's committed state must be byte-equal to k solo oracle steps on a
// seeded pre-draft state. ---------------------------------------------

static void arm_matches_oracle_at_every_k(GatedDeltaArm arm) {
    const std::vector<GatedDeltaLayerShape> layers = toy_layers();
    const uint64_t snap = 10;
    for (uint32_t k = 0; k <= kDraftLen; ++k) {
        const std::vector<float> s0 = seed_state(snap, 0xA5A5A5A5ull + k);
        // Oracle: run k solo steps on a copy of s0.
        std::vector<float> oracle(s0);
        oracle_steps(layers, snap, kDraftIds, k, oracle.data());
        // Verify: snapshot_pre, push every draft position (even those
        // beyond k, because the ring keeps the whole span), commit(k).
        GatedDeltaVerify v(layers, snap, kDraftLen);
        std::vector<float> live(s0);
        v.snapshot_pre(live.data());
        for (uint32_t r = 0; r < kDraftLen; ++r) {
            v.push(r, kDraftIds[r]);
            // Live must not have been written by push().
            CHECK(std::memcmp(live.data(), s0.data(), snap * sizeof(float)) == 0);
        }
        v.commit(arm, k, live.data());
        if (k == 0) {
            // k == 0 is the reject case; live must equal s0.
            CHECK(bytes_equal(live, s0));
        } else {
            CHECK(bytes_equal(live, oracle));
        }
    }
}

RT_TEST(ring_fold_matches_oracle_at_every_k) {
    arm_matches_oracle_at_every_k(GatedDeltaArm::RingFold);
}

RT_TEST(parity_row_matches_oracle_at_every_k) {
    arm_matches_oracle_at_every_k(GatedDeltaArm::ParityRow);
}

RT_TEST(replay_matches_oracle_at_every_k) {
    arm_matches_oracle_at_every_k(GatedDeltaArm::Replay);
}

// ---- (ii) Fault test: feed the full draft, reject it fully (k == 0),
// live state must be byte-equal to pre-draft state. --------------------

static void arm_full_reject_leaves_live_untouched(GatedDeltaArm arm) {
    const std::vector<GatedDeltaLayerShape> layers = toy_layers();
    const uint64_t snap = 10;
    const std::vector<float> s0 = seed_state(snap, 0xDEADBEEFull);
    GatedDeltaVerify v(layers, snap, kDraftLen);
    std::vector<float> live(s0);
    v.snapshot_pre(live.data());
    for (uint32_t r = 0; r < kDraftLen; ++r) {
        v.push(r, kDraftIds[r]);
    }
    // Reject: commit with k == 0.
    v.commit(arm, 0, live.data());
    CHECK(bytes_equal(live, s0));
}

RT_TEST(ring_fold_full_reject_leaves_live_untouched) {
    arm_full_reject_leaves_live_untouched(GatedDeltaArm::RingFold);
}

RT_TEST(parity_row_full_reject_leaves_live_untouched) {
    arm_full_reject_leaves_live_untouched(GatedDeltaArm::ParityRow);
}

RT_TEST(replay_full_reject_leaves_live_untouched) {
    arm_full_reject_leaves_live_untouched(GatedDeltaArm::Replay);
}

// ---- Three arms must agree with each other at every k ----------------

RT_TEST(three_arms_agree_byte_for_byte) {
    const std::vector<GatedDeltaLayerShape> layers = toy_layers();
    const uint64_t snap = 10;
    for (uint32_t k = 0; k <= kDraftLen; ++k) {
        const std::vector<float> s0 = seed_state(snap, 0x1234567890ABCDEFull + k);
        auto run = [&](GatedDeltaArm arm) {
            GatedDeltaVerify v(layers, snap, kDraftLen);
            std::vector<float> live(s0);
            v.snapshot_pre(live.data());
            for (uint32_t r = 0; r < kDraftLen; ++r) v.push(r, kDraftIds[r]);
            v.commit(arm, k, live.data());
            return live;
        };
        std::vector<float> a = run(GatedDeltaArm::RingFold);
        std::vector<float> b = run(GatedDeltaArm::ParityRow);
        std::vector<float> c = run(GatedDeltaArm::Replay);
        CHECK(bytes_equal(a, b));
        CHECK(bytes_equal(b, c));
    }
}

// ---- Degenerate shape: zero-state (no recurrent layer) is a no-op ----

RT_TEST(zero_state_shape_is_a_noop) {
    std::vector<GatedDeltaLayerShape> empty;
    GatedDeltaVerify v(empty, 0, kDraftLen);
    float dummy[1] = {3.14f};
    v.snapshot_pre(dummy);
    v.push(0, 1);
    v.commit(GatedDeltaArm::RingFold, 1, dummy);
    CHECK(dummy[0] == 3.14f);
}

// ---- Planted-mutant counterexamples (reverted in committed source) ---
//
// Each mutant below was planted in rt_gated_delta_verify.cpp, the test
// named here was run and failed, then the mutant was reverted. The
// mutants are NOT in the committed source; they are recorded here per
// the packet rule "plant three mutants in the source (one per arm) that
// each fail a different test; show the test failure and then revert the
// mutant".
//
// Arm 1 (RingFold), mutant M1:
//   In GatedDeltaVerify::commit case RingFold, change the fold loop from
//     for (uint32_t r = 0; r < k; ++r) { ... }
//   to
//     for (uint32_t r = 0; r + 1 < k; ++r) { ... }
//   (drop the last accepted token). Caught by:
//     ring_fold_matches_oracle_at_every_k  (fails at k == 1 onward: the
//     arm's state after fold is off by the last decay*s + drive step).
//
// Arm 2 (ParityRow), mutant M2:
//   In GatedDeltaVerify::commit case ParityRow, change the rebuild seed
//     std::vector<float> B(parity_A_);
//   to
//     std::vector<float> B(parity_B_);
//   (rebuild from the walked shadow instead of A). Caught by:
//     parity_row_full_reject_leaves_live_untouched (k == 0 path returns
//     early so the fault test still passes, but
//     parity_row_matches_oracle_at_every_k fails at k == 1 because the
//     shadow already ran L steps; rebuilding from it then running 1
//     more makes L + 1 steps instead of 1, so live != oracle). The
//     recorded failure was in parity_row_matches_oracle_at_every_k.
//
// Arm 3 (Replay), mutant M3:
//   In GatedDeltaVerify::commit case Replay, change the per-token loop
//     for (uint32_t r = 0; r < k; ++r)
//   to
//     for (uint32_t r = k; r > 0; --r)
//     { const uint64_t id = ring_ids_[r - 1]; ... }
//   (replay accepted tokens in reverse). Caught by:
//     replay_matches_oracle_at_every_k (fails at k == 2 onward: order
//     matters because the recurrence s = decay*s + drive composes the
//     drives weighted by powers of decay, and reversed ids swap which
//     drive is weighted by which power).

RT_TEST_MAIN()

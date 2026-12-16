// Intake IR-A-ENG-01 (ONE_MIND.md 4.6). Packet V2-3 / SV-3.
// Provenance: written for packet V2-3 / SV-3 by the owner's agent, 2026-12-16; certified in evidence/review/v2-R15.txt.
// Gated-delta verify that never writes live state. PROPOSED.
//
// The three arms (ring + fold, parity-row, replay) are implemented here.
// Each arm's commit(k) writes bitwise-equal state to k solo oracle steps
// on the hashv-domain drive; the arithmetic order is identical across
// arms by construction (every arm iterates tokens r = 0..k-1, layers li
// ascending, float index j ascending, applying s = decay * s + drive).
// A difference between arms is therefore a bug in that arm.
//
// The oracle's drive is hashv(dom, id, li, j) with j the absolute float
// offset in the snapshot (state_off_[li] + layer-local index). This file
// copies the hash so the verify's drive is bitwise equal to the executor's
// (rt_reference_executor.cpp:48-63, 234-235).
#include "rt_gated_delta_verify.h"

#include <cstring>

namespace {
// memcpy with a null pointer is undefined even for zero bytes, and a state of
// zero floats has empty buffers (data() may be null). UBSan on Linux found it
// in zero_state_shape_is_a_noop (certifier, review v2-R15 F3).
void copy_floats(float* dst, const float* src, size_t n) {
    if (n != 0) {
        std::memcpy(dst, src, n * sizeof(float));
    }
}
}  // namespace

namespace rt {
namespace {

// Same splitmix64 as rt_reference_executor.cpp:48-53. Keeping this as a
// local copy (and not reaching into the executor) is deliberate: the
// verify is a separate translation unit and its drive must be byte-equal
// to the oracle's by construction, not by call. A test fails loud if the
// two ever drift (test_gated_delta_verify: zero_accept_live_untouched and
// solo_step_matches_ring_fold).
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

}  // namespace

GatedDeltaVerify::GatedDeltaVerify(std::vector<GatedDeltaLayerShape> layers,
                                   uint64_t snapshot_floats, uint32_t draft_len)
    : layers_(std::move(layers)), snapshot_floats_(snapshot_floats), draft_len_(draft_len) {
    if (draft_len_ == 0) fail(RT_INVALID_ARGUMENT, "gated_delta_verify: draft_len must be > 0");
    ring_drive_.assign(uint64_t(draft_len_) * snapshot_floats_, 0.0f);
    ring_ids_.assign(draft_len_, 0);
    parity_A_.assign(snapshot_floats_, 0.0f);
    parity_B_.assign(snapshot_floats_, 0.0f);
    replay_s0_.assign(snapshot_floats_, 0.0f);
}

float GatedDeltaVerify::drive(const GatedDeltaLayerShape& L, uint64_t id, uint64_t j) const {
    return hashv(uint64_t(L.drive_domain), id, uint64_t(L.model_layer), j);
}

void GatedDeltaVerify::snapshot_pre(const float* live) {
    copy_floats(parity_A_.data(), live, snapshot_floats_);
    // Parity B starts equal to A; the draft walk will advance it.
    copy_floats(parity_B_.data(), live, snapshot_floats_);
    copy_floats(replay_s0_.data(), live, snapshot_floats_);
}

void GatedDeltaVerify::push(uint32_t r, uint64_t id) {
    if (r >= draft_len_)
        fail(RT_INVALID_ARGUMENT, Diag("gated_delta_verify: draft position out of range")
                                      .kv("r", r)
                                      .kv("draft_len", draft_len_));
    ring_ids_[r] = id;
    // Fill the ring row for this draft position with the layer drives,
    // layers ascending then float index ascending inside each layer. The
    // row covers every float of the full snapshot; non-recurrent layers
    // do not appear because layers_ was built from the recurrent layers
    // only (the caller filters). Layer-internal j runs 0..state_floats-1
    // and the absolute float offset is layers_[li].base + j.
    float* row = ring_drive_.data() + uint64_t(r) * snapshot_floats_;
    for (const GatedDeltaLayerShape& L : layers_) {
        for (uint64_t j = 0; j < L.state_floats; ++j) {
            row[L.base + j] = drive(L, id, L.base + j);
        }
    }
    // Parity-row arm: advance the shadow in place. The parity bit (= the
    // "which row is live" selector) does not flip until commit() on
    // accept; A is still the pre-push state. On commit() this B is
    // discarded and rebuilt deterministically from A so the two arms (B
    // after a draft walk; B rebuilt by commit) are byte-equal at every k.
    for (const GatedDeltaLayerShape& L : layers_) {
        float* B = parity_B_.data() + L.base;
        for (uint64_t j = 0; j < L.state_floats; ++j) {
            B[j] = L.decay * B[j] + drive(L, id, L.base + j);
        }
    }
}

void GatedDeltaVerify::commit(GatedDeltaArm arm, uint32_t k, float* live) const {
    if (k > draft_len_)
        fail(RT_INVALID_ARGUMENT, Diag("gated_delta_verify: accept length above draft_len")
                                      .kv("k", k)
                                      .kv("draft_len", draft_len_));
    // k == 0: reject the whole draft. By contract, live stays untouched.
    if (k == 0) return;

    switch (arm) {
        case GatedDeltaArm::RingFold: {
            // Fold: start from pre-push state (which is still in `live`
            // because push() does not write live) and iterate the ring
            // forward: for r in 0..k { s = decay * s + ring[r] }. One
            // pass over the ring, then memcpy live <- scratch. The
            // scratch here is a local std::vector so the function is
            // const; the live pointer is written once at the end.
            std::vector<float> scratch(live, live + snapshot_floats_);
            for (uint32_t r = 0; r < k; ++r) {
                const float* row = ring_drive_.data() + uint64_t(r) * snapshot_floats_;
                for (const GatedDeltaLayerShape& L : layers_) {
                    float* s = scratch.data() + L.base;
                    const float* d = row + L.base;
                    for (uint64_t j = 0; j < L.state_floats; ++j) {
                        s[j] = L.decay * s[j] + d[j];
                    }
                }
            }
            copy_floats(live, scratch.data(), snapshot_floats_);
            return;
        }

        case GatedDeltaArm::ParityRow: {
            // Parity flip on accept. B is rebuilt from A so a partial
            // accept replays the scan from k' = 0..k, matching the
            // ExLlamaV3 semantics (gated_delta_net.py:48-140: "full
            // accept flips parity, partial accept replays the scan").
            // The rebuild walks the first k tokens of ring_ids_ forward
            // from A into a local scratch, then writes live.
            std::vector<float> B(parity_A_);
            for (uint32_t r = 0; r < k; ++r) {
                const uint64_t id = ring_ids_[r];
                for (const GatedDeltaLayerShape& L : layers_) {
                    float* s = B.data() + L.base;
                    for (uint64_t j = 0; j < L.state_floats; ++j) {
                        s[j] = L.decay * s[j] + drive(L, id, L.base + j);
                    }
                }
            }
            copy_floats(live, B.data(), snapshot_floats_);
            return;
        }

        case GatedDeltaArm::Replay: {
            // Replay: start from the saved s0, apply k forward steps
            // through the recurrent update into a scratch, commit by
            // memcpy. The draft walk's own scratch (none in this arm;
            // the push() path for Replay writes nothing besides the ring
            // id used by every arm) is independent of live by
            // construction.
            std::vector<float> s(replay_s0_);
            for (uint32_t r = 0; r < k; ++r) {
                const uint64_t id = ring_ids_[r];
                for (const GatedDeltaLayerShape& L : layers_) {
                    float* p = s.data() + L.base;
                    for (uint64_t j = 0; j < L.state_floats; ++j) {
                        p[j] = L.decay * p[j] + drive(L, id, L.base + j);
                    }
                }
            }
            copy_floats(live, s.data(), snapshot_floats_);
            return;
        }
    }
    fail(RT_INVALID_ARGUMENT, Diag("gated_delta_verify: unknown arm").kv("arm", uint32_t(arm)));
}

}  // namespace rt

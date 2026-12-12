// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_position.h.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// Positional transforms on the rotary pairs of one head vector: RoPE and TPPE.
// PROPOSED. Shared by the reference executor and the RoPE/TPPE A/B tests.
#pragma once
#include "rt_internal.h"

#include <vector>

namespace rt {

// TPPE state after `pos` steps of the frozen recurrence from the origin.
struct TppePoint {
    double fast = 0.0;         // unwrapped theta_f
    double slow = 0.0;         // unwrapped theta_s
    double revolutions = 0.0;  // w = (fast + slow) / 2pi
    double radius_h = 0.0;     // hyperbolic radial distance u
    double rho = 0.0;          // Poincare radius tanh(u / 2), < 1
    double margin = 1.0;       // 1 - rho, > 0
};

// Phases for absolute positions 0..N, extended on demand. Validates the
// geometry at every step and fails (RT_INTERNAL) instead of clamping on a
// non-finite state, a phase retreat, a radius that fails to grow while w
// grows, rho rounding to 1 or a nonpositive margin (TPPE-RADIUS-RULING.md).
class TppeTable {
public:
    explicit TppeTable(const rt_tppe_desc& desc);  // RT_INVALID_ARGUMENT on a bad desc
    const TppePoint& at(uint32_t pos);
    const rt_tppe_desc& desc() const { return desc_; }

private:
    TppePoint make(double fast, double slow) const;
    rt_tppe_desc desc_;
    std::vector<TppePoint> points_;
};

// Validate one layer's position fields (see rt_abi.h). RT_INVALID_ARGUMENT.
void validate_position(const rt_layer_desc& layer, uint32_t index, bool have_tppe);

// Rotation angle of rotary pair `pair` at absolute position `pos`, and the
// radial scale of the rotated components (1 for RoPE). Exposed for tests.
double position_angle(const rt_layer_desc& layer, uint32_t pos, uint32_t pair, TppeTable* tppe);
double position_scale(const rt_layer_desc& layer, uint32_t pos, TppeTable* tppe);

// Rotate the rotary pairs of `x` by explicit per-pair angles and scale them.
void rotate_pairs(float* x, const rt_layer_desc& layer, const double* angles, double scale);

// Rotate (and for TPPE radially scale) the rotary pairs of one head vector
// `x` of length layer.head_dim at absolute position `pos`. No-op for NoPE.
// Angles are computed in double; the vector stays f32.
void apply_position(float* x, const rt_layer_desc& layer, uint32_t pos, TppeTable* tppe);

}  // namespace rt

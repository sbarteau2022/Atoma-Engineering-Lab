// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_position.cpp.
// Intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// RoPE and TPPE positional transforms. PROPOSED.
//
// TPPE follows, term for term:
//  - recurrence: globalmind-runtime/src/tppe.rs `TppeState::step` (frozen
//    spec §1 2:1 resonant pair), one step per absolute position;
//  - radial laws and the u / rho / margin coordinates: tppe.rs
//    `from_components` and TPPE-RADIUS-RULING.md;
//  - per-pair angles and the radial scale of the rotated components:
//    harness frontier/tppe_pages.py `_angle` / `encode_key`.
#include "rt_position.h"

#include <cmath>
#include <string>

namespace rt {
namespace {

constexpr double kTau = 6.283185307179586476925286766559;

bool finite_all(std::initializer_list<double> xs) {
    for (double x : xs)
        if (!std::isfinite(x)) return false;
    return true;
}

// Indices of the two components of rotary pair i.
inline void pair_index(const rt_layer_desc& L, uint32_t i, uint32_t& a, uint32_t& b) {
    if (L.rope_layout == RT_ROPE_INTERLEAVED) {
        a = 2 * i;
        b = 2 * i + 1;
    } else {
        a = i;
        b = i + L.rope_split;
    }
}

}  // namespace

TppeTable::TppeTable(const rt_tppe_desc& d) : desc_(d) {
    if (d.arm != RT_TPPE_MULTISCALE_SPIRAL_V3 && d.arm != RT_TPPE_TWO_ANGLE_V2)
        fail(RT_INVALID_ARGUMENT, "tppe: unknown arm");
    if (d.radial_law != RT_TPPE_LINEAR_LOG_V1 && d.radial_law != RT_TPPE_LOG_V1)
        fail(RT_INVALID_ARGUMENT, "tppe: unknown radial_law");
    if (!finite_all({d.omega_fast, d.omega_slow, d.coupling_fast, d.coupling_slow, d.drive_fast,
                     d.drive_slow, d.radial_start, d.radial_span, d.radial_gain, d.multiscale_base}))
        fail(RT_INVALID_ARGUMENT, "tppe: non-finite parameter");
    if (d.radial_start < 0.0 || !(d.radial_span > 0.0))
        fail(RT_INVALID_ARGUMENT, "tppe: radial_start must be >= 0 and radial_span > 0");
    if (d.radial_gain < 0.0) fail(RT_INVALID_ARGUMENT, "tppe: radial_gain must be >= 0");
    if (!(d.multiscale_base > 1.0)) fail(RT_INVALID_ARGUMENT, "tppe: multiscale_base must be > 1");
    points_.push_back(make(0.0, 0.0));
}

TppePoint TppeTable::make(double fast, double slow) const {
    TppePoint p;
    p.fast = fast;
    p.slow = slow;
    p.revolutions = (fast + slow) / kTau;
    if (!std::isfinite(p.revolutions) || p.revolutions < 0.0)
        fail(RT_INTERNAL, "tppe: cumulative revolutions must be finite and >= 0");
    const double w = p.revolutions;
    const double growth = desc_.radial_law == RT_TPPE_LINEAR_LOG_V1 ? 0.35 * w + 0.65 * std::log1p(w)
                                                                    : std::log1p(w);
    p.radius_h = desc_.radial_start + desc_.radial_span * growth;
    p.rho = std::tanh(p.radius_h / 2.0);
    p.margin = 1.0 - p.rho;
    if (!finite_all({p.radius_h, p.rho, p.margin}) || !(p.rho >= 0.0) || !(p.rho < 1.0) ||
        !(p.margin > 0.0))
        fail(RT_INTERNAL, Diag("tppe: radius left the Poincare ball; rho rounds to 1 or is non-finite")
                              .kv("revolutions", w)
                              .kv("radius_h", p.radius_h)
                              .kv("radial_span", desc_.radial_span));
    return p;
}

const TppePoint& TppeTable::at(uint32_t pos) {
    while (points_.size() <= pos) {
        const TppePoint& cur = points_.back();
        const double psi = cur.fast - 2.0 * cur.slow;
        const double s = std::sin(psi);
        const double nf = cur.fast + desc_.drive_fast + desc_.omega_fast - desc_.coupling_fast * s;
        const double ns = cur.slow + desc_.drive_slow + desc_.omega_slow + desc_.coupling_slow * s;
        TppePoint next = make(nf, ns);
        if (next.revolutions < cur.revolutions)
            fail(RT_INTERNAL, "tppe: phase retreated at position " + std::to_string(points_.size()));
        if (next.revolutions > cur.revolutions &&
            (next.radius_h <= cur.radius_h || next.rho <= cur.rho))
            fail(RT_INTERNAL, "tppe: radius failed strict spiral expansion at position " +
                                  std::to_string(points_.size()));
        points_.push_back(next);
    }
    return points_[pos];
}

void validate_position(const rt_layer_desc& L, uint32_t index, bool have_tppe) {
    const std::string at = " (layer " + std::to_string(index) + ")";
    if (L.position_scheme == RT_POS_NONE) {
        if (L.rope_dims || L.rope_split || L.rope_freq_dims || L.rope_layout || L.rope_theta != 0.0f)
            fail(RT_INVALID_ARGUMENT, "NoPE layer has nonzero rope fields" + at);
        return;
    }
    if (L.position_scheme != RT_POS_ROPE && L.position_scheme != RT_POS_TPPE)
        fail(RT_INVALID_ARGUMENT, "unknown position_scheme" + at);
    if (L.position_scheme == RT_POS_TPPE && !have_tppe)
        fail(RT_INVALID_ARGUMENT, "TPPE layer without model.tppe" + at);
    if (L.rope_dims == 0 || L.rope_dims % 2 != 0)
        fail(RT_INVALID_ARGUMENT, "rope_dims must be even and > 0" + at);
    if (L.rope_layout == RT_ROPE_HALF_SPLIT) {
        if (L.rope_split < L.rope_dims / 2 || uint64_t(L.rope_split) + L.rope_dims / 2 > L.head_dim)
            fail(RT_INVALID_ARGUMENT, "rope_split must keep both halves inside head_dim" + at);
    } else if (L.rope_layout == RT_ROPE_INTERLEAVED) {
        if (L.rope_split != 0 || L.rope_dims > L.head_dim)
            fail(RT_INVALID_ARGUMENT, "interleaved rope needs rope_split 0 and rope_dims <= head_dim" + at);
    } else {
        fail(RT_INVALID_ARGUMENT, "unknown rope_layout" + at);
    }
    if (L.rope_freq_dims == 0) fail(RT_INVALID_ARGUMENT, "rope_freq_dims must be > 0" + at);
    if (L.position_scheme == RT_POS_ROPE && !(std::isfinite(L.rope_theta) && L.rope_theta > 0.0f))
        fail(RT_INVALID_ARGUMENT, "rope_theta must be finite and > 0" + at);
}

double position_scale(const rt_layer_desc& L, uint32_t pos, TppeTable* tppe) {
    if (L.position_scheme != RT_POS_TPPE) return 1.0;
    if (!tppe) fail(RT_INVALID_ARGUMENT, "position_scale: TPPE layer without a table");
    return 1.0 + tppe->desc().radial_gain * tppe->at(pos).rho;
}

double position_angle(const rt_layer_desc& L, uint32_t pos, uint32_t i, TppeTable* tppe) {
    if (L.position_scheme == RT_POS_TPPE) {
        if (!tppe) fail(RT_INVALID_ARGUMENT, "position_angle: TPPE layer without a table");
        const TppePoint& tp = tppe->at(pos);
        const uint32_t P = L.rope_dims / 2;
        const double phase = (i % 2 == 0) ? tp.fast : tp.slow;
        if (tppe->desc().arm == RT_TPPE_TWO_ANGLE_V2) {
            double a = std::fmod(phase, kTau);
            return a < 0.0 ? a + kTau : a;
        }
        return phase * std::pow(tppe->desc().multiscale_base, -double(i / 2) / double((P + 1) / 2));
    }
    return double(pos) * std::pow(double(L.rope_theta), -2.0 * double(i) / double(L.rope_freq_dims));
}

void rotate_pairs(float* x, const rt_layer_desc& L, const double* angles, double scale) {
    for (uint32_t i = 0; i < L.rope_dims / 2; ++i) {
        const double c = std::cos(angles[i]), s = std::sin(angles[i]);
        uint32_t ia, ib;
        pair_index(L, i, ia, ib);
        const double a = x[ia], b = x[ib];
        x[ia] = float(scale * (a * c - b * s));
        x[ib] = float(scale * (b * c + a * s));
    }
}

void apply_position(float* x, const rt_layer_desc& L, uint32_t pos, TppeTable* tppe) {
    if (L.position_scheme == RT_POS_NONE) return;
    const uint32_t P = L.rope_dims / 2;
    double angles_small[64];
    std::vector<double> angles_big;
    double* angles = angles_small;
    if (P > 64) {
        angles_big.resize(P);
        angles = angles_big.data();
    }
    for (uint32_t i = 0; i < P; ++i) angles[i] = position_angle(L, pos, i, tppe);
    rotate_pairs(x, L, angles, position_scale(L, pos, tppe));
}

}  // namespace rt

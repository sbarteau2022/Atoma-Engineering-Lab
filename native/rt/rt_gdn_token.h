// Provenance: the body is mlx-lm 0.32.2's packed gated-delta kernel (mlx_lm/models/gated_delta.py,
// _make_gated_delta_packed_kernel; MIT License, Copyright © 2023 Apple Inc.) with its loop over tokens taken out, ported
// 2026-12-27. The intake that named it: evidence/intake/kernel-sweep-2026-12/linear-attention-gdn.md §2.2.
// Consumer: rt_mlx_model_executor.cpp, for every update of one token a row.
//
// MLX 0.32.5's own update keeps one kernel for the whole process, and the engine fixes the one made for blocks of 8
// tokens (fix_gated_delta_chunk). For one token that kernel does the block's work with 7 places empty. Here a row
// (sequence, value head, value row) is the plain recurrence: S = S g; d = (v - S k) beta; S = S + d k; y = S q.
//
// Each row reads nothing of another, so its bits do not depend on how many sequences share the launch. The order of
// each sum is written out: 4 neighbours in turn, then pairs, inside a lane for the first 8 partial sums and by
// simd_shuffle_xor for the last 4. Whether the Metal compiler keeps it is shown on the GPU (tests/test_gdn_token.cpp and
// the executor's check_gated_delta_widths), not here.
#pragma once

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "mlx/mlx.h"

namespace rt {

// 32 lanes, 4 a value row, so 8 value rows a simdgroup and 32 state values a lane.
inline bool rt_gdn_token_takes(int Hk, int Hv, int Dk, int Dv) {
    return Dk == 128 && Dv > 0 && Dv % 8 == 0 && Hk > 0 && Hv > 0 && Hv % Hk == 0;
}

// q, k [N, 1, Hk, Dk], v [N, 1, Hv, Dv], g float32 and beta [N, 1, Hv], state float32 [N, Hv, Dv, Dk]. Returns the
// output [N, 1, Hv, Dv] in q's type and the state after the token.
inline std::pair<mlx::core::array, mlx::core::array> rt_gdn_token(
    const mlx::core::array& q, const mlx::core::array& k, const mlx::core::array& v, const mlx::core::array& g,
    const mlx::core::array& beta, const mlx::core::array& state, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto kernel = mx::fast::metal_kernel("rt_gdn_token", {"q", "k", "v", "g", "beta", "state_in"},
                                                      {"y", "state_out"}, R"METAL(
  constexpr int per_lane = DK / 4;
  const int n = thread_position_in_grid.z;
  const int hv = n % HV;
  const int hk = n / HV * HK + hv / (HV / HK);
  const int lane = thread_index_in_simdgroup;
  const int at = (lane & 3) * per_lane;
  const int row = n * DV + int(thread_position_in_grid.y) * 8 + lane / 4;

  float gt = g[n];
  float st[per_lane];
  float part[8];
  for (int p = 0; p < 8; ++p) {
    float acc = 0.0f;
    for (int i = p * 4; i < p * 4 + 4; ++i) {
      st[i] = state_in[row * DK + at + i] * gt;
      acc += st[i] * float(k[hk * DK + at + i]);
    }
    part[p] = acc;
  }
  float kv = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
  kv += simd_shuffle_xor(kv, 1);
  kv += simd_shuffle_xor(kv, 2);
  const float delta = (float(v[row]) - kv) * float(beta[n]);
  for (int p = 0; p < 8; ++p) {
    float acc = 0.0f;
    for (int i = p * 4; i < p * 4 + 4; ++i) {
      st[i] = st[i] + float(k[hk * DK + at + i]) * delta;
      acc += st[i] * float(q[hk * DK + at + i]);
    }
    part[p] = acc;
  }
  float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
  out += simd_shuffle_xor(out, 1);
  out += simd_shuffle_xor(out, 2);
  if ((lane & 3) == 0) {
    y[row] = static_cast<T>(out);
  }
  for (int i = 0; i < per_lane; ++i) {
    state_out[row * DK + at + i] = st[i];
  }
)METAL");
    // The kernel cannot report a broken rule, so the host does before launch.
    const auto bad = [](const char* what) { throw std::invalid_argument(std::string("rt_gdn_token: ") + what); };
    if (q.ndim() != 4 || v.ndim() != 4 || state.ndim() != 4) bad("q, v and the state have four axes");
    const int N = q.shape(0), Hk = q.shape(2), Dk = q.shape(3), Hv = v.shape(2), Dv = v.shape(3);
    if (!rt_gdn_token_takes(Hk, Hv, Dk, Dv)) bad("no kernel for this geometry");
    if (q.shape() != mx::Shape{N, 1, Hk, Dk} || k.shape() != q.shape() || v.shape() != mx::Shape{N, 1, Hv, Dv} ||
        g.shape() != mx::Shape{N, 1, Hv} || beta.shape() != g.shape() || state.shape() != mx::Shape{N, Hv, Dv, Dk})
        bad("the inputs are not one token a row of one geometry");
    if (g.dtype() != mx::float32 || state.dtype() != mx::float32) bad("g and the state are float32");
    if (state.size() > size_t(std::numeric_limits<int>::max())) bad("the state is above the kernel's 32-bit offsets");
    auto out = kernel({q, k, v, g, beta, state}, {v.shape(), state.shape()}, {q.dtype(), mx::float32},
                      {32, Dv / 8, N * Hv}, {32, 2, 1},
                      {{"T", q.dtype()}, {"DK", Dk}, {"DV", Dv}, {"HK", Hk}, {"HV", Hv}}, std::nullopt, false, s);
    return {out[0], out[1]};
}

}  // namespace rt

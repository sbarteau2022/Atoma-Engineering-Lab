// The gated-delta update of one token for each of B sequences, Metal only (rt_mlx_settings.gd_token = RT_MLX_GD_ONE_TOKEN,
// packet GDN-ONE). MLX's own kernel, fixed at eight tokens a tile for the prompts, does eight tokens' arithmetic for one.
// Provenance: the packed kernel of mlx-lm 0.32.2 (mlx_lm/models/gated_delta.py, _make_gated_delta_packed_kernel, MIT
// License, Copyright 2023 Apple Inc.), with its loop over tokens taken out.
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
// files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
// modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
// shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY
// OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
// THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// Eight rows of a head's state share a simdgroup, four lanes a row, 32 values a lane.
#pragma once

#include "mlx/mlx.h"

namespace rt {

inline mlx::core::fast::CustomKernelFunction gdn_one_kernel() {
    return mlx::core::fast::metal_kernel("rt_gdn_one", {"q", "k", "v", "g", "beta", "state_in"}, {"y", "state_out"}, R"METAL(
  constexpr int LANES = 4, PER = Dk / LANES, PARTS = PER / 4;
  const int n = thread_position_in_grid.z, seq = n / Hv, hv = n % Hv, hk = hv / (Hv / Hk);
  const int lane = thread_index_in_simdgroup % LANES;
  const int dv = thread_position_in_grid.y * (32 / LANES) + thread_index_in_simdgroup / LANES;
  const device InT* qr = q + (seq * Hk + hk) * Dk + lane * PER;
  const device InT* kr = k + (seq * Hk + hk) * Dk + lane * PER;
  const device float* from = state_in + (n * Dv + dv) * Dk + lane * PER;
  device float* to = state_out + (n * Dv + dv) * Dk + lane * PER;
  const float gate = g[n];
  float st[PER], part[PARTS];
  for (int p = 0; p < PARTS; ++p) {
    float acc = 0.0f;
    for (int i = 4 * p; i < 4 * p + 4; ++i) {
      st[i] = from[i] * gate;
      acc += st[i] * float(kr[i]);
    }
    part[p] = acc;
  }
  float mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
  mem += simd_shuffle_xor(mem, 1);
  mem += simd_shuffle_xor(mem, 2);
  const float move = (float(v[n * Dv + dv]) - mem) * float(beta[n]);
  for (int p = 0; p < PARTS; ++p) {
    float acc = 0.0f;
    for (int i = 4 * p; i < 4 * p + 4; ++i) {
      st[i] = st[i] + float(kr[i]) * move;
      acc += st[i] * float(qr[i]);
    }
    part[p] = acc;
  }
  float o = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
  o += simd_shuffle_xor(o, 1);
  o += simd_shuffle_xor(o, 2);
  if (lane == 0) y[n * Dv + dv] = InT(o);
  for (int i = 0; i < PER; ++i) to[i] = st[i];
)METAL");
}

// What the kernel's lanes and simdgroups are cut for: 128 key values, a multiple of 8 state rows.
inline bool gdn_one_takes(int Hk, int Hv, int Dk, int Dv) {
    return Hk > 0 && Hv > 0 && Hv % Hk == 0 && Dk == 128 && Dv > 0 && Dv % 8 == 0;
}

// q, k [B, 1, Hk, Dk], v [B, 1, Hv, Dv], beta [B, 1, Hv] of one type, g [B, 1, Hv] and state [B, Hv, Dv, Dk] float32.
inline std::vector<mlx::core::array> gdn_one(const mlx::core::array& q, const mlx::core::array& k,
                                             const mlx::core::array& v, const mlx::core::array& g,
                                             const mlx::core::array& beta, const mlx::core::array& state,
                                             const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    const int B = q.shape(0), Hk = q.shape(2), Dk = q.shape(3), Hv = v.shape(2), Dv = v.shape(3);
    if (q.shape(1) != 1 || !gdn_one_takes(Hk, Hv, Dk, Dv) || g.dtype() != mx::float32 ||
        state.dtype() != mx::float32)
        throw std::invalid_argument("rt_gdn_one: one token, 128 key values, a multiple of 8 rows and a float32 state");
    static const auto kernel = gdn_one_kernel();
    return kernel({q, k, v, g, beta, state}, {v.shape(), state.shape()}, {v.dtype(), mx::float32},
                  {32, Dv / 8, B * Hv}, {32, 2, 1},
                  {{"InT", q.dtype()}, {"Dk", Dk}, {"Dv", Dv}, {"Hk", Hk}, {"Hv", Hv}}, std::nullopt, false, s);
}

}  // namespace rt

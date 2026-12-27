// Provenance: written in this repository, 2026-12-27 (PR-QMV-TILE, evidence/metal4/qmv-tile/PREREG.txt). The way of
// rt_qmv_tile_body (weights unpacked once into 8 x 8 blocks, a tile of 8 rows multiplied by the GPU's matrix
// instruction, four simdgroups' partial sums added in order) is MLX 0.32.5's affine_qmv_mma
// (mlx/backend/metal/kernels/quantized.h), Copyright (c) 2023-2026 Apple Inc., MIT. The order of the sums is ours.
// Consumer: rt_mlx_model_executor.cpp, for every product of a decode step.
//
// x [rows, cols] times one quantized matrix, group 64, 4 or 8 bits. Two kernels, one arithmetic:
//   v(m, r) = ((S0 + S1) + S2) + S3, and Si a chain of fused multiply-adds from 0 over the groups g = i, i + 4, ...;
//   in a group, for f in 0..7, for c in 0..7: S = fma(fma(code[8c + f], scale, bias), x[8c + f], S).
// The tile kernel does the inner c loop for 8 rows of x and 8 rows of the matrix at once with
// simdgroup_multiply_accumulate; the lone kernel does it for one row of x in ordinary arithmetic. That the matrix
// instruction is this chain is measured on the M1 (scripts/bench/qmv_tile_probe.py, native/rt/tests), not promised by
// Metal, so the executor compares the two at start-up. A row then has the same bits alone and in any company.
#pragma once

inline const char* rt_qmv_tile_body() {
    return R"METAL(
  constexpr int WORDS = BITS / 2;
  const uint sg = thread_position_in_threadgroup.y;
  const uint lane = thread_index_in_simdgroup;
  const uint qid = lane / 4;
  const int fm = int((qid & 4) + ((lane / 2) % 4));
  const int fn = int((qid & 2) * 2 + (lane % 2) * 2);
  const int m0 = int(threadgroup_position_in_grid.z) * 8 + fn;
  const int out0 = int(threadgroup_position_in_grid.x) * TN * 8 + fm;
  const int row_bytes = COLS * BITS / 8;
  const int groups = COLS / 64;
  const bool has0 = m0 < ROWS;
  const bool has1 = m0 + 1 < ROWS;

  float2 sum[TN];
  for (int t = 0; t < TN; t++) sum[t] = float2(0);

  for (int g = int(sg); g < groups; g += 4) {
    const device T* xp = x + m0 * COLS + g * 64 + 8 * fm;
    const vec<T, 8> x0 = has0 ? *(const device vec<T, 8>*)xp : vec<T, 8>(T(0));
    const vec<T, 8> x1 = has1 ? *(const device vec<T, 8>*)(xp + COLS) : vec<T, 8>(T(0));
    uint words[TN][WORDS];
    float sc[TN];
    float bs[TN];
    for (int t = 0; t < TN; t++) {
      const int r = out0 + 8 * t;
      const device uint* wp = (const device uint*)((const device uint8_t*)w + r * row_bytes + (g * 64 + 8 * fn) * BITS / 8);
      if (BITS == 8) {
        const uint4 v = *(const device packed_uint4*)wp;
        for (int i = 0; i < 4; i++) words[t][i % WORDS] = v[i];
      } else {
        const uint2 v = *(const device packed_uint2*)wp;
        words[t][0] = v.x;
        words[t][1] = v.y;
      }
      sc[t] = float(scales[r * groups + g]);
      bs[t] = float(biases[r * groups + g]);
    }
    for (int f = 0; f < 8; f++) {
      simdgroup_matrix<float, 8, 8> B;
      reinterpret_cast<thread float2&>(B.thread_elements()) = float2(float(x0[f]), float(x1[f]));
      for (int t = 0; t < TN; t++) {
        uint p;
        if (BITS == 8) {
          p = ((words[t][f / 4] >> (8 * (f % 4))) & 0xff) | (((words[t][(2 + f / 4) % WORDS] >> (8 * (f % 4))) & 0xff) << 16);
        } else {
          p = ((words[t][0] >> (4 * f)) & 0xf) | (((words[t][1] >> (4 * f)) & 0xf) << 16);
        }
        // With 0x6400 set a half reads as 1024 + code, and taking 1024 off again is exact.
        const half2 q = as_type<half2>(p | 0x64006400) - half2(1024.0h);
        simdgroup_matrix<float, 8, 8> A, C, D;
        reinterpret_cast<thread float2&>(A.thread_elements()) = float2(fma(float(q.x), sc[t], bs[t]), fma(float(q.y), sc[t], bs[t]));
        reinterpret_cast<thread float2&>(C.thread_elements()) = sum[t];
        simdgroup_multiply_accumulate(D, A, B, C);
        sum[t] = reinterpret_cast<thread float2&>(D.thread_elements());
      }
    }
  }

  threadgroup float2 parts[3 * TN * 32];
  if (sg > 0) {
    for (int t = 0; t < TN; t++) parts[((sg - 1) * TN + t) * 32 + lane] = sum[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    for (int s = 0; s < 3; s++) {
      for (int t = 0; t < TN; t++) sum[t] += parts[(s * TN + t) * 32 + lane];
    }
    for (int t = 0; t < TN; t++) {
      if (has0) y[m0 * OUT + out0 + 8 * t] = static_cast<T>(sum[t].x);
      if (has1) y[(m0 + 1) * OUT + out0 + 8 * t] = static_cast<T>(sum[t].y);
    }
  }
)METAL";
}

inline const char* rt_qmv_lone_body() {
    return R"METAL(
  constexpr int WORDS = BITS / 4;
  const uint lane = thread_index_in_simdgroup;
  const int chain = int(lane & 3);
  const int m = int(threadgroup_position_in_grid.z);
  const int out0 = int(threadgroup_position_in_grid.x) * 32 + int(lane / 4) * 4;
  const int row_bytes = COLS * BITS / 8;
  const int groups = COLS / 64;
  float sum[4] = {0, 0, 0, 0};
  if (out0 < OUT) {
    for (int g = chain; g < groups; g += 4) {
      const device T* xp = x + m * COLS + g * 64;
      vec<T, 8> xs[8];
      for (int c = 0; c < 8; c++) xs[c] = *(const device vec<T, 8>*)(xp + 8 * c);
      for (int r = 0; r < 4; r++) {
        const device uint* wp = (const device uint*)((const device uint8_t*)w + (out0 + r) * row_bytes + g * 8 * BITS);
        uint words[8][WORDS];
        for (int c = 0; c < 8; c += 2) {
          if (BITS == 8) {
            const uint4 v = *(const device packed_uint4*)(wp + 2 * c);
            words[c][0] = v.x;
            words[c][1 % WORDS] = v.y;
            words[c + 1][0] = v.z;
            words[c + 1][1 % WORDS] = v.w;
          } else {
            const uint2 v = *(const device packed_uint2*)(wp + c);
            words[c][0] = v.x;
            words[c + 1][0] = v.y;
          }
        }
        const float sc = float(scales[(out0 + r) * groups + g]);
        const float bs = float(biases[(out0 + r) * groups + g]);
        float acc = sum[r];
        for (int f = 0; f < 8; f++) {
          const int shift = BITS == 8 ? 8 * (f % 4) : 4 * f;
          for (int c = 0; c < 8; c += 2) {
            const uint mask = BITS == 8 ? 0xff : 0xf;
            const uint p = ((words[c][(f / 4) % WORDS] >> shift) & mask) | (((words[c + 1][(f / 4) % WORDS] >> shift) & mask) << 16);
            const half2 q = as_type<half2>(p | 0x64006400) - half2(1024.0h);
            acc = fma(fma(float(q.x), sc, bs), float(xs[c][f]), acc);
            acc = fma(fma(float(q.y), sc, bs), float(xs[c + 1][f]), acc);
          }
        }
        sum[r] = acc;
      }
    }
  }
  for (int r = 0; r < 4; r++) {
    const float v = ((quad_broadcast(sum[r], 0) + quad_broadcast(sum[r], 1)) + quad_broadcast(sum[r], 2)) + quad_broadcast(sum[r], 3);
    if (chain == 0 && out0 < OUT) y[m * OUT + out0 + r] = static_cast<T>(v);
  }
)METAL";
}

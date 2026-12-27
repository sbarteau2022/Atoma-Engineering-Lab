// Provenance: written in this repository, 2026-12-27 (PR-QMV-TILE, evidence/metal4/qmv-tile/PREREG.txt). The way of
// rt_qmv_tile_body (weights unpacked once into 8 x 8 blocks, a tile of 8 rows multiplied by the GPU's matrix
// instruction, four simdgroups' partial sums added in order) and the exact unpacking through halves are MLX 0.32.5's
// affine_qmv_mma (mlx/backend/metal/kernels/quantized.h), Copyright (c) 2023-2026 Apple Inc., MIT. Ours are the order of
// the sums, and scale and bias applied once a group, as MLX's one-row kernel applies them.
// Consumer: rt_mlx_model_executor.cpp, for every product of a decode step.
//
// x [rows, cols] times one quantized matrix, group 64, 4 or 8 bits. Two kernels, one arithmetic, in floats:
//   v(m, r) = ((S0 + S1) + S2) + S3, and Si from 0 over the groups g = i, i + 4, ...:
//     P = 0; for f in 0..7, for c in 0..7: P = fma(code[k(c, f)], x[k(c, f)], P)
//     X = 0; for c in 0..7: X = X + (x[k(c, 0)] + x[k(c, 1)] + ... + x[k(c, 7)], from the left)
//     S = fma(scale, P, S); S = fma(bias, X, S)
//   k(c, f) = PAIR (c / 2) + STEP (f / H) + f % H + H (c % 2); at 4 bits H = 4, PAIR = 8, STEP = 32, at 8 bits H = 2,
//   PAIR = 16, STEP = 4. The two codes of columns c and c + 1 then lie 16 bits apart in one word, so one shift and one
//   mask unpack both; and at 4 bits the first four steps use the first half of the group, so a lone row holds half.
// The tile kernel does the inner c loop for 8 rows of x and 8 rows of the matrix at once with
// simdgroup_multiply_accumulate; the lone kernel does it for one row of x in ordinary arithmetic. That the matrix
// instruction is this chain is measured on the M1 (scripts/bench/qmv_tile_probe.py), not promised by Metal, so the
// executor compares the two at start-up. A row then has the same bits alone and in any company.
#pragma once

inline const char* rt_qmv_tile_body() {
    return R"METAL(
  typedef simdgroup_matrix<float, 8, 8> Block;
  constexpr int WORDS = BITS / 2;
  constexpr int H = BITS == 8 ? 2 : 4;
  constexpr int PAIR = BITS == 8 ? 16 : 8;
  constexpr int STEP = BITS == 8 ? 4 : 32;
  constexpr uint MASK = BITS == 8 ? 0x00ff00ff : 0x000f000f;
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
  Block ones;
  reinterpret_cast<thread float2&>(ones.thread_elements()) = float2(1);

  for (int g = int(sg); g < groups; g += 4) {
    const device T* xp = x + m0 * COLS + g * 64 + PAIR * (fm / 2) + H * (fm % 2);
    float2 xs[8];
    for (int f = 0; f < 8; f += H) {
      const vec<T, H> v0 = has0 ? *(const device packed_vec<T, H>*)(xp + STEP * (f / H)) : packed_vec<T, H>(T(0));
      const vec<T, H> v1 = has1 ? *(const device packed_vec<T, H>*)(xp + COLS + STEP * (f / H)) : packed_vec<T, H>(T(0));
      for (int i = 0; i < H; i++) xs[f + i] = float2(float(v0[i]), float(v1[i]));
    }
    float2 part = xs[0];
    for (int f = 1; f < 8; f++) part += xs[f];
    uint words[TN][WORDS];
    float2 prod[TN];
    for (int t = 0; t < TN; t++) {
      const int r = out0 + 8 * t;
      const device uint* wp = (const device uint*)((const device uint8_t*)w + r * row_bytes + (g * 64 + PAIR * (fn / 2)) * BITS / 8);
      if (BITS == 8) {
        const uint4 v = *(const device packed_uint4*)wp;
        for (int i = 0; i < 4; i++) words[t][i % WORDS] = v[i];
      } else {
        words[t][0] = wp[0];
        words[t][1] = wp[4];
      }
      prod[t] = float2(0);
    }
    for (int f = 0; f < 8; f++) {
      Block B;
      reinterpret_cast<thread float2&>(B.thread_elements()) = xs[f];
      for (int t = 0; t < TN; t++) {
        // With 0x6400 set a half reads as 1024 + code, and taking 1024 off again is exact.
        const uint p = (words[t][f / H] >> (BITS * (f % H))) & MASK;
        const half2 q = as_type<half2>(p | 0x64006400) - half2(1024.0h);
        Block A, C, D;
        reinterpret_cast<thread float2&>(A.thread_elements()) = float2(q);
        reinterpret_cast<thread float2&>(C.thread_elements()) = prod[t];
        simdgroup_multiply_accumulate(D, A, B, C);
        prod[t] = reinterpret_cast<thread float2&>(D.thread_elements());
      }
    }
    Block B, C, D;
    reinterpret_cast<thread float2&>(B.thread_elements()) = part;
    reinterpret_cast<thread float2&>(C.thread_elements()) = float2(0);
    simdgroup_multiply_accumulate(D, ones, B, C);
    const float2 all = reinterpret_cast<thread float2&>(D.thread_elements());
    for (int t = 0; t < TN; t++) {
      const int at = (out0 + 8 * t) * groups + g;
      sum[t] = fma(float2(float(scales[at])), prod[t], sum[t]);
      sum[t] = fma(float2(float(biases[at])), all, sum[t]);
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

// A simdgroup holds 8 * R output rows, a thread R of them and one of the four chains. x and the codes are held for a PART
// of the group at a time: half of it at 4 bits, all of it at 8. HELD: the output rows go one after the other through a
// part; otherwise step by step together.
inline const char* rt_qmv_lone_body() {
    return R"METAL(
  constexpr int H = BITS == 8 ? 2 : 4;
  constexpr int PAIR = BITS == 8 ? 16 : 8;
  constexpr int STEP = BITS == 8 ? 4 : 32;
  constexpr int PARTS = BITS == 8 ? 1 : 2;
  constexpr int PART = 64 / PARTS;
  constexpr int FS = 8 / PARTS;
  constexpr int WORDS = PART * BITS / 32;
  constexpr int PER = PAIR * BITS / 32;
  constexpr uint MASK = BITS == 8 ? 0x00ff00ff : 0x000f000f;
  const uint lane = thread_index_in_simdgroup;
  const int chain = int(lane & 3);
  const int m = int(threadgroup_position_in_grid.z);
  const int out0 = (int(threadgroup_position_in_grid.x) * 8 + int(lane / 4)) * R;
  const int row_bytes = COLS * BITS / 8;
  const int groups = COLS / 64;
  float sum[R];
  for (int r = 0; r < R; r++) sum[r] = 0;
  if (out0 < OUT) {
    for (int g = chain; g < groups; g += 4) {
      float prod[R];
      for (int r = 0; r < R; r++) prod[r] = 0;
      float part[8];
      for (int h = 0; h < PARTS; h++) {
        const device packed_vec<T, 4>* xp = (const device packed_vec<T, 4>*)(x + m * COLS + g * 64 + h * PART);
        float xs[PART];
        for (int i = 0; i < PART / 4; i++) {
          const vec<T, 4> v = xp[i];
          for (int j = 0; j < 4; j++) xs[4 * i + j] = float(v[j]);
        }
        for (int c = 0; c < 8; c++) {
          const int at = PAIR * (c / 2) + H * (c % 2);
          part[c] = h == 0 ? xs[at] : part[c] + xs[at];
          for (int f = 1; f < FS; f++) part[c] += xs[at + (STEP % PART) * (f / H) + f % H];
        }
        uint words[R][WORDS];
        for (int r = 0; r < R; r++) {
          const device packed_uint4* wp =
              (const device packed_uint4*)((const device uint8_t*)w + (out0 + r) * row_bytes + (g * 64 + h * PART) * BITS / 8);
          for (int i = 0; i < WORDS / 4; i++) {
            const uint4 v = wp[i];
            for (int j = 0; j < 4; j++) words[r][4 * i + j] = v[j];
          }
          if (HELD) {
            for (int f = 0; f < FS; f++) {
              for (int c = 0; c < 4; c++) {
                const uint p = (words[r][PER * c + (f / H) % PER] >> (BITS * (f % H))) & MASK;
                const half2 q = as_type<half2>(p | 0x64006400) - half2(1024.0h);
                const int at = PAIR * c + (STEP % PART) * (f / H) + f % H;
                prod[r] = fma(float(q.x), xs[at], prod[r]);
                prod[r] = fma(float(q.y), xs[at + H], prod[r]);
              }
            }
          }
        }
        if (!HELD) {
          for (int f = 0; f < FS; f++) {
            for (int c = 0; c < 4; c++) {
              const int at = PAIR * c + (STEP % PART) * (f / H) + f % H;
              for (int r = 0; r < R; r++) {
                const uint p = (words[r][PER * c + (f / H) % PER] >> (BITS * (f % H))) & MASK;
                const half2 q = as_type<half2>(p | 0x64006400) - half2(1024.0h);
                prod[r] = fma(float(q.x), xs[at], prod[r]);
                prod[r] = fma(float(q.y), xs[at + H], prod[r]);
              }
            }
          }
        }
      }
      float all = part[0];
      for (int c = 1; c < 8; c++) all += part[c];
      for (int r = 0; r < R; r++) {
        const int at = (out0 + r) * groups + g;
        sum[r] = fma(float(scales[at]), prod[r], sum[r]);
        sum[r] = fma(float(biases[at]), all, sum[r]);
      }
    }
  }
  for (int r = 0; r < R; r++) {
    const float v = ((quad_broadcast(sum[r], 0) + quad_broadcast(sum[r], 1)) + quad_broadcast(sum[r], 2)) + quad_broadcast(sum[r], 3);
    if (chain == 0 && out0 < OUT) y[m * OUT + out0 + r] = static_cast<T>(v);
  }
)METAL";
}

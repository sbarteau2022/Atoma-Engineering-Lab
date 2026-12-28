// Provenance: written in this repository for packet ROWS-FEW (ONE_MIND.md 3.7.24), 2026-12-28. The arithmetic and its
// order are MLX 0.32.5's affine_qmv_fast (mlx/backend/metal/kernels/quantized.h: qmv_fast_impl, load_vector, qdot)
// for group size 64 at 4 and 8 bits, as in rt_qmv_rows.h, which stays the reference for any number of rows.
// Consumer: rt_mlx_model_executor.cpp, for a pass of 2 to 4 rows.
//
// rt_qmv_rows holds a block's weights and streams the rows of x over them, so that a thread's state does not grow with
// the rows. For few rows the state may be the other way round: the rows' slices of x are held and the weights streamed,
// one output row at a time. The forms differ in what a thread holds and in how often a weight is turned into a float:
//   RB    rows of x a thread holds. Rows past RB go to further simdgroup pairs of the same threadgroup (along z).
//   ONCE  1: a weight is masked and converted once for the thread's rows; 0: again for every row, as in rt_qmv_rows.
//   X     the type x is held in: float, or bfloat (T), which holds every value exactly: x is a bfloat, and x / 16,
//         x / 256 and x / 4096 change its exponent alone.
// Registers of 32 bits a thread at 4 bits (hand count, DERIVED): x 16 a row held (8 as bfloat), its sum 1, its partial
// sums 4, the packed weights 2 (ONCE: 8 more, as half), scale and bias 2, pointers and loop state about 12. For 4 rows
// held: 100 (68 as bfloat), for 2: 58. A core of the M1 keeps 24 simdgroups up to about 69 (208 KB; metal-benchmarks).
//
// Why every row keeps the bits qmv_fast gives it alone. Each row's value is built by qmv_fast's statements in
// qmv_fast's order (rt_qmv_rows.h has the argument), and nothing of another row enters. With ONCE and X only the place
// a factor waits in changes: a code times 1, 16, 256 or 4096 is at most 61440 with 4 significant bits, a code of 8 bits
// at most 255, and a half holds each exactly. The product of the same two numbers is taken in float32 either way.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mlx/mlx.h"
#include "rt_qmv_rows_check.h"

namespace rt {

// The most rows the kernel takes: more than four rows held, or two pairs, is what rt_qmv_rows is for.
constexpr int kQmvRowsFewMax = 4;

inline const char* rt_qmv_rows_few_body() {
    return R"METAL(
  constexpr int values_per_thread = BITS == 8 ? 8 : 16;
  constexpr int block_size = values_per_thread * 32;
  constexpr int lanes_per_group = 64 / values_per_thread;
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpos = thread_position_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int row_bytes = COLS * BITS / 8;
  const int row_groups = COLS / 64;
  const int out_row = tid.y * 8 + tpos.y * 4;
  const int m0 = RB >= ROWS ? 0 : int(tpos.z) * RB;
  const int here = ROWS % RB == 0 || ROWS - m0 >= RB ? RB : ROWS - m0;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
  uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
  const device T* xp = x + m0 * COLS + simd_lid * values_per_thread;
  thread X x_thread[RB][values_per_thread];
  thread float sum[RB];
  thread float result[RB][4] = {{0}};

  for (int k = 0; k < COLS; k += block_size) {
    for (int m = 0; m < RB; m++) {
      if (m >= here) {
        break;
      }
      const device T* xm = xp + m * COLS;
      sum[m] = 0;
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          sum[m] += xm[i];
          x_thread[m][i] = X(xm[i]);
        }
      } else {
        for (int i = 0; i < values_per_thread; i += 4) {
          sum[m] += float(xm[i]) + float(xm[i + 1]) + float(xm[i + 2]) + float(xm[i + 3]);
          x_thread[m][i] = X(xm[i]);
          x_thread[m][i + 1] = X(xm[i + 1] / 16.0f);
          x_thread[m][i + 2] = X(xm[i + 2] / 256.0f);
          x_thread[m][i + 3] = X(xm[i + 3] / 4096.0f);
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * row_bytes;
      const uint g = group + uint(row * row_groups);
      const float s = scales[g];
      const float b = biases[g];
      thread uint16_t packed[BITS == 8 ? 8 : 4];
      thread half code[ONCE ? values_per_thread : 1];
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          packed[i] = wl[i];
          if (ONCE) code[i] = half(packed[i]);
        }
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        for (int i = 0; i < values_per_thread / 4; i++) {
          packed[i] = wh[i];
          if (ONCE) {
            code[4 * i] = half(packed[i] & 0x000f);
            code[4 * i + 1] = half(packed[i] & 0x00f0);
            code[4 * i + 2] = half(packed[i] & 0x0f00);
            code[4 * i + 3] = half(packed[i] & 0xf000);
          }
        }
      }
      for (int m = 0; m < RB; m++) {
        if (m >= here) {
          break;
        }
        float accum = 0;
        if (BITS == 8) {
          for (int i = 0; i < values_per_thread; i++) {
            accum += float(x_thread[m][i]) * (ONCE ? float(code[ONCE ? i : 0]) : float(packed[i]));
          }
        } else if (ONCE) {
          for (int i = 0; i < values_per_thread; i += 4) {
            accum += (float(x_thread[m][i]) * float(code[ONCE ? i : 0]) +
                      float(x_thread[m][i + 1]) * float(code[ONCE ? i + 1 : 0]) +
                      float(x_thread[m][i + 2]) * float(code[ONCE ? i + 2 : 0]) +
                      float(x_thread[m][i + 3]) * float(code[ONCE ? i + 3 : 0]));
          }
        } else {
          for (int i = 0; i < values_per_thread / 4; i++) {
            accum += (float(x_thread[m][4 * i]) * (packed[i] & 0x000f) +
                      float(x_thread[m][4 * i + 1]) * (packed[i] & 0x00f0) +
                      float(x_thread[m][4 * i + 2]) * (packed[i] & 0x0f00) +
                      float(x_thread[m][4 * i + 3]) * (packed[i] & 0xf000));
          }
        }
        result[m][row] += s * accum + sum[m] * b;
      }
    }
    ws += block_size * BITS / 8;
    group += uint(block_size / 64);
    xp += block_size;
  }
  for (int m = 0; m < RB; m++) {
    if (m >= here) {
      break;
    }
    for (int row = 0; row < 4; row++) {
      const float r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[(m0 + m) * OUT + out_row + row] = static_cast<T>(r);
      }
    }
  }
)METAL";
}

// What a thread holds (above).
struct QmvRowsFew {
    int held;     // RB
    bool narrow;  // X is bfloat
    bool once;    // ONCE
};

// x [rows, cols] bf16, 1 to kQmvRowsFewMax rows. Returns [rows, out] bf16, each row with the bits MLX's one-row kernel
// gives it alone. For the matrices rt_qmv_rows_takes().
inline mlx::core::array rt_qmv_rows_few(const mlx::core::array& x, const mlx::core::array& w,
                                        const mlx::core::array& scales, const mlx::core::array& biases, int bits,
                                        const QmvRowsFew& form, const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto kernel =
        mx::fast::metal_kernel("rt_qmv_rows_few", {"w", "scales", "biases", "x"}, {"y"}, rt_qmv_rows_few_body());
    if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2) {
        throw std::invalid_argument("rt_qmv_rows_few: x, w and scales are matrices (x.ndim=" + std::to_string(x.ndim()) +
                                    ", w.ndim=" + std::to_string(w.ndim()) + ", scales.ndim=" +
                                    std::to_string(scales.ndim()) + ")");
    }
    const QmvRowsCall call{x.shape(0), x.shape(1), w.shape(0), bits, w.shape(1), scales.shape(0), scales.shape(1)};
    if (const std::string why = qmv_rows_refusal(call, kQmvRowsFewMax); !why.empty()) {
        throw std::invalid_argument("rt_qmv_rows_few: " + why);
    }
    const int rows = x.shape(0), out = w.shape(0), held = std::min(rows, form.held);
    const int pairs = (rows + held - 1) / held;
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, pairs}, {32, 2, pairs},
                  {{"T", mx::bfloat16},
                   {"X", form.narrow ? mx::bfloat16 : mx::float32},
                   {"BITS", bits},
                   {"COLS", x.shape(1)},
                   {"OUT", out},
                   {"ROWS", rows},
                   {"RB", held},
                   {"ONCE", form.once}},
                  std::nullopt, false, s)[0];
}

}  // namespace rt

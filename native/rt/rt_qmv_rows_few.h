// Provenance: written in this repository for packet ROWS-FEW (ONE_MIND.md 3.7.24), 2026-12-28. The arithmetic and its
// order are MLX 0.32.5's affine_qmv_fast (mlx/backend/metal/kernels/quantized.h: qmv_fast_impl, load_vector, qdot)
// for group size 64 at 4 and 8 bits, as in rt_qmv_rows.h, which stays the reference and takes every other row count.
// Consumer: rt_mlx_model_executor.cpp, for a pass of 2, 3, 4 or 8 rows.
//
// rt_qmv_rows holds a block's weights and streams the rows of x over them, so that a thread's state does not grow with
// the rows; it masks and converts every weight again for every row. Here it is the other way round: a thread holds its
// RB rows' slices of x and streams the weights, and each weight is masked and converted ONCE for all its rows. Rows
// past RB go to further simdgroup pairs of the same threadgroup (along z). How many rows a thread holds is bounded by
// its registers (qmv_rows_few_held). Five other forms were timed beside this one (evidence/metal4/rows-few/run1):
// converting for every row, x held as bfloat (slower: an M1 has no bfloat), and each with two rows a thread.
//
// Why every row keeps the bits qmv_fast gives it alone. Each row's value is built by qmv_fast's statements in
// qmv_fast's order (rt_qmv_rows.h has the argument), and nothing of another row enters. Only the place a code waits in
// changes: a code times 1, 16, 256 or 4096 is at most 61440 with 4 significant bits, a code of 8 bits at most 255, and
// a half holds each exactly. The product of the same two numbers is taken in float32 either way.
#pragma once

#include <stdexcept>
#include <string>

#include "mlx/mlx.h"
#include "rt_qmv_rows_check.h"

namespace rt {

constexpr int kQmvRowsFewMax = 8;

// The rows a thread holds for `rows` rows at `bits`, which `rows` is a multiple of; 0 where rt_qmv_rows takes them.
// Registers of 32 bits a thread at 4 bits (hand count, DERIVED): x 16 a row, its sum 1, its partial sums 4, the codes 8
// (as half), the packed weights 2, scale and bias 2, pointers and loop state about 12. Four rows held at 4 bits were
// 4.3 times the step on an M1 (run1), a spill by the look of it, so there it is two. At 8 bits a row's x takes 8 and four fit.
constexpr int qmv_rows_few_held(int bits, int rows) {
    if (rows == 2 || rows == 3) return rows;
    if (rows == 4 || rows == 8) return bits == 4 ? 2 : 4;
    return 0;
}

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
  const int m0 = tpos.z * RB;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
  uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
  const device T* xp = x + m0 * COLS + simd_lid * values_per_thread;
  thread float x_thread[RB][values_per_thread];
  thread float sum[RB];
  thread float result[RB][4] = {{0}};

  for (int k = 0; k < COLS; k += block_size) {
    for (int m = 0; m < RB; m++) {
      const device T* xm = xp + m * COLS;
      sum[m] = 0;
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          sum[m] += xm[i];
          x_thread[m][i] = xm[i];
        }
      } else {
        for (int i = 0; i < values_per_thread; i += 4) {
          sum[m] += float(xm[i]) + float(xm[i + 1]) + float(xm[i + 2]) + float(xm[i + 3]);
          x_thread[m][i] = xm[i];
          x_thread[m][i + 1] = xm[i + 1] / 16.0f;
          x_thread[m][i + 2] = xm[i + 2] / 256.0f;
          x_thread[m][i + 3] = xm[i + 3] / 4096.0f;
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * row_bytes;
      const uint g = group + uint(row * row_groups);
      const float s = scales[g];
      const float b = biases[g];
      thread half code[values_per_thread];
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          code[i] = half(wl[i]);
        }
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        for (int i = 0; i < values_per_thread; i += 4) {
          const uint16_t packed = wh[i / 4];
          code[i] = half(packed & 0x000f);
          code[i + 1] = half(packed & 0x00f0);
          code[i + 2] = half(packed & 0x0f00);
          code[i + 3] = half(packed & 0xf000);
        }
      }
      for (int m = 0; m < RB; m++) {
        float accum = 0;
        if (BITS == 8) {
          for (int i = 0; i < values_per_thread; i++) {
            accum += x_thread[m][i] * float(code[i]);
          }
        } else {
          for (int i = 0; i < values_per_thread; i += 4) {
            accum += (x_thread[m][i] * float(code[i]) + x_thread[m][i + 1] * float(code[i + 1]) +
                      x_thread[m][i + 2] * float(code[i + 2]) + x_thread[m][i + 3] * float(code[i + 3]));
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
    for (int row = 0; row < 4; row++) {
      const float r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[(m0 + m) * OUT + out_row + row] = static_cast<T>(r);
      }
    }
  }
)METAL";
}

// x [rows, cols] bf16, rows with qmv_rows_few_held(bits, rows) != 0. Returns [rows, out] bf16, each row with the bits
// MLX's one-row kernel gives it alone. For the matrices rt_qmv_rows_takes().
inline mlx::core::array rt_qmv_rows_few(const mlx::core::array& x, const mlx::core::array& w,
                                        const mlx::core::array& scales, const mlx::core::array& biases, int bits,
                                        const mlx::core::Stream& s) {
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
    const int rows = x.shape(0), out = w.shape(0), held = qmv_rows_few_held(bits, rows);
    if (held == 0) throw std::invalid_argument("rt_qmv_rows_few: rows not 2, 3, 4 or 8 (rows=" + std::to_string(rows) + ")");
    const int pairs = rows / held;
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, pairs}, {32, 2, pairs},
                  {{"T", mx::bfloat16}, {"BITS", bits}, {"COLS", x.shape(1)}, {"OUT", out}, {"RB", held}}, std::nullopt,
                  false, s)[0];
}

}  // namespace rt

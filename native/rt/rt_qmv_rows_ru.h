// Provenance: written in this repository, 2026-12-18, for the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 items 6
// and 8: arm RU). It is rt_qmv_rows.h (S-7c) with two changes and nothing else: each word of W is unpacked and
// converted to float once a lane and block, for all rows, and the rows are streamed, one row of x held at a time.
// The arithmetic of each row and its order are rt_qmv_rows.h's, which are MLX 0.32.5's affine_qmv_fast for group 64
// at 4 and 8 bits. Whether the Metal compiler keeps every row's bits is shown by the bitwise gate on the M1
// (scripts/bench/qmv_rows_sweep.sh, native/rt/tests/test_qmv_rows.cpp), not argued here.
// Consumer: scripts/bench/qmv_rows_sweep.mm and native/rt/tests/test_qmv_rows.cpp. Nothing served calls it.
//
// Per lane and 512-wide block (256 at 8 bits): the four output rows' weights as floats, their scales and biases;
// then for each row m of x, that row's slice of x, its sum, and the four accumulations into result[m][0..3].
// A thread holds result[ROWS][4], one row of x and the unpacked block, where rt_qmv_rows.h holds every row of x.
#pragma once

#include <stdexcept>
#include <string>

#include "mlx/mlx.h"
#include "rt_qmv_rows_check.h"

namespace rt {

constexpr int kQmvRowsRuMax = 32;

inline const char* rt_qmv_rows_ru_body() {
    return R"METAL(
  constexpr int values_per_thread = BITS == 8 ? 8 : 16;
  constexpr int block_size = values_per_thread * 32;
  constexpr int lanes_per_group = 64 / values_per_thread;
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int row_bytes = COLS * BITS / 8;
  const int row_groups = COLS / 64;
  const int out_row = tid.y * 8 + simd_gid * 4;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
  uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
  const device T* xp = x + simd_lid * values_per_thread;
  thread float wf[4][values_per_thread];
  thread float s[4];
  thread float b[4];
  thread float x_thread[values_per_thread];
  thread float result[ROWS][4] = {{0}};

  for (int k = 0; k < COLS; k += block_size) {
    for (int row = 0; row < 4; row++) {
      const device uint8_t* wl = ws + row * row_bytes;
      const uint g = group + uint(row * row_groups);
      s[row] = scales[g];
      b[row] = biases[g];
      if (BITS == 8) {
        for (int i = 0; i < 8; i++) wf[row][i] = float(wl[i]);
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        for (int i = 0; i < 4; i++) {
          const uint16_t wt = wh[i];
          wf[row][4 * i] = float(wt & 0x000f);
          wf[row][4 * i + 1] = float(wt & 0x00f0);
          wf[row][4 * i + 2] = float(wt & 0x0f00);
          wf[row][4 * i + 3] = float(wt & 0xf000);
        }
      }
    }
    for (int m = 0; m < ROWS; m++) {
      const device T* xm = xp + m * COLS;
      float sum = 0;
      if (BITS == 8) {
        for (int i = 0; i < values_per_thread; i++) {
          sum += xm[i];
          x_thread[i] = xm[i];
        }
      } else {
        for (int i = 0; i < values_per_thread; i += 4) {
          sum += float(xm[i]) + float(xm[i + 1]) + float(xm[i + 2]) + float(xm[i + 3]);
          x_thread[i] = xm[i];
          x_thread[i + 1] = xm[i + 1] / 16.0f;
          x_thread[i + 2] = xm[i + 2] / 256.0f;
          x_thread[i + 3] = xm[i + 3] / 4096.0f;
        }
      }
      for (int row = 0; row < 4; row++) {
        float accum = 0;
        if (BITS == 8) {
          for (int i = 0; i < values_per_thread; i++) {
            accum += x_thread[i] * wf[row][i];
          }
        } else {
          for (int i = 0; i < values_per_thread / 4; i++) {
            accum += (x_thread[4 * i] * wf[row][4 * i] + x_thread[4 * i + 1] * wf[row][4 * i + 1] +
                      x_thread[4 * i + 2] * wf[row][4 * i + 2] + x_thread[4 * i + 3] * wf[row][4 * i + 3]);
          }
        }
        result[m][row] += s[row] * accum + sum * b[row];
      }
    }
    ws += block_size * BITS / 8;
    group += uint(block_size / 64);
    xp += block_size;
  }
  for (int m = 0; m < ROWS; m++) {
    for (int row = 0; row < 4; row++) {
      const float r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * OUT + out_row + row] = static_cast<T>(r);
      }
    }
  }
)METAL";
}

// x [rows, cols] bf16, 1 <= rows <= kQmvRowsRuMax; w [out, cols * bits / 32] uint32; scales and biases [out, cols / 64]
// bf16. Returns [rows, out] bf16. A call the kernel cannot take is refused before launch, by the rule it breaks.
inline mlx::core::array rt_qmv_rows_ru(const mlx::core::array& x, const mlx::core::array& w,
                                       const mlx::core::array& scales, const mlx::core::array& biases, int bits,
                                       const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2 || biases.shape() != scales.shape()) {
        throw std::invalid_argument("rt_qmv_rows_ru refused: x, w, scales and biases must be matrices, biases shaped "
                                    "as scales");
    }
    if (x.dtype() != mx::bfloat16 || w.dtype() != mx::uint32 || scales.dtype() != mx::bfloat16 ||
        biases.dtype() != mx::bfloat16) {
        throw std::invalid_argument("rt_qmv_rows_ru refused: x, scales and biases must be bf16 and w uint32");
    }
    const QmvRowsCall call{x.shape(0), x.shape(1), w.shape(0), bits, w.shape(1), scales.shape(0), scales.shape(1)};
    const std::string why = qmv_rows_refusal(call, kQmvRowsRuMax);
    if (!why.empty()) throw std::invalid_argument("rt_qmv_rows_ru refused: " + why);
    static const auto kernel =
        mx::fast::metal_kernel("rt_qmv_rows_ru", {"w", "scales", "biases", "x"}, {"y"}, rt_qmv_rows_ru_body());
    const int rows = call.rows, out = call.out;
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, 1}, {32, 2, 1},
                  {{"T", mx::bfloat16}, {"BITS", bits}, {"COLS", call.cols}, {"OUT", out}, {"ROWS", rows}},
                  std::nullopt, false, s)[0];
}

}  // namespace rt

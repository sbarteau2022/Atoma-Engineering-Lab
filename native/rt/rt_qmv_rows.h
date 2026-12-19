// Provenance: written in this repository for packet S-7c (ONE_MIND.md 8.4.7), 2026-12-16. The arithmetic and its
// order are MLX 0.32.5's affine_qmv_fast (mlx/backend/metal/kernels/quantized.h: qmv_fast_impl, load_vector, qdot)
// for group size 64 at 4 and 8 bits.
// Consumer: rt_mlx_model_executor.cpp, for the rows of several sequences computed in one pass.
//
// x [rows, cols] times one quantized matrix. MLX gives one row to its vector kernel and several rows to its matrix
// kernel, and the two round differently, so a sequence's bits would depend on its neighbours. Here every row is
// summed as MLX's vector kernel sums it alone, and the matrix is read once for all of them.
#pragma once

#include <stdexcept>
#include <string>

#include "mlx/mlx.h"
#include "rt_qmv_rows_check.h"

namespace rt {

constexpr int kQmvRowsMax = 8;
// Rows one launch of the kernel takes on the served path (linear_rows). A pass still groups up to kQmvRowsMax rows;
// linear_rows launches the kernel on them kQmvRowsPerCall at a time. Why 4 (R-042, ONE_MIND.md §6 under PR-SPEC-S1,
// H-ROWS-SPILL): on the M1 a verify pass of 4 rows took 32.0 ms and one of 8 rows 253.8 ms (8-bit, 128 tokens), each
// row past 4 adding about 55 ms at either width and context, while a thread here holds x_thread[ROWS][...],
// result[ROWS][4] and sum[ROWS] (104 floats at 8 rows and 8 bits, 168 at 4 bits). llama.cpp's Metal mat-vec keeps at
// most 4 activation columns a thread for the same register limit. Each row's arithmetic and order do not depend on
// ROWS (every loop over m is separate), so a row's bits are the same in a launch of 4 as in one of 8.
constexpr int kQmvRowsPerCall = 4;
static_assert(kQmvRowsPerCall >= 1 && kQmvRowsPerCall <= kQmvRowsMax, "a launch takes at most kQmvRowsMax rows");

inline const char* rt_qmv_rows_body() {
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
  thread float x_thread[ROWS][values_per_thread];
  thread float sum[ROWS];
  thread float result[ROWS][4] = {{0}};

  for (int k = 0; k < COLS; k += block_size) {
    for (int m = 0; m < ROWS; m++) {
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
      if (BITS == 8) {
        thread uint8_t wt[8];
        for (int i = 0; i < 8; i++) wt[i] = wl[i];
        for (int m = 0; m < ROWS; m++) {
          float accum = 0;
          for (int i = 0; i < values_per_thread; i++) {
            accum += x_thread[m][i] * wt[i];
          }
          result[m][row] += s * accum + sum[m] * b;
        }
      } else {
        const device uint16_t* wh = (const device uint16_t*)wl;
        thread uint16_t wt[4];
        for (int i = 0; i < 4; i++) wt[i] = wh[i];
        for (int m = 0; m < ROWS; m++) {
          float accum = 0;
          for (int i = 0; i < values_per_thread / 4; i++) {
            accum += (x_thread[m][4 * i] * (wt[i] & 0x000f) + x_thread[m][4 * i + 1] * (wt[i] & 0x00f0) +
                      x_thread[m][4 * i + 2] * (wt[i] & 0x0f00) + x_thread[m][4 * i + 3] * (wt[i] & 0xf000));
          }
          result[m][row] += s * accum + sum[m] * b;
        }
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

// Whether the kernel has the matrix [out, cols]. MLX takes the kernel ported here when cols is a multiple of 512.
inline bool rt_qmv_rows_takes(const mlx::core::array& scales, int group, int bits) {
    if (!(group == 64 && (bits == 4 || bits == 8) && scales.ndim() == 2 && scales.shape(1) % 8 == 0 &&
          scales.shape(0) % 8 == 0)) {
        return false;
    }
    // A matrix the kernel's 32-bit offsets cannot index is not this kernel's (rt_qmv_rows_check.h).
    return qmv_rows_offsets_refusal(kQmvRowsMax, static_cast<long long>(scales.shape(1)) * 64, scales.shape(0), bits)
        .empty();
}

// x [rows, cols] bf16 with 1 <= rows <= kQmvRowsMax, row-contiguous after MLX's own check. Returns [rows, out] bf16.
inline mlx::core::array rt_qmv_rows(const mlx::core::array& x, const mlx::core::array& w,
                                    const mlx::core::array& scales, const mlx::core::array& biases, int bits,
                                    const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto kernel =
        mx::fast::metal_kernel("rt_qmv_rows", {"w", "scales", "biases", "x"}, {"y"}, rt_qmv_rows_body());
    // Every rule of the family is checked on the host before launch: the kernel cannot report a broken one.
    if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2) {
        throw std::invalid_argument("rt_qmv_rows: x, w and scales are matrices (x.ndim=" + std::to_string(x.ndim()) +
                                    ", w.ndim=" + std::to_string(w.ndim()) + ", scales.ndim=" +
                                    std::to_string(scales.ndim()) + ")");
    }
    const QmvRowsCall call{x.shape(0), x.shape(1), w.shape(0), bits, w.shape(1), scales.shape(0), scales.shape(1)};
    if (const std::string why = qmv_rows_refusal(call, kQmvRowsMax); !why.empty()) {
        throw std::invalid_argument("rt_qmv_rows: " + why);
    }
    const int rows = x.shape(0), out = w.shape(0);
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, 1}, {32, 2, 1},
                  {{"T", mx::bfloat16}, {"BITS", bits}, {"COLS", x.shape(1)}, {"OUT", out}, {"ROWS", rows}},
                  std::nullopt, false, s)[0];
}

}  // namespace rt

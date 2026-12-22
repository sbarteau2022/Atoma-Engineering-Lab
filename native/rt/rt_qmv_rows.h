// Provenance: written in this repository for packet S-7c (ONE_MIND.md 8.4.7), 2026-12-16. The arithmetic and its
// order are MLX 0.32.5's affine_qmv_fast (mlx/backend/metal/kernels/quantized.h: qmv_fast_impl, load_vector, qdot)
// for group size 64 at 4 and 8 bits.
// Consumer: rt_mlx_model_executor.cpp, for the rows of several sequences computed in one pass.
//
// x [rows, cols] times one quantized matrix. MLX gives one row to its vector kernel and several rows to its matrix
// kernel, and the two round differently, so a sequence's bits would depend on its neighbours. Here every row is
// summed as MLX's vector kernel sums it alone, and a threadgroup reads its block of the matrix once for all the rows
// it holds (up to kQmvRowsBlock x kQmvRowsGroupBlocks; past that the block is read again, from cache).
#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "mlx/mlx.h"
#include "rt_qmv_rows_check.h"

namespace rt {

// Rows a pass groups (the executor's decode grouping, and the pass rule om-drive reads from this line). It is not a
// limit of the kernel: a launch takes any number of rows (below).
constexpr int kQmvRowsMax = 8;

// The kernel, rebuilt 2026-12-21 for H-ROWS-SPILL (ONE_MIND.md §6 under PR-SPEC-S1, R-042). The first version held
// every row of x and every row's partial sums in each thread (x_thread[ROWS][vpt], sum[ROWS], result[ROWS][4]): 21
// floats a row at 4 bits and 13 at 8 bits, about 182 registers at 4 bits and 8 rows against the M1's 128. Now a
// thread's state is set by the width and kQmvRowsBlock alone:
//   - the four output rows' weights of the current block, unpacked (codes, below), and their scales and biases;
//   - one row of x at a time (x_thread[vpt], sum), streamed over the held weights;
//   - result[kQmvRowsBlock][4], the partial sums of the rows of one row block.
//
// Weights are unpacked once a launch and row block, not once a row (packet UNP, ONE_MIND.md 8.4.27). On the M1 turning
// a code into a float is the dear part of a product: an integer to float conversion takes a thread 4 cycles, a
// multiply-add 1 (metal-benchmarks). The kernel before this one masked and converted every weight again for every
// row; in the probe of 2026-12-22 the fourth row alone cost the head 1.9 ms at 4 bits and 1.4 ms at 8. Every value a
// 16-bit float has to hold here is held exactly: 0 to 255 at 8 bits, and at 4 bits the code times 1, 16, 256 or 4096,
// at most 61440. The product is still a 32-bit float times that same value, so nothing rounds differently.
//
// Hand count in 32-bit registers (DERIVED, not compiler output): codes 32 at 4 bits (4 rows x 16 halves) or 16 at
// 8 bits, scales and biases 8, x_thread 16 or 8, sum and accum 2, result 4 x kQmvRowsBlock = 16, pointers and loop
// state about 12: about 86 at 4 bits and 62 at 8, at every ROWS. The M1 allows a thread 128 and keeps 24 simdgroups a
// core resident up to about 69 (208 KB / 768 threads); above that fewer threads share the core. The kernel before
// b6880a8 read 112 at 4 bits and 4 rows in the same probe and spilled from 5.
//
// Rows are cut into blocks of kQmvRowsBlock. A threadgroup still owns 8 output rows (two simdgroups of four, as
// qmv_fast), and holds kQmvRowsGroupBlocks row blocks side by side (one simdgroup pair each, along z), so the
// simdgroups reading the same weights run on one core together; a pair whose rows are done takes the block
// kQmvRowsGroupBlocks further on, and reads the block's weights again (from cache).
//
// Why every row keeps the bits qmv_fast gives it alone. For one row m and output row r, the value is built by
// exactly the statements of qmv_fast (load_vector, qdot, result += qdot, then simd_sum over the 32 lanes): per block
// k in increasing order, sum and x_thread from m's slice of x in qmv_fast's order, accum over the lane's values in
// qmv_fast's order, result[m][r] += s * accum + sum * b, and one simd_sum after the last block. Nothing of another
// row enters any of these values; what moved is only when the loads happen (the weights once a block for a row block,
// the row's x once a block) and which lane of which simdgroup sums row m. The lane is still the lane qmv_fast uses
// (thread_index_in_simdgroup, the same columns), a simdgroup is still 32 threads of one (y, z) with the 8 output rows
// of the threadgroup split 4 and 4, so simd_sum adds the same 32 values. Whether the Metal compiler keeps them is
// shown by the bitwise gate on the M1 (native/rt/tests/test_qmv_rows.cpp, crates/om-server/tests/rows.rs), not here;
// native/rt/tests/test_qmv_rows_emulated.cpp runs this body on the CPU against a port of qmv_fast.
constexpr int kQmvRowsBlock = 4;
// 256 threads a threadgroup at most (2 x 32 x 4): with the at most 128 registers a thread of the M1 can hold, that is
// 128 KB, inside the 208 KB register file of a core (metal-benchmarks), so no pipeline of this kernel can be refused
// the threadgroup for registers. DERIVED. Were it refused, MLX's launch throws by name before dispatch ("Thread group
// size (...) is greater than the maximum allowed threads per threadgroup", mlx/backend/metal/custom_kernel.cpp), so
// it cannot fail silently; the M1 gate launches 13 to 16 and 32 rows, which take the full 256.
constexpr int kQmvRowsGroupBlocks = 4;

inline const char* rt_qmv_rows_body() {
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

  thread float s[4];
  thread float b[4];
  thread half codes[4][values_per_thread];
  thread float x_thread[values_per_thread];

  for (int m0 = int(tpos.z) * RB; m0 < ROWS; m0 += RB * GROUP_BLOCKS) {
    const device uint8_t* ws = (const device uint8_t*)w + out_row * row_bytes + simd_lid * 8;
    uint group = uint(out_row) * uint(row_groups) + simd_lid / lanes_per_group;
    const device T* xp = x + simd_lid * values_per_thread;
    thread float result[RB][4] = {{0}};

    for (int k = 0; k < COLS; k += block_size) {
      for (int row = 0; row < 4; row++) {
        const device uint8_t* wl = ws + row * row_bytes;
        const uint g = group + uint(row * row_groups);
        s[row] = scales[g];
        b[row] = biases[g];
        if (BITS == 8) {
          for (int i = 0; i < 8; i++) codes[row][i] = half(wl[i]);
        } else {
          const device uint16_t* wh = (const device uint16_t*)wl;
          for (int i = 0; i < 4; i++) {
            const uint16_t four = wh[i];
            codes[row][4 * i] = half(four & 0x000f);
            codes[row][4 * i + 1] = half(four & 0x00f0);
            codes[row][4 * i + 2] = half(four & 0x0f00);
            codes[row][4 * i + 3] = half(four & 0xf000);
          }
        }
      }
      for (int j = 0; j < RB; j++) {
        const int m = m0 + j;
        if (m >= ROWS) {
          break;
        }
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
              accum += x_thread[i] * codes[row][i];
            }
          } else {
            for (int i = 0; i < values_per_thread / 4; i++) {
              accum += (x_thread[4 * i] * codes[row][4 * i] + x_thread[4 * i + 1] * codes[row][4 * i + 1] +
                        x_thread[4 * i + 2] * codes[row][4 * i + 2] + x_thread[4 * i + 3] * codes[row][4 * i + 3]);
            }
          }
          result[j][row] += s[row] * accum + sum * b[row];
        }
      }
      ws += block_size * BITS / 8;
      group += uint(block_size / 64);
      xp += block_size;
    }
    for (int j = 0; j < RB; j++) {
      const int m = m0 + j;
      if (m >= ROWS) {
        break;
      }
      for (int row = 0; row < 4; row++) {
        const float r = simd_sum(result[j][row]);
        if (simd_lid == 0) {
          y[m * OUT + out_row + row] = static_cast<T>(r);
        }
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

// x [rows, cols] bf16, any rows from 1 (the kernel's 32-bit offsets bound them; rt_qmv_rows_check.h), row-contiguous
// after MLX's own check. Returns [rows, out] bf16, each row with the bits MLX's one-row kernel gives it alone.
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
    // No row cap: the thread's state does not grow with the rows, so the cap passed is the largest int and only the
    // offset rule bounds the rows.
    if (const std::string why = qmv_rows_refusal(call, std::numeric_limits<int>::max()); !why.empty()) {
        throw std::invalid_argument("rt_qmv_rows: " + why);
    }
    const int rows = x.shape(0), out = w.shape(0);
    const int blocks = std::min((rows + kQmvRowsBlock - 1) / kQmvRowsBlock, kQmvRowsGroupBlocks);
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {32, out / 4, blocks},
                  {32, 2, blocks},
                  {{"T", mx::bfloat16},
                   {"BITS", bits},
                   {"COLS", x.shape(1)},
                   {"OUT", out},
                   {"ROWS", rows},
                   {"RB", kQmvRowsBlock},
                   {"GROUP_BLOCKS", blocks}},
                  std::nullopt, false, s)[0];
}

}  // namespace rt

// M1 row-sharing dense quantized matmul (4-bit affine, group 64, bf16).
//
// y[m, :] = x[m, :] @ dequant(W)^T for M in 1..32, computed so that every row is BITWISE equal to the M = 1
// mx::quantized_matmul result (MLX qmv_fast: per output row, per lane 16 K-values per 512-wide block, 4 outputs per
// simdgroup, simd_sum across lanes). Rule: the quantized weight words and scales are loaded once per K-block and
// reused for all rows of a tile from registers; each row keeps its own accumulators, so its K-reduction order is the
// M = 1 order regardless of M. Not wired into the engine. Requires N % 8 == 0 and K % 512 == 0.
#pragma once

#include "mlx/mlx.h"

namespace rt {

// x [M, K] bf16, w [N, K/8] uint32, scales/biases [N, K/64] bf16. Returns [M, N] bf16.
// RT_QMV_MR (env, default 4) caps the rows processed per pass over the weights; larger M uses ceil(M / MR) passes.
mlx::core::array qmv_rows(const mlx::core::array& x, const mlx::core::array& w, const mlx::core::array& scales,
                          const mlx::core::array& biases, mlx::core::StreamOrDevice s = {});

}  // namespace rt

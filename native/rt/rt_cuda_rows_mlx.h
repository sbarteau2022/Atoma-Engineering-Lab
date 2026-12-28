// Provenance: written in this repository for packet ROWS-CUDA (ONE_MIND.md 3.7.22), 2026-12-28. No source counterpart.
// Consumer: rt_mlx_model_executor.cpp of a CUDA build, for a step of one token and for the rows of a pass.
//
// The launches of rt_cuda_rows.h through MLX (mx::fast::cuda_kernel, MLX 0.32.5: the grid is total threads, the
// threadgroup the block). A kernel is launched with the same template constants but the count of rows, whether a token
// runs alone or with others: that is what keeps its bits.
#pragma once

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "rt_cuda_rows.h"

namespace rt {

// Rows one launch of the products takes. Past it a pass is several launches: the sums of a block would no longer fit.
constexpr int kCudaRowsMost = 8;
// Tokens one launch of the recurrence takes: the last one and the kMaxDrafts a pass may check (rt_internal.h).
constexpr int kCudaTokensMost = 17;
// Values of a row a thread holds. The sums' order follows from it, so it is one constant for every matrix and row count.
constexpr int kCudaValues = 16;

// Outputs a block makes of a matrix [out, cols] at `rows` rows; 0 when the kernel does not have the matrix. No bit
// follows from it. 32 sums a block for up to 4 rows and 64 above were the fastest of the splits timed on a T4
// (evidence/kaggle/rows-t4/console.txt), if the block's 48 KiB of shared memory hold them.
inline int cuda_rows_block(int out, int cols, int rows) {
    const int lanes = cols / kCudaValues;
    if (rows < 1 || rows > kCudaRowsMost || cols % 64 != 0 || lanes > 1024) return 0;
    int block = 32;
    while (block > 0 && (block * rows > (rows <= 4 ? 32 : 64) || out % block != 0 ||
                         size_t{4} * size_t(lanes) * size_t(block * rows | 1) > 48 * 1024))
        block /= 2;
    return block;
}

// Whether the kernel has the matrix, at every count of rows.
inline bool cuda_rows_takes(const mlx::core::array& w, const mlx::core::array& scales, int group, int bits) {
    if (group != 64 || (bits != 4 && bits != 8) || w.ndim() != 2 || scales.ndim() != 2 ||
        scales.dtype() != mlx::core::bfloat16 || w.shape(1) * 32 / bits != scales.shape(1) * group)
        return false;
    for (int rows = 1; rows <= kCudaRowsMost; ++rows)
        if (cuda_rows_block(w.shape(0), scales.shape(1) * group, rows) == 0) return false;
    return true;
}

// x [rows, cols] bf16 times the affine matrix, rows 1 to kCudaRowsMost: [rows, out] bf16.
inline mlx::core::array cuda_qmv_rows(const mlx::core::array& x, const mlx::core::array& w,
                                      const mlx::core::array& scales, const mlx::core::array& biases, int bits,
                                      const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto kernel = mx::fast::cuda_kernel("rt_cuda_qmv_rows", {"w", "scales", "biases", "x"}, {"y"},
                                                     cuda_qmv_rows_body(), cuda_rows_header());
    const int rows = x.shape(0), cols = x.shape(1), out = w.shape(0), block = cuda_rows_block(out, cols, rows);
    if (x.dtype() != mx::bfloat16 || cols != scales.shape(1) * 64 || block == 0)
        throw std::invalid_argument("cuda_qmv_rows: rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) +
                                    " out=" + std::to_string(out) + " are not this kernel's");
    const int lanes = cols / kCudaValues;
    return kernel({w, scales, biases, x}, {mx::Shape{rows, out}}, {mx::bfloat16}, {lanes * (out / block), 1, 1},
                  {lanes, 1, 1},
                  {{"T", mx::bfloat16}, {"BITS", bits}, {"COLS", cols}, {"ROWS", rows}, {"V", kCudaValues}, {"B", block}},
                  std::nullopt, false, s)[0];
}

// Whether the recurrence's kernel has these heads.
inline bool cuda_gdn_takes(int Hk, int Hv, int Dk, int Dv) {
    return Hk > 0 && Hv % Hk == 0 && Dk % 64 == 0 && Dv % 8 == 0;
}

// The recurrence over T tokens (1 to kCudaTokensMost) of each of S sequences. q, k [S, T, Hk, Dk], v [S, T, Hv, Dv],
// beta [S, T, Hv] bf16, g [S, T, Hv] and state [S, Hv, Dv, Dk] f32. Returns y [S, T, Hv, Dv] bf16, then the state
// [S, Hv, Dv, Dk] after each token.
inline std::vector<mlx::core::array> cuda_gdn_rows(const mlx::core::array& q, const mlx::core::array& k,
                                                   const mlx::core::array& v, const mlx::core::array& g,
                                                   const mlx::core::array& beta, const mlx::core::array& state,
                                                   const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    // One kernel a count of tokens: its outputs are named in its text.
    static const std::vector<mx::fast::CustomKernelFunction> kernels = [] {
        std::vector<mx::fast::CustomKernelFunction> all;
        for (int t = 1; t <= kCudaTokensMost; ++t) {
            std::vector<std::string> outs{"y"};
            for (const std::string& n : cuda_gdn_rows_states(t)) outs.push_back(n);
            all.push_back(mx::fast::cuda_kernel("rt_cuda_gdn_rows_" + std::to_string(t),
                                                {"q", "k", "v", "g", "beta", "state"}, outs, cuda_gdn_rows_body(),
                                                cuda_gdn_rows_header(t)));
        }
        return all;
    }();
    const int S = q.shape(0), T = q.shape(1), Hk = q.shape(2), Dk = q.shape(3), Hv = v.shape(2), Dv = v.shape(3);
    if (T < 1 || T > kCudaTokensMost || !cuda_gdn_takes(Hk, Hv, Dk, Dv) || q.dtype() != mx::bfloat16 ||
        k.dtype() != mx::bfloat16 || v.dtype() != mx::bfloat16 || beta.dtype() != mx::bfloat16 ||
        g.dtype() != mx::float32 || state.dtype() != mx::float32 || state.shape() != mx::Shape{S, Hv, Dv, Dk})
        throw std::invalid_argument("cuda_gdn_rows: tokens=" + std::to_string(T) + " Hk=" + std::to_string(Hk) + " Hv=" +
                                    std::to_string(Hv) + " Dk=" + std::to_string(Dk) + " Dv=" + std::to_string(Dv) +
                                    " or their types are not this kernel's");
    std::vector<mx::Shape> shapes(size_t(T) + 1, state.shape());
    std::vector<mx::Dtype> types(size_t(T) + 1, mx::float32);
    shapes[0] = {S, T, Hv, Dv};
    types[0] = mx::bfloat16;
    return kernels[size_t(T - 1)]({q, k, v, g, beta, state}, shapes, types, {Dv * 32, Hv, S}, {256, 1, 1},
                                  {{"OutT", mx::bfloat16}, {"S", S}, {"T", T}, {"Hk", Hk}, {"Hv", Hv}, {"Dk", Dk}, {"Dv", Dv}},
                                  std::nullopt, false, s);
}

// The depthwise convolution of T tokens, taps [C, K, 1] bf16: y [T, 1, C]. line is either one sequence's
// [1, T + K - 1, C], whose windows overlap, or a window for each token, [T, K, C].
inline mlx::core::array cuda_conv_rows(const mlx::core::array& line, const mlx::core::array& taps, int T,
                                       const mlx::core::Stream& s) {
    namespace mx = mlx::core;
    static const auto kernel = mx::fast::cuda_kernel("rt_cuda_conv_rows", {"line", "taps"}, {"y"}, cuda_conv_rows_body(),
                                                     cuda_rows_header());
    const int C = line.shape(2), K = taps.shape(1);
    const bool apart = line.shape(0) == T && line.shape(1) == K;
    if (taps.shape(0) != C || (!apart && line.shape() != mx::Shape{1, T + K - 1, C}) || line.dtype() != mx::bfloat16 ||
        taps.dtype() != mx::bfloat16)
        throw std::invalid_argument("cuda_conv_rows: tokens=" + std::to_string(T) + " channels=" + std::to_string(C) +
                                    " window=" + std::to_string(K) + " do not fit the line or its type");
    return kernel({line, taps}, {mx::Shape{T, 1, C}}, {mx::bfloat16}, {(C + 255) / 256 * 256, 1, 1}, {256, 1, 1},
                  {{"OutT", mx::bfloat16}, {"T", T}, {"C", C}, {"K", K}, {"STEP", apart ? K : 1}}, std::nullopt, false,
                  s)[0];
}

}  // namespace rt

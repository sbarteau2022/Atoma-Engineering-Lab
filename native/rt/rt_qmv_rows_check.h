// Provenance: written in this repository, 2026-12-18, for the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8).
// Consumers: rt_qmv_rows.h, rt_qmv_rows_few.h and rt_qmv_rows_ru.h (their launchers refuse through it),
// rt_mlx_model_executor.cpp (which kernel takes a pass), scripts/bench/qmv_rows_sweep.mm (the shipped rt_qmv_rows is
// called only after it), native/rt/tests/test_qmv_rows_check.cpp and test_qmv_rows_emulated.cpp. No MLX here, so the refusals are
// tested on any machine.
//
// What a row kernel of the qmv_fast family can take: 1 to cap rows of x [rows, cols], one affine matrix [out, cols]
// packed into words of 32 bits, group 64, 4 or 8 bits. MLX sends one row to qmv_fast only when cols is a multiple of
// 512, and a simdgroup writes 4 of the 8 output rows a threadgroup holds, so out is a multiple of 8.
#pragma once

#include <string>

namespace rt {

struct QmvRowsCall {
    int rows;        // rows of x
    int cols;        // columns of x, the matrix's input width
    int out;         // rows of the matrix
    int bits;        // 4 or 8
    int w_words;     // packed words a matrix row
    int scale_rows;  // rows of scales (and of biases)
    int scale_cols;  // groups a matrix row
};

// The kernels of this family index the matrix, x and y with 32-bit signed offsets (out_row * row_bytes,
// m * COLS, m * OUT + out_row). Empty when every such offset of the call fits; otherwise the refusal. A matrix whose
// packed bytes pass 2^31 - 1 would wrap the offset on the GPU, where nothing reports it, so the host refuses it
// (outside audit 2026-12-19, ONE_MIND.md 8.4.21). No shape served today is near the bound: the largest matrix of the
// baseline checkpoint is the head, 248320 x 1024 at 8 bits, 254 MB.
inline std::string qmv_rows_offsets_refusal(long long rows, long long cols, long long out, long long bits) {
    constexpr long long kMax = 2147483647LL;
    auto n = [](long long v) { return std::to_string(v); };
    if (rows < 1 || cols < 1 || out < 1 || bits < 1) return "";  // named by the rules below
    if (out > (kMax * 8 / bits) / cols) {
        return "matrix bytes above the kernel's 32-bit offsets (out=" + n(out) + ", cols=" + n(cols) + ", bits=" +
               n(bits) + ", limit=" + n(kMax) + ")";
    }
    if (rows > kMax / cols) return "x values above the kernel's 32-bit offsets (rows=" + n(rows) + ", cols=" + n(cols) + ")";
    if (rows > kMax / out) return "y values above the kernel's 32-bit offsets (rows=" + n(rows) + ", out=" + n(out) + ")";
    return "";
}

// Empty when the call can launch; otherwise the refusal, which starts with the name of the broken rule.
inline std::string qmv_rows_refusal(const QmvRowsCall& c, int cap) {
    auto n = [](int v) { return std::to_string(v); };
    if (c.rows < 1) return "rows below 1 (rows=" + n(c.rows) + ")";
    if (c.rows > cap) return "rows above the cap (rows=" + n(c.rows) + ", cap=" + n(cap) + ")";
    if (c.bits != 4 && c.bits != 8) return "bits not 4 or 8 (bits=" + n(c.bits) + ")";
    if (c.cols < 512 || c.cols % 512 != 0) return "cols not a multiple of 512 (cols=" + n(c.cols) + ")";
    if (c.out < 8 || c.out % 8 != 0) return "out not a multiple of 8 (out=" + n(c.out) + ")";
    if (static_cast<long long>(c.w_words) * 32 != static_cast<long long>(c.cols) * c.bits) {
        return "packed width does not match cols (words=" + n(c.w_words) + ", cols=" + n(c.cols) + ", bits=" +
               n(c.bits) + ")";
    }
    if (c.scale_rows != c.out || static_cast<long long>(c.scale_cols) * 64 != c.cols) {
        return "group not 64 (scales " + n(c.scale_rows) + "x" + n(c.scale_cols) + " for a matrix " + n(c.out) +
               "x" + n(c.cols) + ")";
    }
    return qmv_rows_offsets_refusal(c.rows, c.cols, c.out, c.bits);
}

// The kernel of few rows (rt_qmv_rows_few.h): how many rows one thread holds in a pass of `rows` rows at `bits`, a divisor
// of `rows`; 0 where rt_qmv_rows takes the pass. It is not 0 only where whole steps were measured faster with that kernel,
// by a rule written before the run (evidence/metal4/rows-few, PREREG-2.txt and run2.txt).
// Why two of four at 4 bits. Registers of 32 bits a thread (hand count, DERIVED): x 16 a row, its sum 1, its partial sums
// 4, the codes 8 (as half), the packed weights 2, scale and bias 2, pointers and loop state about 12. With four rows held a
// step took 4.3 times as long on an M1 (run1.txt), a spill by the look of it. At 8 bits a row's x takes 8 and four fit.
constexpr int qmv_rows_few_held(int bits, int rows) {
    if (bits == 8) return rows == 8 ? 4 : 0;
    if (bits != 4) return 0;
    if (rows == 2 || rows == 3) return rows;
    return rows == 4 || rows == 8 ? 2 : 0;
}

}  // namespace rt

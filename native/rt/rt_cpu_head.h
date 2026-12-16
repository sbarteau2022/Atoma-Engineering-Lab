// Provenance: written in this repository for packet K-11 arm (b) (ONE_MIND.md 8.4.7), 2026-12-16.
// Consumer: rt_mlx_model_executor.cpp, when settings.test_arm is RT_MLX_ARM_CPU_HEAD + p.
//
// The first `rows` rows of an affine-quantized matrix times one vector, on the CPU: each block of rows is
// dequantized to float32 and handed to Accelerate's cblas_sgemv, which runs on the CPU's matrix unit. The sum is
// not in the order of MLX's Metal kernel, so a row can differ from the GPU's in its last bits; the arm's reader
// compares the tokens and says so. Returns the largest bfloat16 logit and the lowest row holding it.
#pragma once

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK  // the CBLAS interface that is not deprecated
#endif
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace rt {

struct CpuHeadMax {
    float value;
    uint32_t row;
};

// codes: `bits` (4 or 8) per weight, row after row, low nibble first; scales, biases: [rows, cols / 64].
inline CpuHeadMax rt_cpu_head_max(const uint8_t* codes, const mlx::core::bfloat16_t* scales,
                                  const mlx::core::bfloat16_t* biases, int bits, size_t rows, size_t cols,
                                  const mlx::core::bfloat16_t* x) {
    constexpr size_t kGroup = 64, kBlock = 32;
    const size_t row_bytes = cols * size_t(bits) / 8, groups = cols / kGroup, blocks = (rows + kBlock - 1) / kBlock;
    std::vector<float> xf(cols);
    for (size_t j = 0; j < cols; ++j) xf[j] = float(x[j]);
    std::vector<CpuHeadMax> best(blocks);
    const float* xp = xf.data();
    CpuHeadMax* bp = best.data();
    dispatch_apply(blocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t b) {
        thread_local std::vector<float> dense;
        dense.resize(kBlock * cols);
        const size_t r0 = b * kBlock, n = std::min(kBlock, rows - r0);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* c = codes + (r0 + i) * row_bytes;
            float* d = dense.data() + i * cols;
            for (size_t g = 0; g < groups; ++g) {
                const float32x4_t s = vdupq_n_f32(float(scales[(r0 + i) * groups + g]));
                const float32x4_t z = vdupq_n_f32(float(biases[(r0 + i) * groups + g]));
                for (size_t k = 0; k < kGroup; k += 16, d += 16) {
                    uint8x16_t q;
                    if (bits == 8) {
                        q = vld1q_u8(c);
                        c += 16;
                    } else {
                        const uint8x8_t p = vld1_u8(c);
                        c += 8;
                        q = vcombine_u8(vzip1_u8(vand_u8(p, vdup_n_u8(15)), vshr_n_u8(p, 4)),
                                        vzip2_u8(vand_u8(p, vdup_n_u8(15)), vshr_n_u8(p, 4)));
                    }
                    const uint16x8_t lo = vmovl_u8(vget_low_u8(q)), hi = vmovl_high_u8(q);
                    vst1q_f32(d, vfmaq_f32(z, s, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)))));
                    vst1q_f32(d + 4, vfmaq_f32(z, s, vcvtq_f32_u32(vmovl_high_u16(lo))));
                    vst1q_f32(d + 8, vfmaq_f32(z, s, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))));
                    vst1q_f32(d + 12, vfmaq_f32(z, s, vcvtq_f32_u32(vmovl_high_u16(hi))));
                }
            }
        }
        float y[kBlock];
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, int(n), int(cols), 1.0f, dense.data(), int(cols), xp, 1, 0.0f, y, 1);
        CpuHeadMax m{float(mlx::core::bfloat16_t(y[0])), uint32_t(r0)};
        for (size_t i = 1; i < n; ++i) {
            const float v = float(mlx::core::bfloat16_t(y[i]));
            if (v > m.value) m = {v, uint32_t(r0 + i)};
        }
        bp[b] = m;
    });
    CpuHeadMax m = best[0];
    for (const CpuHeadMax& c : best)
        if (c.value > m.value) m = c;
    return m;
}

}  // namespace rt

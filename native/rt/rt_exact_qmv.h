// Provenance: written in Atoma-Engineering-Lab for packet T-S1d (ONE_MIND.md 3.4.5.4, design E1). No source
// counterpart. PROPOSED.
//
// The exact quantized matrix-vector product: y = x W^T for an MLX affine matrix (group 64, 4 or 8 bits), whose
// every sum is an integer sum, so its result does not depend on the order the adds are done in, the tile, the
// device or how many vectors share a launch. The same text is the C++ twin (compiled here) and the Metal kernels'
// functions (rt_exact_qmv_mlx.h), in the pattern of rt_pmath.h; the pinned flush-to-zero contract holds throughout.
//
// The method. MLX's affine format: in group g of 64 inputs, w = scale_g * q + bias_g with q an integer of 4 or 8
// bits, so a row's product is the sum over groups of scale_g * S_g + bias_g * X_g, S_g = sum q_i x_i and
// X_g = sum x_i. A normal bfloat16 x_i is +-m_i 2^(e_i - 134) with m_i an integer in [128, 255] and e_i its biased
// exponent. Take E, the largest e_i of the vector, and a window of RTEX_W bits: x_i becomes the integer
// +-m_i 2^(e_i - E + RTEX_W), so x_i = that integer times 2^(E - RTEX_W - 134), and an x_i with e_i < E - RTEX_W
// (more than 2^RTEX_W below the vector's largest) counts as zero: that, and bfloat16 subnormals read as zeros, is
// the contract. Then S_g and X_g are exact sums of 64-bit integers (|q m| < 2^16, shift <= 40, 64 terms: < 2^62).
// Each group is rounded once, v_g = fma(scale_g, float(S_g), bias_g * float(X_g)) times the exact power
// 2^(E - RTEX_W - 134); int64 to float is rounded to nearest even by bits (rtex_i64_f), and every float operand
// is a multiple of 2^-149, so a result below 2^-126 is exact as a subnormal and flushing it is the same on every
// device. The groups of a row are added in one fixed pairwise tree (stride 1, 2, 4, ...: a[g] += a[g + stride] for
// g a multiple of 2 stride), then rounded to bfloat16 to nearest even. A non-finite x makes every output of that
// vector NaN.
//
// RTEX_W is 40, not the 33 of the design text: the 64-bit bound allows up to 41 and a wider window drops less of
// a vector; changed before any code ran.
//
// As with rt_pmath.h the functions are the argument of RTEX_SOURCE, with no comment or preprocessor line inside.
//  rtex_i64_f(v)          v rounded to float, to nearest even, by bits.
//  rtex_ldexp(p, n)       p * 2^n exactly, or a zero of p's sign below 2^-126, or infinity above the range.
//  rtex_x_exp(xb)         the biased exponent of a bfloat16: 0 for a zero or subnormal, 255 for inf or NaN.
//  rtex_x_pack(xb, emax)  x as the windowed integer, packed m * 256 + shift (m signed, shift in [0, RTEX_W]); 0 for
//                         an x read as zero.
//  rtex_term(q, p)        q * m << shift as a 64-bit integer.
//  rtex_dot8, rtex_dot4   S_g of one group from its packed weight words (16 at 8 bits, 8 at 4 bits, low bits first,
//                         MLX's packing) and its 64 packed inputs.
//  rtex_xsum              X_g of one group.
//  rtex_group(s, xs, scale, bias, n)  v_g, scale and bias as bfloat16 bits, n = E - RTEX_W - 134.
//  rtex_tree(a, G)        the fixed pairwise tree over a[0..G), result in a[0] (the C++ twin; the Metal kernel runs
//                         the same pairs in parallel, one barrier a level).
#pragma once

#include "rt_pmath.h"

#include <cstdint>
#include <string>
#include <vector>

typedef int32_t rtex_i32;
typedef int64_t rtex_i64;
typedef uint64_t rtex_u64;
#define RTEX_W 40
#define RTEX_DEV
#define RTEX_THR
#define RTEX_CLZ32(x) ((rtpm_u32)__builtin_clz((unsigned)(x)))

#define RTEX_METAL_PRELUDE                                                                                   \
    "typedef int rtex_i32;\n"                                                                                \
    "typedef long rtex_i64;\n"                                                                               \
    "typedef ulong rtex_u64;\n"                                                                              \
    "#define RTEX_W 40\n"                                                                                    \
    "#define RTEX_DEV device\n"                                                                              \
    "#define RTEX_THR thread\n"                                                                              \
    "#define RTEX_CLZ32(x) ((rtpm_u32)metal::clz((uint)(x)))\n"

#define RTEX_SOURCE(EMIT) EMIT( \
RTPM_FN float rtex_i64_f(rtex_i64 v) { \
    if (v == 0) return 0.0f; \
    rtpm_u32 sign = v < 0 ? 0x80000000u : 0u; \
    rtex_u64 u = v < 0 ? ((rtex_u64)0) - (rtex_u64)v : (rtex_u64)v; \
    rtpm_u32 hi = (rtpm_u32)(u >> 32); \
    rtex_i32 lz = hi != 0u ? (rtex_i32)RTEX_CLZ32(hi) : 32 + (rtex_i32)RTEX_CLZ32((rtpm_u32)u); \
    rtex_i32 p = 63 - lz; \
    rtex_u64 mant = 0; \
    if (p <= 23) { \
        mant = u << (rtex_u64)(23 - p); \
    } else { \
        rtex_i32 sh = p - 23; \
        mant = u >> (rtex_u64)sh; \
        rtex_u64 rem = u & ((((rtex_u64)1) << (rtex_u64)sh) - (rtex_u64)1); \
        rtex_u64 halfway = ((rtex_u64)1) << (rtex_u64)(sh - 1); \
        if (rem > halfway || (rem == halfway && (mant & (rtex_u64)1) != (rtex_u64)0)) mant += (rtex_u64)1; \
        if (mant == (((rtex_u64)1) << (rtex_u64)24)) { \
            mant >>= (rtex_u64)1; \
            p += 1; \
        } \
    } \
    return RTPM_F(sign | (((rtpm_u32)(p + 127)) << 23) | (((rtpm_u32)mant) & 0x7fffffu)); \
} \
 \
RTPM_FN float rtex_ldexp(float x, rtex_i32 n) { \
    rtpm_u32 b = RTPM_BITS(x); \
    rtex_i32 e = (rtex_i32)((b >> 23) & 0xffu); \
    if (e == 0) return RTPM_F(b & 0x80000000u); \
    if (e == 255) return x; \
    rtex_i32 f = e + n; \
    if (f < 1) return RTPM_F(b & 0x80000000u); \
    if (f > 254) return RTPM_F((b & 0x80000000u) | 0x7f800000u); \
    return RTPM_F((b & 0x807fffffu) | (((rtpm_u32)f) << 23)); \
} \
 \
RTPM_FN rtex_i32 rtex_x_exp(rtpm_u16 xb) { return (rtex_i32)((((rtpm_u32)xb) >> 7) & 0xffu); } \
 \
RTPM_FN rtex_i32 rtex_x_pack(rtpm_u16 xb, rtex_i32 emax) { \
    rtex_i32 eb = rtex_x_exp(xb); \
    if (eb == 0 || eb == 255) return 0; \
    rtex_i32 sh = eb - emax + RTEX_W; \
    if (sh < 0) return 0; \
    rtex_i32 m = (rtex_i32)(0x80u | (((rtpm_u32)xb) & 0x7fu)); \
    if ((((rtpm_u32)xb) & 0x8000u) != 0u) m = -m; \
    return m * 256 + sh; \
} \
 \
RTPM_FN rtex_i64 rtex_term(rtex_i32 q, rtex_i32 p) { \
    rtex_i32 prod = q * (p >> 8); \
    return (rtex_i64)(((rtex_u64)(rtex_i64)prod) << (rtex_u64)(p & 255)); \
} \
 \
RTPM_FN rtex_i64 rtex_dot8(RTEX_THR const rtpm_u32* w, RTEX_DEV const rtex_i32* xp) { \
    rtex_i64 s = 0; \
    for (rtex_i32 j = 0; j < 16; ++j) { \
        rtpm_u32 word = w[j]; \
        for (rtex_i32 k = 0; k < 4; ++k) { \
            s += rtex_term((rtex_i32)((word >> (rtpm_u32)(8 * k)) & 0xffu), xp[4 * j + k]); \
        } \
    } \
    return s; \
} \
 \
RTPM_FN rtex_i64 rtex_dot4(RTEX_THR const rtpm_u32* w, RTEX_DEV const rtex_i32* xp) { \
    rtex_i64 s = 0; \
    for (rtex_i32 j = 0; j < 8; ++j) { \
        rtpm_u32 word = w[j]; \
        for (rtex_i32 k = 0; k < 8; ++k) { \
            s += rtex_term((rtex_i32)((word >> (rtpm_u32)(4 * k)) & 0xfu), xp[8 * j + k]); \
        } \
    } \
    return s; \
} \
 \
RTPM_FN rtex_i64 rtex_xsum(RTEX_DEV const rtex_i32* xp) { \
    rtex_i64 s = 0; \
    for (rtex_i32 i = 0; i < 64; ++i) s += rtex_term(1, xp[i]); \
    return s; \
} \
 \
RTPM_FN float rtex_group(rtex_i64 s, rtex_i64 xs, rtpm_u16 scale_b, rtpm_u16 bias_b, rtex_i32 n) { \
    float sc = rtpm_bf16_f(scale_b); \
    float bi = rtpm_bf16_f(bias_b); \
    float p = rtpm_ftz(bi * rtex_i64_f(xs)); \
    float v = rtpm_ftz(RTPM_FMA(sc, rtex_i64_f(s), p)); \
    return rtex_ldexp(v, n); \
} \
 \
RTPM_FN void rtex_tree(RTEX_THR float* a, rtex_i32 g_count) { \
    for (rtex_i32 stride = 1; stride < g_count; stride *= 2) { \
        for (rtex_i32 g = 0; g + stride < g_count; g += 2 * stride) a[g] = rtpm_ftz(a[g] + a[g + stride]); \
    } \
} \
)

RTEX_SOURCE(RTPM_EMIT_CODE)

// The text a Metal kernel prepends: the pinned math's header, then these functions.
inline const char* rtex_metal_header() {
    static const char* text = RTEX_METAL_PRELUDE RTEX_SOURCE(RTPM_EMIT_TEXT);
    return text;
}

#define RTEX_CUDA_PRELUDE                                                                                    \
    "typedef int rtex_i32;\n"                                                                                \
    "typedef long long rtex_i64;\n"                                                                          \
    "typedef unsigned long long rtex_u64;\n"                                                                 \
    "#define RTEX_W 40\n"                                                                                    \
    "#define RTEX_DEV\n"                                                                                     \
    "#define RTEX_THR\n"                                                                                     \
    "#define RTEX_CLZ32(x) ((rtpm_u32)__clz((int)(x)))\n"

// The same for a CUDA kernel (rt_mlx_kernel.h): rtpm_cuda_header() first, then this.
inline const char* rtex_cuda_header() {
    static const char* text = RTEX_CUDA_PRELUDE RTEX_SOURCE(RTPM_EMIT_TEXT);
    return text;
}

namespace rt {

// The exponent of the windowed integers of one vector of k bfloat16 values: E (the largest biased exponent of a
// normal finite value, 0 when none), and whether a value is infinite or NaN.
struct ExactVec {
    rtex_i32 emax = 0;
    bool nonfinite = false;
};
inline ExactVec exact_vec_info(const rtpm_u16* x, int k) {
    ExactVec v;
    for (int i = 0; i < k; ++i) {
        const rtex_i32 e = rtex_x_exp(x[i]);
        if (e == 255)
            v.nonfinite = true;
        else if (e > v.emax)
            v.emax = e;
    }
    return v;
}
// The scale exponent n of a vector's groups.
inline rtex_i32 exact_scale_exp(rtex_i32 emax) { return emax - RTEX_W - 134; }

// Why the exact kernel cannot take a matrix, or empty: affine, group 64, 4 or 8 bits, k a multiple of 64 with at
// most 256 groups (one threadgroup holds a row's groups), packed words and scales of the matching shapes, and every
// offset of the kernels inside 32 bits.
inline std::string exact_qmv_refusal(long long k, long long out, int bits, int group, long long w_words,
                                     long long scale_rows, long long scale_cols) {
    auto n = [](long long v) { return std::to_string(v); };
    if (group != 64) return "group size " + n(group) + " (the exact kernel takes 64)";
    if (bits != 4 && bits != 8) return "bits " + n(bits) + " (the exact kernel takes 4 or 8)";
    if (k < 64 || k % 64 != 0) return "input width " + n(k) + " is not a positive multiple of 64";
    if (k / 64 > 256) return "input width " + n(k) + " has more than 256 groups";
    if (w_words != k * bits / 32) return "packed words a row " + n(w_words) + " for width " + n(k) + " at " + n(bits) + " bits";
    if (scale_rows != out || scale_cols != k / 64)
        return "scales [" + n(scale_rows) + ", " + n(scale_cols) + "] for a matrix [" + n(out) + ", " + n(k) + "]";
    if (out < 1 || out > 2147483647LL / w_words) return "matrix of " + n(out) + " rows above 32-bit offsets";
    return "";
}

// The C++ twin over m vectors: x [m, k] bfloat16 bits, w [out, k * bits / 32] packed words, scales and biases
// [out, k / 64] bfloat16 bits; y [m, out] bfloat16 bits. The caller checked exact_qmv_refusal.
inline void exact_qmv_cpu(const rtpm_u16* x, const rtpm_u32* w, const rtpm_u16* scales, const rtpm_u16* biases,
                          rtpm_u16* y, int m, int k, int out, int bits) {
    const int g_count = k / 64;
    const int wpr = k * bits / 32;
    const int wpg = 64 * bits / 32;
    std::vector<rtex_i32> xp(static_cast<size_t>(k));
    std::vector<rtex_i64> xs(static_cast<size_t>(g_count));
    std::vector<float> acc(static_cast<size_t>(g_count));
    rtpm_u32 wq[16];
    for (int v = 0; v < m; ++v) {
        const rtpm_u16* xv = x + size_t(v) * size_t(k);
        const ExactVec info = exact_vec_info(xv, k);
        for (int i = 0; i < k; ++i) xp[size_t(i)] = rtex_x_pack(xv[i], info.emax);
        for (int g = 0; g < g_count; ++g) xs[size_t(g)] = rtex_xsum(xp.data() + 64 * g);
        const rtex_i32 n = exact_scale_exp(info.emax);
        for (int r = 0; r < out; ++r) {
            for (int g = 0; g < g_count; ++g) {
                if (info.nonfinite) {
                    acc[size_t(g)] = RTPM_NAN;
                    continue;
                }
                const rtpm_u32* wg = w + size_t(r) * size_t(wpr) + size_t(g) * size_t(wpg);
                for (int j = 0; j < wpg; ++j) wq[j] = wg[j];
                const rtex_i64 s = bits == 8 ? rtex_dot8(wq, xp.data() + 64 * g) : rtex_dot4(wq, xp.data() + 64 * g);
                const size_t sg = size_t(r) * size_t(g_count) + size_t(g);
                acc[size_t(g)] = rtex_group(s, xs[size_t(g)], scales[sg], biases[sg], n);
            }
            rtex_tree(acc.data(), g_count);
            y[size_t(v) * size_t(out) + size_t(r)] = rtpm_bf16(acc[0]);
        }
    }
}

}  // namespace rt

// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5, FX-Q). No source
// counterpart. PROPOSED.
//
// The row-exact quantized product of the fixed-point step, and the argmax over its exact rows. Integer arithmetic
// only; the same text is the C++ twin (here) and the Metal kernels' functions (rt_fx_qmv_mlx.h).
//
// The method. x is a block fixed-point vector: x_i = m_i 2^e, |m_i| <= 2^30. The matrix is MLX's affine format:
// in group g of 64 inputs, w = scale_g q + bias_g with q an integer of 4 or 8 bits and scale_g, bias_g bfloat16,
// each +-s 2^(be - 134) with s in [128, 255] (be its biased exponent; a zero or subnormal reads as zero, the pinned
// contract). So row r's product is 2^e times
//     sum_g  s_g S_g 2^(se_g - 134) + b_g X_g 2^(bex_g - 134),   S_g = sum q_i m_i,  X_g = sum m_i,
// and every term is an integer times a power of two. With emin_r the smallest exponent of a nonzero scale or bias of
// the row, each term shifted left by (its exponent - emin_r) is an integer, and the row is one exact signed 128-bit
// integer R_r with value R_r 2^(emin_r - 134 + e): no rounding at all. The bounds: |q| <= 255, |m| <= 2^31, 64
// terms: |S_g| < 2^45; times s < 2^8: < 2^53; shifted by at most RTFXQ_SPREAD (64) and summed over at most 256
// groups, twice: < 2^(53 + 64 + 9) = 2^126. A matrix whose row has a larger spread of exponents is refused at load
// (fx_row_exponents), by name.
//
// After the product, two uses. fx requantization: the vector's rows onto one block fixed-point grid, the shift that
// puts the largest |value| at bit 29, ties to even (the one rounding of FX-Q). Argmax (the LM head): the index of
// the largest exact value R_r 2^emin_r, ties to the lowest index; nothing rounds between the hidden state and the
// token.
//
// As in rt_pmath.h the functions are the argument of RTFXQ_SOURCE, with no comment or preprocessor line inside.
//  rtfxq_dot8(wq, x), rtfxq_dot4   S_g from the group's packed words (16 at 8 bits, 8 at 4, low bits first) and its
//                       64 int32 inputs.
//  rtfxq_xsum(x)        X_g.
//  rtfxq_bexp(b)        a bfloat16's biased exponent, 0 for zero/subnormal, 255 for inf/NaN.
//  rtfxq_term(S, X, sc, bi, emin)  the group's term as a signed 128-bit integer in units of 2^(emin - 134).
//  rtfxq_top(R, emin)   msb(|R|) + emin, the position of the value's top bit; -100000 for zero.
//  rtfxq_gt(a, ea, b, eb)  whether a 2^ea > b 2^eb exactly.
#pragma once

#include "rt_fx.h"

#include <string>
#include <vector>

#define RTFXQ_SPREAD 64

#define RTFXQ_SOURCE(EMIT) EMIT( \
RTFX_FN rtfx_i64 rtfxq_dot8(thread_or_host_u32 wq, rtfx_dev_i32 x) { \
    rtfx_i64 s = 0; \
    for (rtfx_i32 j = 0; j < 16; ++j) { \
        rtfx_u32 wd = wq[j]; \
        for (rtfx_i32 b = 0; b < 4; ++b) \
            s += (rtfx_i64)((wd >> (rtfx_u32)(8 * b)) & 0xffu) * (rtfx_i64)x[4 * j + b]; \
    } \
    return s; \
} \
RTFX_FN rtfx_i64 rtfxq_dot4(thread_or_host_u32 wq, rtfx_dev_i32 x) { \
    rtfx_i64 s = 0; \
    for (rtfx_i32 j = 0; j < 8; ++j) { \
        rtfx_u32 wd = wq[j]; \
        for (rtfx_i32 b = 0; b < 8; ++b) \
            s += (rtfx_i64)((wd >> (rtfx_u32)(4 * b)) & 0xfu) * (rtfx_i64)x[8 * j + b]; \
    } \
    return s; \
} \
RTFX_FN rtfx_i64 rtfxq_xsum(rtfx_dev_i32 x) { \
    rtfx_i64 s = 0; \
    for (rtfx_i32 j = 0; j < 64; ++j) s += (rtfx_i64)x[j]; \
    return s; \
} \
RTFX_FN rtfx_i32 rtfxq_bexp(rtfx_u16 b) { return (rtfx_i32)((b >> 7) & 0xffu); } \
RTFX_FN rtfx_u128 rtfxq_part(rtfx_i64 v, rtfx_u16 b, rtfx_i32 emin) { \
    rtfx_i32 be = rtfxq_bexp(b); \
    if (be == 0 || v == 0) return rtfx_mk(0, 0); \
    rtfx_i64 sig = (rtfx_i64)(128u | (b & 0x7fu)); \
    rtfx_u128 p = rtfx_shl(rtfx_mul_i64(v, (b & 0x8000u) != 0u ? -sig : sig), be - emin); \
    return p; \
} \
RTFX_FN rtfx_u128 rtfxq_term(rtfx_i64 s, rtfx_i64 xs, rtfx_u16 sc, rtfx_u16 bi, rtfx_i32 emin) { \
    return rtfx_add(rtfxq_part(s, sc, emin), rtfxq_part(xs, bi, emin)); \
} \
RTFX_FN rtfx_i32 rtfxq_top(rtfx_u128 r, rtfx_i32 emin) { \
    rtfx_u128 a = rtfx_is_neg(r) ? rtfx_neg(r) : r; \
    rtfx_i32 m = rtfx_msb128(a); \
    return m < 0 ? -100000 : m + emin; \
} \
RTFX_FN bool rtfxq_gt(rtfx_u128 a, rtfx_i32 ea, rtfx_u128 b, rtfx_i32 eb) { \
    bool na = rtfx_is_neg(a), nb = rtfx_is_neg(b); \
    bool za = a.hi == (rtfx_u64)0 && a.lo == (rtfx_u64)0, zb = b.hi == (rtfx_u64)0 && b.lo == (rtfx_u64)0; \
    if (na != nb) return nb; \
    if (za || zb) return za ? (zb ? false : nb) : !na; \
    rtfx_i32 ta = rtfxq_top(a, ea), tb = rtfxq_top(b, eb); \
    if (ta != tb) return na ? ta < tb : ta > tb; \
    rtfx_u128 aa = ea > eb ? rtfx_shl(a, ea - eb) : a; \
    rtfx_u128 bb = eb > ea ? rtfx_shl(b, eb - ea) : b; \
    rtfx_u128 d = rtfx_sub(bb, aa); \
    return rtfx_is_neg(d); \
} \
)

#define thread_or_host_u32 const rtfx_u32*
#define rtfx_dev_i32 const rtfx_i32*
RTFXQ_SOURCE(RTFX_EMIT_CODE)
#undef thread_or_host_u32
#undef rtfx_dev_i32

inline const char* rtfxq_metal_header() {
    static const char* text =
        "#define thread_or_host_u32 thread const rtfx_u32*\n"
        "#define rtfx_dev_i32 const device rtfx_i32*\n" RTFXQ_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}
inline const char* rtfxq_source_text() {
    static const char* text = RTFXQ_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

namespace rt {

// Each row's emin (the smallest biased exponent of a nonzero scale or bias; 0 for an all-zero row) from the matrix's
// scales and biases as bfloat16 bits [out, G], or a refusal naming the row: an inf/NaN scale or bias, or a spread of
// exponents within a row above RTFXQ_SPREAD (the 128-bit bound).
inline std::string fx_row_exponents(const rtfx_u16* sc, const rtfx_u16* bi, int out, int groups,
                                    std::vector<rtfx_i32>& emin) {
    emin.assign(size_t(out), 0);
    for (int r = 0; r < out; ++r) {
        rtfx_i32 lo = 1000, hi = -1;
        for (int g = 0; g < groups; ++g)
            for (rtfx_u16 b : {sc[size_t(r) * groups + g], bi[size_t(r) * groups + g]}) {
                const rtfx_i32 be = rtfxq_bexp(b);
                if (be == 255)
                    return "row " + std::to_string(r) + " group " + std::to_string(g) +
                           " has an infinite or NaN scale or bias";
                if (be == 0) continue;
                lo = std::min(lo, be);
                hi = std::max(hi, be);
            }
        if (hi < 0) continue;
        if (hi - lo > RTFXQ_SPREAD)
            return "row " + std::to_string(r) + " spans " + std::to_string(hi - lo) +
                   " binades of scale and bias, over the 128-bit bound of " + std::to_string(RTFXQ_SPREAD);
        emin[size_t(r)] = lo;
    }
    return "";
}

// The shapes the product takes, or a refusal naming the hole.
inline std::string fx_qmv_refusal(long long k, long long out, int bits, int group, long long wcols, long long srows,
                                  long long scols) {
    if (group != 64) return "group size " + std::to_string(group) + " (the fixed-point kernel takes 64)";
    if (bits != 4 && bits != 8) return "bits " + std::to_string(bits) + " (the fixed-point kernel takes 4 or 8)";
    if (k <= 0 || k % 64 != 0) return "width " + std::to_string(k) + " is not a positive multiple of 64";
    if (k / 64 > 256) return "width " + std::to_string(k) + " has more than 256 groups";
    if (wcols * 32 != k * bits) return "packed width does not match the scales";
    if (srows != out || scols * 64 != k) return "scales do not match the matrix";
    if (out >= (1ll << 31) || k * out >= (1ll << 32)) return "matrix too large for 32-bit offsets";
    return "";
}

// The exact rows: R[(v * out + r) * 2 + {0, 1}] = (lo, hi) of row r for vector v, in units 2^(emin_r - 134 + e_v).
inline void fx_qmv_rows_cpu(const rtfx_i32* x, const rtfx_u32* w, const rtfx_u16* sc, const rtfx_u16* bi,
                            const rtfx_i32* emin, rtfx_u64* R, int m, int k, int out, int bits) {
    const int groups = k / 64, wpg = 64 * bits / 32, wpr = k * bits / 32;
    for (int v = 0; v < m; ++v)
        for (int r = 0; r < out; ++r) {
            rtfx_u128 acc = rtfx_mk(0, 0);
            for (int g = 0; g < groups; ++g) {
                const rtfx_u32* wq = w + size_t(r) * wpr + size_t(g) * wpg;
                const rtfx_i32* xg = x + size_t(v) * k + size_t(g) * 64;
                const rtfx_i64 s = bits == 8 ? rtfxq_dot8(wq, xg) : rtfxq_dot4(wq, xg);
                acc = rtfx_add(acc, rtfxq_term(s, rtfxq_xsum(xg), sc[size_t(r) * groups + g],
                                               bi[size_t(r) * groups + g], emin[r]));
            }
            R[(size_t(v) * out + r) * 2] = acc.lo;
            R[(size_t(v) * out + r) * 2 + 1] = acc.hi;
        }
}

// Requantizes each vector's exact rows onto one block fixed-point grid: ym [m, out], ye [m] (value = ym 2^ye).
// e_x [m] is each input vector's exponent.
inline void fx_requant_rows_cpu(const rtfx_u64* R, const rtfx_i32* emin, const rtfx_i32* e_x, rtfx_i32* ym,
                                rtfx_i32* ye, int m, int out) {
    for (int v = 0; v < m; ++v) {
        rtfx_i32 top = -100000;
        for (int r = 0; r < out; ++r) {
            const rtfx_u128 a = rtfx_mk(R[(size_t(v) * out + r) * 2 + 1], R[(size_t(v) * out + r) * 2]);
            top = std::max(top, rtfxq_top(a, emin[r]));
        }
        if (top == -100000) {
            for (int r = 0; r < out; ++r) ym[size_t(v) * out + r] = 0;
            ye[v] = 0;
            continue;
        }
        const rtfx_i32 grid = top - 29;  // in units of 2^(-134 + e_x)
        for (int r = 0; r < out; ++r) {
            const rtfx_u128 a = rtfx_mk(R[(size_t(v) * out + r) * 2 + 1], R[(size_t(v) * out + r) * 2]);
            const rtfx_i32 s = grid - emin[r];
            ym[size_t(v) * out + r] = rtfx_i32(s >= 0 ? rtfx_rne_sar128(a, s).lo : rtfx_shl(a, -s).lo);
        }
        ye[v] = grid - 134 + e_x[v];
    }
}

// The index of each vector's largest exact row, ties to the lowest index.
inline void fx_argmax_rows_cpu(const rtfx_u64* R, const rtfx_i32* emin, rtfx_u32* idx, int m, int out) {
    for (int v = 0; v < m; ++v) {
        rtfx_u32 best = 0;
        for (int r = 1; r < out; ++r) {
            const rtfx_u128 a = rtfx_mk(R[(size_t(v) * out + r) * 2 + 1], R[(size_t(v) * out + r) * 2]);
            const rtfx_u128 b = rtfx_mk(R[(size_t(v) * out + best) * 2 + 1], R[(size_t(v) * out + best) * 2]);
            if (rtfxq_gt(a, emin[r], b, emin[best])) best = rtfx_u32(r);
        }
        idx[v] = best;
    }
}

}  // namespace rt

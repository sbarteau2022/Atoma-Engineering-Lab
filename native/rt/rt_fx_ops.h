// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-2 (ONE_MIND.md 3.4.5.5, FX-N and FX-M).
// No source counterpart. PROPOSED.
//
// The fixed-point step's norm, gate and residual arithmetic, integer only, as shared text (C++ twin and Metal), and
// the C++ twin's vector ops built from it.
//
// Shared functions (RTFXO_SOURCE; no comment or preprocessor line inside, as in rt_fx.h):
//  rtfx_mul128_lo(a, b)   the low 128 bits of a * b (exact when the product is below 2^128).
//  rtfx_div128_rne(n, d)  n / d rounded to nearest, ties to even; n, d unsigned 128-bit, d nonzero.
//  rtfx_sigmoid62(m, e)   sigmoid(m * 2^e) as an unsigned Q0.62 integer (2^62 is 1). t = -x * log2(e) is formed as
//                         an exact 128-bit product with round(log2(e) * 2^62) = 0x5c551d94ae0bf85e, rounded to
//                         even onto Q32.32 and clamped to [-64, 64] (the clamp changes no result: beyond it the
//                         rounded value is 2^62 or 0). Then p = 2^t by rtfx_exp2, and sigmoid = 1 / (1 + p) as
//                         2^62 - round(P 2^62 / (2^-ep + P)), one division rounded to even (p = P 2^ep).
//                         Roundings: t onto Q32.32 (2^-33 absolute in t), the exp2 table and polynomial (3.5e-17
//                         relative), the division (2^-63). So |error| < 2^-34 absolute.
//  rtfx_add_round(a, ea, b, eb, y)  round((a 2^ea + b 2^eb) / 2^y) to nearest, ties to even, exactly: one rounding
//                         of the exact sum. Domain: max(ea, eb) >= y - 2, and both a 2^(ea-y) and b 2^(eb-y) below
//                         2^62 in magnitude (the residual rule below keeps both).
//
// The twin's vector ops (namespace rt, host only):
//  fx_norm         RMSNorm (mean of squares) or the L2 norm (sum of squares) of an int64 block vector, times an
//                  optional bf16 weight, onto an int32 block vector with its top bit at 29.
//  fx_swiglu       silu(g) * u of two int32 block vectors, onto one int32 block vector.
//  fx_residual_add the int64 residual plus an int32 block vector, onto an int64 block vector whose top bit is at most
//                  61 (the residual rule: the exact sum rounded once onto a grid that keeps 60 bits below the top).
//
// A bf16 with biased exponent 0 (zero or subnormal) is zero here, as in rt_fx.h's boundary conversion.
#pragma once

#include "rt_fx.h"

#include <algorithm>
#include <cstddef>
#include <vector>

// clang-format off
#define RTFXO_SOURCE(EMIT) EMIT( \
RTFX_FN rtfx_u128 rtfx_mul128_lo(rtfx_u128 a, rtfx_u128 b) { \
    rtfx_u128 p = rtfx_mul_u64(a.lo, b.lo); \
    p.hi = p.hi + a.lo * b.hi + a.hi * b.lo; \
    return p; \
} \
RTFX_FN rtfx_u128 rtfx_div128_rne(rtfx_u128 n, rtfx_u128 d) { \
    rtfx_u128 q = rtfx_div128(n, d); \
    rtfx_u128 r = rtfx_sub(n, rtfx_mul128_lo(q, d)); \
    rtfx_u128 rest = rtfx_sub(d, r); \
    if (rtfx_lt(rest, r) || (rtfx_eq(rest, r) && (q.lo & (rtfx_u64)1) != (rtfx_u64)0)) q = rtfx_add(q, rtfx_mk(0, 1)); \
    return q; \
} \
RTFX_FN rtfx_u64 rtfx_sigmoid62(rtfx_i64 m, rtfx_i32 e) { \
    rtfx_u128 prod = rtfx_mul_i64(-m, (rtfx_i64)0x5c551d94ae0bf85e); \
    rtfx_i64 lim = ((rtfx_i64)64) << 32; \
    rtfx_i64 t = 0; \
    rtfx_i32 s = 30 - e; \
    if (m == 0) t = 0; \
    else if (s < 0) t = rtfx_is_neg(prod) ? -lim : lim; \
    else { \
        rtfx_u128 q = rtfx_rne_sar128(prod, s); \
        rtfx_u128 a = rtfx_is_neg(q) ? rtfx_neg(q) : q; \
        if (a.hi != (rtfx_u64)0 || a.lo > (rtfx_u64)lim) t = rtfx_is_neg(q) ? -lim : lim; \
        else t = (rtfx_i64)q.lo; \
    } \
    rtfx_i32 ep = 0; \
    rtfx_u64 P = rtfx_exp2(t, &ep); \
    if (ep > 0) return 0; \
    rtfx_u128 den = rtfx_add(rtfx_shl(rtfx_mk(0, 1), -ep), rtfx_mk(0, P)); \
    rtfx_u128 x = rtfx_div128_rne(rtfx_shl(rtfx_mk(0, P), 62), den); \
    return (((rtfx_u64)1) << 62) - x.lo; \
} \
RTFX_FN rtfx_i64 rtfx_add_round(rtfx_i64 a, rtfx_i32 ea, rtfx_i64 b, rtfx_i32 eb, rtfx_i32 y) { \
    rtfx_i32 g = y - 3; \
    rtfx_u128 sum = rtfx_mk(0, 0); \
    bool sticky = false; \
    for (rtfx_i32 i = 0; i < 2; ++i) { \
        rtfx_i64 v = i == 0 ? a : b; \
        rtfx_i32 ev = i == 0 ? ea : eb; \
        rtfx_u128 w = rtfx_from_i64(v); \
        if (ev >= g) sum = rtfx_add(sum, rtfx_shl(w, ev - g)); \
        else { \
            rtfx_i32 k = g - ev; \
            rtfx_u128 f = k >= 128 ? (rtfx_is_neg(w) ? rtfx_from_i64(-1) : rtfx_mk(0, 0)) : rtfx_sar(w, k); \
            rtfx_u128 back = k >= 128 ? rtfx_mk(0, 0) : rtfx_shl(f, k); \
            if (k >= 128 ? v != 0 : !rtfx_eq(back, w)) sticky = true; \
            sum = rtfx_add(sum, f); \
        } \
    } \
    sum = rtfx_shl(sum, 1); \
    if (sticky) sum.lo |= (rtfx_u64)1; \
    return (rtfx_i64)rtfx_rne_sar128(sum, 4).lo; \
} \
)
// clang-format on

RTFXO_SOURCE(RTFX_EMIT_CODE)

inline const char* rtfxo_metal_header() {
    static const char* text = RTFXO_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}
inline const char* rtfxo_source_text() {
    static const char* text = RTFXO_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

namespace rt {

// The top bit of the residual's mantissas (fx_residual_add keeps every sum at or below it).
constexpr rtfx_i32 kFxResidualTop = 61;

inline rtfx_i32 fx_msb_abs64(rtfx_i64 v) {
    if (v == 0) return -1;
    const rtfx_u64 a = v < 0 ? rtfx_u64(0) - rtfx_u64(v) : rtfx_u64(v);
    return rtfx_msb64(a);
}

// RMSNorm (mean = true: x / sqrt(mean(x^2) + eps)) or the L2 norm (mean = false: x / sqrt(sum(x^2) + eps)) of one
// int64 block vector (xm[n], value xm * 2^xe), times w (bf16 bits, or null for none), onto ym[n] with its top bit at
// 29 and the exponent *ye. eps is a float32's bits (positive, finite, normal). Returns false for a non-finite input
// (xe == RTFX_BAD in the caller's convention is the caller's to check) or an eps that is not a positive normal float.
//
// The rule, every step an integer operation:
//  1. u = max(0, msb_max - 54); D = sum (round(xm_i / 2^u))^2, exact in 128 bits (n < 2^16).
//  2. S = D 2^(2(xe+u)) + c eps (c = n for the mean, 1 for L2), rounded once to 63 significant bits: N1 2^eN with
//     eN even (the exact sum is formed with a sticky bit, so this is one rounding of the exact value).
//  3. s = floor(sqrt(floor(c 2^(2k) / N1))), 2k = 127 - (msb(c) + 1) rounded down to even (c 2^(2k) < 2^128), so
//     s ~ 2^k sqrt(c / N1) has about 32 bits, and 1/sqrt(S / c) = s 2^(-k - eN/2) to within the two floors.
//  4. y_i = xm_i * s * w_i, an exact 128-bit product, onto the grid whose top bit across the vector is at 29: one
//     rounding per element, ties to even.
inline bool fx_norm(const rtfx_i64* xm, rtfx_i32 xe, int n, const rtfx_u16* w, rtfx_u32 eps_bits, bool mean,
                    rtfx_i32* ym, rtfx_i32* ye) {
    const rtfx_i32 eps_be = rtfx_i32((eps_bits >> 23) & 0xffu);
    if ((eps_bits >> 31) != 0 || eps_be == 0 || eps_be == 255 || n <= 0 || n >= (1 << 16)) return false;
    const rtfx_u64 eps_m = (rtfx_u64(1) << 23) | (eps_bits & 0x7fffffu);
    const rtfx_i32 eps_e = eps_be - 150;
    rtfx_i32 msb = -1;
    for (int i = 0; i < n; ++i) msb = std::max(msb, fx_msb_abs64(xm[i]));
    const rtfx_i32 u = std::max(0, msb - 54);
    rtfx_u128 D = rtfx_mk(0, 0);
    for (int i = 0; i < n; ++i) {
        const rtfx_i64 v = rtfx_rne_sar64(xm[i], u);
        D = rtfx_add(D, rtfx_mul_i64(v, v));
    }
    const rtfx_u64 c = mean ? rtfx_u64(n) : 1;
    // Step 2: S = D 2^ed + C 2^ec, C = c eps_m, rounded once to 63 bits by a sticky sum on a 2^-70 relative grid.
    const rtfx_u128 C = rtfx_mul_u64(c, eps_m);
    const rtfx_i32 ed = 2 * (xe + u), ec = eps_e;
    const rtfx_i32 td = D.hi == 0 && D.lo == 0 ? -1000000 : rtfx_msb128(D) + ed;
    const rtfx_i32 tc = rtfx_msb128(C) + ec;
    const rtfx_i32 top = std::max(td, tc);
    const rtfx_i32 g = top - 120;  // both terms on this grid are below 2^121; the sum below 2^122
    rtfx_u128 sum = rtfx_mk(0, 0);
    bool sticky = false;
    for (int i = 0; i < 2; ++i) {
        const rtfx_u128 v = i == 0 ? D : C;
        const rtfx_i32 ev = i == 0 ? ed : ec;
        if (v.hi == 0 && v.lo == 0) continue;
        if (ev >= g) {
            sum = rtfx_add(sum, rtfx_shl(v, ev - g));
        } else {
            const rtfx_i32 k = g - ev;
            const rtfx_u128 f = k >= 128 ? rtfx_mk(0, 0) : rtfx_shr(v, k);
            if (k >= 128 || !rtfx_eq(rtfx_shl(f, k), v)) sticky = true;
            sum = rtfx_add(sum, f);
        }
    }
    sum = rtfx_shl(sum, 1);
    if (sticky) sum.lo |= 1;
    // sum is S on the grid 2^(g-1); round it to 63 significant bits, then make the exponent even.
    const rtfx_i32 sh = rtfx_msb128(sum) - 62;
    rtfx_u128 N1 = sh > 0 ? rtfx_rne_sar128(sum, sh) : rtfx_shl(sum, -sh);
    rtfx_i32 eN = g - 1 + sh;
    if (rtfx_msb128(N1) > 62) {  // the rounding carried to 2^63
        N1 = rtfx_shr(N1, 1);
        eN += 1;
    }
    if ((eN & 1) != 0) {
        N1 = rtfx_shl(N1, 1);
        eN -= 1;
    }
    // Step 3.
    const rtfx_i32 two_k = (127 - (rtfx_msb64(c) + 1)) & ~1;
    const rtfx_u64 s = rtfx_isqrt128(rtfx_div128(rtfx_shl(rtfx_mk(0, c), two_k), N1));
    const rtfx_i32 base = xe - two_k / 2 - eN / 2;  // y_i = xm_i * s * w_i * 2^(base + we_i)
    // Step 4: P_i = |xm_i| * s * |w sig_i| (at most 63 + 34 + 8 bits), exponent base + we_i.
    rtfx_i32 ytop = -1000000;
    std::vector<rtfx_u128> P(static_cast<size_t>(n));
    std::vector<rtfx_i32> pe(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        rtfx_i64 wsig = 1;
        rtfx_i32 we = 0;
        if (w != nullptr) {
            const rtfx_i32 be = rtfx_i32((w[i] >> 7) & 0xffu);
            if (be == 255) return false;
            wsig = be == 0 ? 0 : rtfx_i64(128u | (w[i] & 0x7fu));
            if ((w[i] & 0x8000u) != 0) wsig = -wsig;
            we = be - 134;
        }
        const rtfx_u128 a = rtfx_mul_i64(xm[i], rtfx_i64(s >> 1));  // s < 2^64; s >> 1 and the low bit below
        rtfx_u128 p = rtfx_add(rtfx_shl(a, 1), (s & 1) != 0 ? rtfx_from_i64(xm[i]) : rtfx_mk(0, 0));
        p = rtfx_mul128_lo(p, rtfx_from_i64(wsig));
        P[size_t(i)] = p;
        pe[size_t(i)] = base + we;
        const rtfx_u128 mag = rtfx_is_neg(p) ? rtfx_neg(p) : p;
        if (mag.hi != 0 || mag.lo != 0) ytop = std::max(ytop, rtfx_msb128(mag) + base + we);
    }
    if (ytop == -1000000) {
        std::fill(ym, ym + n, 0);
        *ye = 0;
        return true;
    }
    const rtfx_i32 grid = ytop - 29;
    for (int i = 0; i < n; ++i) {
        const rtfx_i32 sft = grid - pe[size_t(i)];
        ym[i] = rtfx_i32(sft >= 0 ? rtfx_rne_sar128(P[size_t(i)], sft).lo : rtfx_shl(P[size_t(i)], -sft).lo);
    }
    *ye = grid;
    return true;
}

// silu(g) * u = g * sigmoid(g) * u for int32 block vectors (gm 2^ge, um 2^ue), onto ym with its top bit at 29.
// Per element: sigmoid62 (|error| < 2^-34), then the exact 128-bit product gm * um * sigmoid62, then one rounding.
inline void fx_swiglu(const rtfx_i32* gm, rtfx_i32 ge, const rtfx_i32* um, rtfx_i32 ue, int n, rtfx_i32* ym,
                      rtfx_i32* ye) {
    std::vector<rtfx_u128> P(static_cast<size_t>(n));
    rtfx_i32 msb = -1;
    for (int i = 0; i < n; ++i) {
        const rtfx_u64 sg = rtfx_sigmoid62(gm[i], ge);
        const rtfx_i64 gu = rtfx_i64(gm[i]) * rtfx_i64(um[i]);  // below 2^62
        const rtfx_u128 a = rtfx_mul_i64(gu, rtfx_i64(sg));    // sg <= 2^62
        P[size_t(i)] = a;
        const rtfx_u128 mag = rtfx_is_neg(a) ? rtfx_neg(a) : a;
        msb = std::max(msb, rtfx_msb128(mag));
    }
    if (msb < 0) {
        std::fill(ym, ym + n, 0);
        *ye = 0;
        return;
    }
    const rtfx_i32 sft = msb - 29;
    for (int i = 0; i < n; ++i)
        ym[i] = rtfx_i32(sft >= 0 ? rtfx_rne_sar128(P[size_t(i)], sft).lo : rtfx_shl(P[size_t(i)], -sft).lo);
    *ye = ge + ue - 62 + sft;
}

// The residual add: om 2^oe = rm 2^re + dm 2^de, rounded once onto the grid y = max(min(re, de), T - 59), T the top
// absolute bit of either operand across the vector. Requires the residual's mantissas to have their top bit at most
// 61 (kFxResidualTop) and the delta's at most 30 (an int32 block). Then y <= max(re, de) + 2 (rtfx_add_round's
// domain), each operand on the grid is below 2^61, and the rounded sum is at most 2^61: the rule is stable.
inline void fx_residual_add(const rtfx_i64* rm, rtfx_i32 re, const rtfx_i32* dm, rtfx_i32 de, int n, rtfx_i64* om,
                            rtfx_i32* oe) {
    rtfx_i32 T = -1000000;
    for (int i = 0; i < n; ++i) {
        const rtfx_i32 a = fx_msb_abs64(rm[i]), b = fx_msb_abs64(dm[i]);
        if (a >= 0) T = std::max(T, a + re);
        if (b >= 0) T = std::max(T, b + de);
    }
    if (T == -1000000) {
        std::fill(om, om + n, 0);
        *oe = std::min(re, de);
        return;
    }
    const rtfx_i32 y = std::max(std::min(re, de), T - 59);
    for (int i = 0; i < n; ++i) om[i] = rtfx_add_round(rm[i], re, dm[i], de, y);
    *oe = y;
}

}  // namespace rt

// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-4 (ONE_MIND.md 3.4.5.5, FX-G and the FX
// state). No source counterpart. The float layer it replaces is gated_delta in rt_mlx_model_executor.cpp (mlx-lm
// 0.32.2 qwen3_next.py GatedDeltaNet and gated_delta.py: conv1d, SiLU, normalize_qk, compute_g, the recurrence of
// _gated_delta_step_ops and Qwen3NextRMSNormGated). PROPOSED.
//
// The Gated DeltaNet layer of the fixed-point step, integer only: the C++ twin (the oracle a Metal kernel must equal
// bit for bit) and the scalar functions it is built from, as shared text (C++ and Metal, as rt_fx.h and rt_fx_ops.h).
// Model-agnostic: key heads Hk, value heads Hv (a multiple of Hk; value head h reads key head h / (Hv / Hk), as
// mx.repeat does), key dim Dk, value dim Dv and conv width K are parameters.
//
// The float layer, per token (x the layer input; qkv, z, a, b its four projections, FX-Q outputs):
//   window = the last K-1 qkv rows and this one; c = silu(conv1d(window)) over cd = 2 Hk Dk + Hv Dv channels;
//   q, k, v = split(c); q = l2norm(q) / sqrt(Dk); k = l2norm(k); beta = sigmoid(b);
//   g = exp(-exp(A_log) softplus(a + dt_bias)); per value head: S = g S; d = beta (v - S k); S = S + d k^T;
//   o = S q; y = silu(z) * rmsnorm(o, w, rms_eps). (q's readout scale Dk^-1/2 and the L2 eps added to sum(x^2) are
//   mlx-lm's normalize_qk; the library writes them as rms_norm with eps l2_eps / Dk and bf16 scales, which this
//   twin does not copy: the ground truth is float64 of the formula, ONE_MIND.md PR-FX-1.)
//
// Shared functions (RTFXG_SOURCE; no comment or preprocessor line inside):
//  rtfx_f32_sig(b), rtfx_f32_exp(b)   a float32's bits as sig * 2^exp, sig a signed 24-bit integer; zero and
//                                     subnormals read as zero (the pinned contract). Non-finite: the caller refuses.
//  rtfx_bf16_sig(b), rtfx_bf16_exp(b) the same for a bfloat16 (sig 8 bits).
//  rtfx_top128(v, e)                  msb(|v|) + e for a signed 128-bit v, RTFXG_NONE (-1000000) for zero.
//  rtfx_add2_round(a, ea, b, eb, y)   round((a 2^ea + b 2^eb) / 2^y), ties to even, for signed 128-bit a, b with
//                                     |a|, |b| < 2^125. The term with the higher top is placed exactly on the grid
//                                     W = top - 124; the other, if it lies below W, enters floored with a sticky
//                                     bit, so the result is one rounding of the exact sum (at most one term is
//                                     truncated and y > W). Domain: y >= max(top) - 120, so the result is below
//                                     2^121.
//  rtfx_log2e_q32(m, e, lim, clamped) m 2^e log2(e) onto Q32.32 (one rounding, ties to even, of the exact 128-bit
//                                     product with round(log2 e 2^62)), clamped to [-lim, lim]; *clamped = 1 if
//                                     the clamp acted. The first half of rtfx_sigmoid62 (FX-2), as a function.
//                                     lim <= 2^62; |m 2^e log2 e| >= 2^31 is clamped before any shift.
//  rtfx_exp_fx(m, e, out_e)           e^(m 2^e) = 2^w, w as above with |w| <= 2^20 (clamped beyond, flagged by
//                                     out_e = RTFXG_CLAMPED): returns M in [2^62, 2^63), value M 2^(*out_e).
//                                     The load-time A = exp(A_log).
//  rtfx_log2_1p(P, ep)                log2(1 + p), p = P 2^ep in [0, 1] (P < 2^63, ep <= -62), as Q0.44: 1 + p
//                                     rounded to even onto Q1.62, then 45 bits by repeated squaring (each square
//                                     rounded to even to 62 fraction bits, each halving a floor), the 45th bit
//                                     rounding the 44th (half up). |error| < 2^-44 (measured, test_fx_gdn).
//  rtfx_gdn_decay(am, ae, ds, de, MA, eA, out_e)
//                                     g = exp(-A softplus(a + dt)) = 2^(-A log2(1 + 2^w)), w = (a + dt) log2(e):
//                                       w = rtfx_add2_round of the two exact products (a 2^ae, dt 2^de times
//                                           round(log2 e 2^62)) onto Q32.32, |w| clamped to 2^17 (when the larger
//                                           product's top is above 2^88 the sum is first rounded at 2^(top-60),
//                                           and a sum that rounds to 0 there is 0);
//                                       L = max(w, 0) + log2(1 + 2^-|w|), Q.44 (2^-|w| by rtfx_exp2);
//                                       t = -A L, the exact product MA L rounded to even onto Q32.32, clamped to
//                                           -2^24 (g < 2^-16777216; the clamp is part of the definition);
//                                       g = 2^t by rtfx_exp2: returns G in [2^62, 2^63), value G 2^(*out_e).
//                                     A = MA 2^eA is the load-time constant of rtfx_exp_fx. g is computed at 32
//                                     fraction bits of t (ONE_MIND.md FX-G), so |g / g_exact - 1| is below
//                                     (|ln g| + A + 1) 2^-33, the rounding of A included (asserted in test_fx_gdn).
//  The per-element steps of the twin below, shared so that the Metal bodies (rt_fx_gdn_kernels.h) call them rather
//  than restate them (added for FX-4's kernels; the twin's bits and gdn_cases digest are unchanged):
//  rtfx_gdn_tap(w, xm)                the exact conv tap product bf16 w times int32 xm (exponent bf16_exp(w) + xe).
//  rtfx_acc_sticky(sum, v, ev, W, s)  adds v 2^ev onto the grid 2^W: exactly when ev >= W, else floored with *s = 1
//                                     when bits were dropped (the conv sum of step 1).
//  rtfx_gdn_c62(sum, sticky, W, e)    the conv sum (grid W, sticky) rounded to even to 62 bits: C 2^(*e).
//  rtfx_gdn_d(r, rke, v, ve, G, ge, y) d = v - G r of step 5 (r = sum S k exact at 2^rke): r to 61 bits, then
//                                     rtfx_add2_round onto *y = T - 59 (0, and *y = 0, when both are zero).
//  rtfx_gdn_word_top(s, G, e1, k, d, e2), rtfx_gdn_word(s, G, e1, k, d, e2, y)
//                                     a state word's top bit over its two terms, and the word G s + k d rounded once
//                                     onto 2^y (step 5).
//
// The twin (namespace rt, host only), per token and sequence, fx_gdn_step:
//  1. conv: per channel the K products bf16 w[c][j] * qkv_j[c] (8 x 30 bits) at exponents ew + e_row, summed
//     exactly in 128 bits on the grid 2^(top - 118), K <= 64 (exact unless the terms span more than 81 binades: a
//     term below the grid enters floored with a sticky bit), then rounded to even to 62 bits (exact when the sum
//     has at most 62 significant bits, the usual case). SiLU: C * sigmoid62(C), an exact 124-bit product.
//  2. q, k and v as per-head int64 blocks (top bit 61): one rounding of every element onto its head's grid.
//  3. q, k: fx_norm (FX-2) as the L2 norm with l2_eps, onto int32 blocks (top 29). q times
//     rq = floor(sqrt(floor(2^124 / Dk))) (Dk^-1/2 at 62 bits, rtfx_rsqrt): the exact product rounded once onto
//     the head's int32 grid.
//  4. beta = rtfx_sigmoid62(b); g = rtfx_gdn_decay(a, dt_bias, A).
//  5. per value head (S_ij = S[h][i][j] 2^eS, i < Dv, j < Dk, int64):
//       r_i = sum_j S_ij k_j exact in 128 bits, rounded to even to 61 bits on its own exponent;
//       d_i = v_i - G r_i, rtfx_add2_round onto the grid 59 bits below the larger operand's top (61-bit d);
//       delta_i = d_i beta (exact 123-bit product) rounded once onto the head's int32 grid (top 29);
//       S'_ij = G S_ij + k_j delta_i: rtfx_add2_round of the exact 124-bit product G S_ij and the exact 62-bit
//       product k_j delta_i, onto the head's grid y = T - 59, T the top bit of either term over the whole head.
//       That is the one rounding of each state word per step. The state top-bit rule (kFxStateTop): every
//       |S'_ij| <= 2^61, since each term is below 2^60 on the grid y, so the input bound |S| <= 2^61 that keeps
//       G S below 2^124 holds again.
//       o_i = sum_j S'_ij q_j exact in 128 bits, rounded once onto the head's int64 grid (top 61).
//  6. output: fx_norm (FX-2, RMS, weight w, rms_eps) per head onto int32 (top 29); then per element the exact
//     product z silu-sigmoid62(z) n (rtfx_swiglu_elem) rounded once onto one int32 grid over all Hv Dv outputs.
//
// Where rounding happens, all ties to even unless said: (a) the conv sum to 62 bits; (b) sigmoid62's t and
// division, inside SiLU, beta and the gate; (c) the conv outputs onto the head int64 grids; (d) fx_norm's
// sum-of-squares input (55 bits), its 63-bit S and its element rounding (q, k, o); (e) q times rq onto int32;
// (f) the decay: w, 1 + p, each log2 square (and halving floor), the 45th-bit round, t, and exp2's table and
// polynomial (and exp2 inside A at load); (g) r to 61 bits; (h) d; (i) delta onto int32; (j) the state word;
// (k) o onto int64; (l) the gated output onto int32.
//
// BAD: an input vector with exponent RTFX_BAD (non-finite upstream, rt_fx_qmv_mlx.h) poisons what the float layer's
// NaN would: qkv (in the conv window), a or b, or a BAD state, gives a BAD state (every head's exponent RTFX_BAD,
// words zero) and a BAD output, and the state stays BAD; z BAD gives a BAD output only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rt_fx_ops.h"

#ifndef RTFX_BAD
#define RTFX_BAD (-2147483647 - 1)
#endif

// clang-format off
#define RTFXG_SOURCE(EMIT) EMIT( \
RTFX_FN rtfx_i64 rtfx_f32_sig(rtfx_u32 b) { \
    rtfx_i32 be = (rtfx_i32)((b >> 23) & 0xffu); \
    if (be == 0) return 0; \
    rtfx_i64 m = (rtfx_i64)((b & 0x7fffffu) | 0x800000u); \
    return (b >> 31) != 0u ? -m : m; \
} \
RTFX_FN rtfx_i32 rtfx_f32_exp(rtfx_u32 b) { return (rtfx_i32)((b >> 23) & 0xffu) - 150; } \
RTFX_FN rtfx_i64 rtfx_bf16_sig(rtfx_u16 b) { \
    rtfx_i32 be = (rtfx_i32)((b >> 7) & 0xffu); \
    if (be == 0) return 0; \
    rtfx_i64 m = (rtfx_i64)(128u | (b & 0x7fu)); \
    return (b & 0x8000u) != 0u ? -m : m; \
} \
RTFX_FN rtfx_i32 rtfx_bf16_exp(rtfx_u16 b) { return (rtfx_i32)((b >> 7) & 0xffu) - 134; } \
RTFX_FN rtfx_i32 rtfx_top128(rtfx_u128 v, rtfx_i32 e) { \
    rtfx_u128 a = rtfx_is_neg(v) ? rtfx_neg(v) : v; \
    rtfx_i32 b = rtfx_msb128(a); \
    return b < 0 ? -1000000 : b + e; \
} \
RTFX_FN rtfx_u128 rtfx_add2_round(rtfx_u128 a, rtfx_i32 ea, rtfx_u128 b, rtfx_i32 eb, rtfx_i32 y) { \
    rtfx_i32 ta = rtfx_top128(a, ea); \
    rtfx_i32 tb = rtfx_top128(b, eb); \
    if (ta == -1000000 && tb == -1000000) return rtfx_mk(0, 0); \
    rtfx_i32 W = (ta > tb ? ta : tb) - 124; \
    rtfx_u128 sum = rtfx_mk(0, 0); \
    bool sticky = false; \
    for (rtfx_i32 i = 0; i < 2; ++i) { \
        rtfx_u128 v = i == 0 ? a : b; \
        rtfx_i32 ev = i == 0 ? ea : eb; \
        if (v.hi == (rtfx_u64)0 && v.lo == (rtfx_u64)0) continue; \
        if (ev >= W) sum = rtfx_add(sum, rtfx_shl(v, ev - W)); \
        else { \
            rtfx_i32 k = W - ev; \
            rtfx_u128 f = k >= 128 ? (rtfx_is_neg(v) ? rtfx_from_i64(-1) : rtfx_mk(0, 0)) : rtfx_sar(v, k); \
            if (k >= 128 || !rtfx_eq(rtfx_shl(f, k), v)) sticky = true; \
            sum = rtfx_add(sum, f); \
        } \
    } \
    sum = rtfx_shl(sum, 1); \
    if (sticky) sum.lo |= (rtfx_u64)1; \
    return rtfx_rne_sar128(sum, y - W + 1); \
} \
RTFX_FN rtfx_i64 rtfx_log2e_q32(rtfx_i64 m, rtfx_i32 e, rtfx_i64 lim, thread_or_host_i32 clamped) { \
    *clamped = 0; \
    if (m == 0) return 0; \
    rtfx_u128 prod = rtfx_mul_i64(m, (rtfx_i64)0x5c551d94ae0bf85e); \
    rtfx_i32 s = 30 - e; \
    rtfx_i32 top = rtfx_top128(prod, e - 62); \
    if (top >= 31) { *clamped = 1; return rtfx_is_neg(prod) ? -lim : lim; } \
    rtfx_u128 q = s >= 0 ? rtfx_rne_sar128(prod, s) : rtfx_shl(prod, -s); \
    rtfx_u128 a = rtfx_is_neg(q) ? rtfx_neg(q) : q; \
    if (a.hi != (rtfx_u64)0 || a.lo > (rtfx_u64)lim) { *clamped = 1; return rtfx_is_neg(q) ? -lim : lim; } \
    return (rtfx_i64)q.lo; \
} \
RTFX_FN rtfx_u64 rtfx_exp_fx(rtfx_i64 m, rtfx_i32 e, thread_or_host_i32 out_e) { \
    rtfx_i32 clamped = 0; \
    rtfx_i64 w = rtfx_log2e_q32(m, e, ((rtfx_i64)1) << 52, &clamped); \
    rtfx_u64 M = rtfx_exp2(w, out_e); \
    if (clamped != 0) *out_e = -1000001; \
    return M; \
} \
RTFX_FN rtfx_u64 rtfx_log2_1p(rtfx_u64 P, rtfx_i32 ep) { \
    rtfx_i32 s = -62 - ep; \
    rtfx_u64 Y = (((rtfx_u64)1) << 62) + (rtfx_u64)(s >= 64 ? (rtfx_i64)0 : rtfx_rne_sar64((rtfx_i64)P, s)); \
    if (Y >= (((rtfx_u64)1) << 63)) return ((rtfx_u64)1) << 44; \
    rtfx_u64 l = 0; \
    for (rtfx_i32 i = 0; i < 45; ++i) { \
        Y = rtfx_rne_sar128(rtfx_mul_u64(Y, Y), 62).lo; \
        rtfx_u64 bit = 0; \
        if (Y >= (((rtfx_u64)1) << 63)) { bit = 1; Y = Y >> 1; } \
        l = (l << 1) | bit; \
    } \
    return (l + (rtfx_u64)1) >> 1; \
} \
RTFX_FN rtfx_u64 rtfx_gdn_decay(rtfx_i64 am, rtfx_i32 ae, rtfx_i64 ds, rtfx_i32 de, rtfx_u64 MA, rtfx_i32 eA, \
                                thread_or_host_i32 out_e) { \
    rtfx_u128 wa = rtfx_mul_i64(am, (rtfx_i64)0x5c551d94ae0bf85e); \
    rtfx_u128 wd = rtfx_mul_i64(ds, (rtfx_i64)0x5c551d94ae0bf85e); \
    rtfx_i32 ta = rtfx_top128(wa, ae - 62); \
    rtfx_i32 td = rtfx_top128(wd, de - 62); \
    rtfx_i32 t = ta > td ? ta : td; \
    rtfx_i64 lim = ((rtfx_i64)1) << 49; \
    rtfx_i64 w = 0; \
    if (t == -1000000) w = 0; \
    else if (t <= 88) { \
        rtfx_u128 R = rtfx_add2_round(wa, ae - 62, wd, de - 62, -32); \
        rtfx_u128 a = rtfx_is_neg(R) ? rtfx_neg(R) : R; \
        if (a.hi != (rtfx_u64)0 || a.lo > (rtfx_u64)lim) w = rtfx_is_neg(R) ? -lim : lim; \
        else w = (rtfx_i64)R.lo; \
    } else { \
        rtfx_u128 R = rtfx_add2_round(wa, ae - 62, wd, de - 62, t - 60); \
        if (R.hi == (rtfx_u64)0 && R.lo == (rtfx_u64)0) w = 0; \
        else w = rtfx_is_neg(R) ? -lim : lim; \
    } \
    rtfx_i32 ep = 0; \
    rtfx_u64 P = rtfx_exp2(w > 0 ? -w : w, &ep); \
    rtfx_u64 L = (w > 0 ? ((rtfx_u64)w) << 12 : (rtfx_u64)0) + rtfx_log2_1p(P, ep); \
    rtfx_u128 prod = rtfx_mul_u64(MA, L); \
    rtfx_u64 tl = ((rtfx_u64)1) << 56; \
    rtfx_u64 q = 0; \
    rtfx_i32 top = rtfx_top128(prod, eA - 44); \
    if (top == -1000000) q = 0; \
    else if (top >= 24) q = tl; \
    else { \
        rtfx_i32 s = 12 - eA; \
        rtfx_u128 qq = s >= 0 ? rtfx_rne_sar128(prod, s) : rtfx_shl(prod, -s); \
        q = (qq.hi != (rtfx_u64)0 || qq.lo > tl) ? tl : qq.lo; \
    } \
    return rtfx_exp2(-(rtfx_i64)q, out_e); \
} \
RTFX_FN rtfx_u128 rtfx_gdn_tap(rtfx_u16 w, rtfx_i32 xm) { return rtfx_from_i64(rtfx_bf16_sig(w) * (rtfx_i64)xm); } \
RTFX_FN rtfx_u128 rtfx_acc_sticky(rtfx_u128 sum, rtfx_u128 v, rtfx_i32 ev, rtfx_i32 W, thread_or_host_i32 sticky) { \
    if (v.hi == (rtfx_u64)0 && v.lo == (rtfx_u64)0) return sum; \
    if (ev >= W) return rtfx_add(sum, rtfx_shl(v, ev - W)); \
    rtfx_i32 k = W - ev; \
    rtfx_u128 f = k >= 128 ? (rtfx_is_neg(v) ? rtfx_from_i64(-1) : rtfx_mk(0, 0)) : rtfx_sar(v, k); \
    if (k >= 128 || !rtfx_eq(rtfx_shl(f, k), v)) *sticky = 1; \
    return rtfx_add(sum, f); \
} \
RTFX_FN rtfx_i64 rtfx_gdn_c62(rtfx_u128 sum, rtfx_i32 sticky, rtfx_i32 W, thread_or_host_i32 out_e) { \
    rtfx_i32 sh = rtfx_msb128(rtfx_abs128(sum)) - 61; \
    *out_e = W; \
    if (sh <= 0) return (rtfx_i64)sum.lo; \
    rtfx_u128 s2 = rtfx_shl(sum, 1); \
    if (sticky != 0) s2.lo |= (rtfx_u64)1; \
    *out_e = W + sh; \
    return (rtfx_i64)rtfx_rne_sar128(s2, sh + 1).lo; \
} \
RTFX_FN rtfx_i64 rtfx_gdn_d(rtfx_u128 r, rtfx_i32 rke, rtfx_i64 v, rtfx_i32 ve, rtfx_u64 G, rtfx_i32 ge, \
                            thread_or_host_i32 out_y) { \
    rtfx_i32 sh = rtfx_msb128(rtfx_abs128(r)) - 60; \
    if (sh < 0) sh = 0; \
    rtfx_i64 r1 = (rtfx_i64)rtfx_rne_sar128(r, sh).lo; \
    rtfx_i32 eg = rke + sh + ge; \
    rtfx_u128 gr = rtfx_neg(rtfx_mul_i64(r1, (rtfx_i64)G)); \
    rtfx_u128 vv = rtfx_from_i64(v); \
    rtfx_i32 ta = rtfx_top128(vv, ve); \
    rtfx_i32 tb = rtfx_top128(gr, eg); \
    rtfx_i32 T = ta > tb ? ta : tb; \
    *out_y = 0; \
    if (T == -1000000) return 0; \
    *out_y = T - 59; \
    return (rtfx_i64)rtfx_add2_round(vv, ve, gr, eg, T - 59).lo; \
} \
RTFX_FN rtfx_i32 rtfx_gdn_word_top(rtfx_i64 s, rtfx_u64 G, rtfx_i32 e1, rtfx_i32 kj, rtfx_i64 di, rtfx_i32 e2) { \
    rtfx_i32 ta = rtfx_top128(rtfx_mul_i64(s, (rtfx_i64)G), e1); \
    rtfx_i32 tb = rtfx_top128(rtfx_from_i64((rtfx_i64)kj * di), e2); \
    return ta > tb ? ta : tb; \
} \
RTFX_FN rtfx_i64 rtfx_gdn_word(rtfx_i64 s, rtfx_u64 G, rtfx_i32 e1, rtfx_i32 kj, rtfx_i64 di, rtfx_i32 e2, rtfx_i32 y) { \
    return (rtfx_i64)rtfx_add2_round(rtfx_mul_i64(s, (rtfx_i64)G), e1, rtfx_from_i64((rtfx_i64)kj * di), e2, y).lo; \
} \
)
// clang-format on

#define thread_or_host_i32 rtfx_i32*
RTFXG_SOURCE(RTFX_EMIT_CODE)
#undef thread_or_host_i32

// The functions as Metal text, after rtfx_metal_header() and rtfxo_metal_header() (which defines
// thread_or_host_i32 as a thread pointer). Ends in a newline, so the next header's first line starts a line.
inline const char* rtfxg_metal_header() {
    static const char* text = RTFXG_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}
inline const char* rtfxg_source_text() {
    static const char* text = RTFXG_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

namespace rt {

// The state top-bit rule: every state word's magnitude is at most 2^61 after every step (see 5. above).
constexpr rtfx_i32 kFxStateTop = 61;
// The sentinel of rtfx_top128 for zero, and the out_e of rtfx_exp_fx when its argument was clamped.
constexpr rtfx_i32 kFxgNone = -1000000;
constexpr rtfx_i32 kFxgClamped = -1000001;

// A layer as the checkpoint gives it. Weights are borrowed for fx_gdn_load, which copies what it keeps.
struct FxGdnSpec {
    int key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0, conv_kernel = 0;
    const rtfx_u16* conv_w = nullptr;   // bf16 [cd][K], tap K-1 multiplies this token (mx::conv1d's cross-correlation)
    const rtfx_u16* norm_w = nullptr;   // bf16 [Dv], the gated norm's weight as applied (offsets already folded)
    const rtfx_u32* A_log = nullptr;    // float32 bits [Hv]
    const rtfx_u32* dt_bias = nullptr;  // float32 bits [Hv]
    rtfx_u32 l2_eps = 0, rms_eps = 0;   // float32 bits: q/k L2 eps (added to sum x^2), the gated RMSNorm's eps
};

// The frozen layer: dims, copied weights and the load-time integers.
struct FxGdnLayer {
    int Hk = 0, Hv = 0, Dk = 0, Dv = 0, K = 0, cd = 0;
    std::vector<rtfx_u16> conv_w, norm_w;
    std::vector<rtfx_u64> A_m;  // exp(A_log) = A_m 2^A_e, A_m in [2^62, 2^63)
    std::vector<rtfx_i32> A_e;
    std::vector<rtfx_i64> dt_sig;  // dt_bias = dt_sig 2^dt_e exactly
    std::vector<rtfx_i32> dt_e;
    rtfx_u64 rq = 0;  // Dk^-1/2 = rq 2^-62, floor(sqrt(floor(2^124 / Dk)))
    rtfx_u32 l2_eps = 0, rms_eps = 0;
};

// One sequence's FX state of one layer: the conv history (K-1 int32 rows of cd with one exponent each, oldest
// first) and the recurrent state (Hv heads of Dv x Dk int64 words, one exponent per head).
struct FxGdnState {
    std::vector<rtfx_i32> conv_m, conv_e;
    std::vector<rtfx_i64> S;
    std::vector<rtfx_i32> S_e;
};

namespace fxg {
inline bool bf16_finite(rtfx_u16 b) { return ((b >> 7) & 0xffu) != 0xffu; }
inline bool f32_finite(rtfx_u32 b) { return ((b >> 23) & 0xffu) != 0xffu; }
// Rounds the signed 128-bit values p[i] 2^pe[i] onto one grid whose top bit across them is at `top` (29 for an
// int32 block, 61 for an int64 block): one rounding per element, ties to even. All zero: zeros at exponent 0.
inline rtfx_i32 round_block(const rtfx_u128* p, const rtfx_i32* pe, int n, rtfx_i32 top, rtfx_i64* out) {
    rtfx_i32 T = kFxgNone;
    for (int i = 0; i < n; ++i) T = std::max(T, rtfx_top128(p[i], pe[i]));
    if (T == kFxgNone) {
        std::fill(out, out + n, 0);
        return 0;
    }
    const rtfx_i32 grid = T - top;
    for (int i = 0; i < n; ++i) out[i] = rtfx_round_onto(p[i], grid - pe[i]);
    return grid;
}
}  // namespace fxg

// Loads a layer: checks the dims and weights and freezes exp(A_log), dt_bias and Dk^-1/2 as integers. Returns
// nullptr, or the name of the refusal.
inline const char* fx_gdn_load(const FxGdnSpec& s, FxGdnLayer& L) {
    if (s.key_heads <= 0 || s.value_heads <= 0 || s.key_dim <= 0 || s.value_dim <= 0)
        return "fx_gdn_load: a head count or head dim is not positive";
    if (s.value_heads % s.key_heads != 0) return "fx_gdn_load: value_heads is not a multiple of key_heads";
    if (s.key_dim >= (1 << 16) || s.value_dim >= (1 << 16)) return "fx_gdn_load: a head dim is 2^16 or more";
    if (s.conv_kernel < 2) return "fx_gdn_load: conv_kernel is below 2";
    if (s.conv_kernel > 64) return "fx_gdn_load: conv_kernel is above 64";
    if (s.conv_w == nullptr || s.norm_w == nullptr || s.A_log == nullptr || s.dt_bias == nullptr)
        return "fx_gdn_load: a weight is missing";
    if (!fx_eps_ok(s.l2_eps)) return "fx_gdn_load: l2_eps is not a positive normal float32";
    if (!fx_eps_ok(s.rms_eps)) return "fx_gdn_load: rms_eps is not a positive normal float32";
    const int cd = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    for (size_t i = 0; i < size_t(cd) * size_t(s.conv_kernel); ++i)
        if (!fxg::bf16_finite(s.conv_w[i])) return "fx_gdn_load: a conv1d weight is not finite";
    for (int i = 0; i < s.value_dim; ++i)
        if (!fxg::bf16_finite(s.norm_w[i])) return "fx_gdn_load: a gated norm weight is not finite";
    FxGdnLayer out;
    out.Hk = s.key_heads;
    out.Hv = s.value_heads;
    out.Dk = s.key_dim;
    out.Dv = s.value_dim;
    out.K = s.conv_kernel;
    out.cd = cd;
    out.conv_w.assign(s.conv_w, s.conv_w + size_t(cd) * size_t(s.conv_kernel));
    out.norm_w.assign(s.norm_w, s.norm_w + s.value_dim);
    for (int h = 0; h < s.value_heads; ++h) {
        if (!fxg::f32_finite(s.A_log[h])) return "fx_gdn_load: an A_log is not finite";
        if (!fxg::f32_finite(s.dt_bias[h])) return "fx_gdn_load: a dt_bias is not finite";
        rtfx_i32 e = 0;
        const rtfx_u64 M = rtfx_exp_fx(rtfx_f32_sig(s.A_log[h]), rtfx_f32_exp(s.A_log[h]), &e);
        if (e == kFxgClamped) return "fx_gdn_load: an A_log is outside |A_log log2(e)| < 2^20";
        out.A_m.push_back(M);
        out.A_e.push_back(e);
        out.dt_sig.push_back(rtfx_f32_sig(s.dt_bias[h]));
        out.dt_e.push_back(rtfx_f32_exp(s.dt_bias[h]));
    }
    out.rq = rtfx_rsqrt(rtfx_mk(0, rtfx_u64(s.key_dim)), 62);
    out.l2_eps = s.l2_eps;
    out.rms_eps = s.rms_eps;
    L = std::move(out);
    return nullptr;
}

// A fresh state: zero conv history and zero recurrent state (the float layer's initial cache).
inline void fx_gdn_state_init(const FxGdnLayer& L, FxGdnState& st) {
    st.conv_m.assign(size_t(L.K - 1) * size_t(L.cd), 0);
    st.conv_e.assign(size_t(L.K - 1), 0);
    st.S.assign(size_t(L.Hv) * size_t(L.Dv) * size_t(L.Dk), 0);
    st.S_e.assign(size_t(L.Hv), 0);
}

inline bool fx_gdn_state_fits(const FxGdnLayer& L, const FxGdnState& st) {
    return st.conv_m.size() == size_t(L.K - 1) * size_t(L.cd) && st.conv_e.size() == size_t(L.K - 1) &&
           st.S.size() == size_t(L.Hv) * size_t(L.Dv) * size_t(L.Dk) && st.S_e.size() == size_t(L.Hv);
}

// 1-2. The conv over the window (the state's K-1 rows, then qkv), SiLU, and the per-head int64 blocks: q [Hk Dk]
// with qe [Hk], k [Hk Dk] with ke [Hk], v [Hv Dv] with ve [Hv]. The window must hold no BAD row (fx_gdn_step checks).
inline void fx_gdn_conv(const FxGdnLayer& L, const FxGdnState& st, const rtfx_i32* qkv_m, rtfx_i32 qkv_e, rtfx_i64* q,
                        rtfx_i32* qe, rtfx_i64* k, rtfx_i32* ke, rtfx_i64* v, rtfx_i32* ve) {
    const int K = L.K, cd = L.cd;
    std::vector<rtfx_u128> P(static_cast<size_t>(cd));
    std::vector<rtfx_i32> Pe(static_cast<size_t>(cd));
    std::vector<rtfx_u128> term(static_cast<size_t>(K));
    std::vector<rtfx_i32> te(static_cast<size_t>(K));
    for (int c = 0; c < cd; ++c) {
        rtfx_i32 T = kFxgNone;
        for (int j = 0; j < K; ++j) {
            const rtfx_i32 xm = j < K - 1 ? st.conv_m[size_t(j) * size_t(cd) + size_t(c)] : qkv_m[c];
            const rtfx_i32 xe = j < K - 1 ? st.conv_e[size_t(j)] : qkv_e;
            const rtfx_u16 w = L.conv_w[size_t(c) * size_t(K) + size_t(j)];
            term[size_t(j)] = rtfx_gdn_tap(w, xm);
            te[size_t(j)] = rtfx_bf16_exp(w) + xe;
            T = std::max(T, rtfx_top128(term[size_t(j)], te[size_t(j)]));
        }
        if (T == kFxgNone) {
            P[size_t(c)] = rtfx_mk(0, 0);
            Pe[size_t(c)] = 0;
            continue;
        }
        const rtfx_i32 W = T - 118;  // K <= 64 terms below 2^119 each: the sum and its doubling fit 127 bits
        rtfx_u128 sum = rtfx_mk(0, 0);
        rtfx_i32 sticky = 0;
        for (int j = 0; j < K; ++j) sum = rtfx_acc_sticky(sum, term[size_t(j)], te[size_t(j)], W, &sticky);
        // C = the sum to 62 bits: with the sticky bit below the grid when a term was truncated and the sum is
        // rounded; a sum that needs no rounding is the floored sum (the truncated part is below K 2^(T - 118)).
        rtfx_i32 Ce = W;
        const rtfx_i64 C = rtfx_gdn_c62(sum, sticky, W, &Ce);
        P[size_t(c)] = rtfx_mul_i64(C, rtfx_i64(rtfx_sigmoid62(C, Ce)));
        Pe[size_t(c)] = Ce - 62;
    }
    const int kd = L.Hk * L.Dk;
    for (int h = 0; h < L.Hk; ++h) {
        const size_t o = size_t(h) * size_t(L.Dk);
        qe[h] = fxg::round_block(&P[o], &Pe[o], L.Dk, kFxResidualTop, q + o);
        ke[h] = fxg::round_block(&P[size_t(kd) + o], &Pe[size_t(kd) + o], L.Dk, kFxResidualTop, k + o);
    }
    for (int h = 0; h < L.Hv; ++h) {
        const size_t o = size_t(h) * size_t(L.Dv);
        ve[h] = fxg::round_block(&P[size_t(2 * kd) + o], &Pe[size_t(2 * kd) + o], L.Dv, kFxResidualTop, v + o);
    }
}

// 3. One key head's q and k: L2 norms onto int32 (top 29), q times Dk^-1/2. Returns false only for an eps fx_norm
// refuses (fx_gdn_load has checked it).
inline bool fx_gdn_qk(const FxGdnLayer& L, const rtfx_i64* q, rtfx_i32 qe, const rtfx_i64* k, rtfx_i32 ke, rtfx_i32* qo,
                      rtfx_i32* qoe, rtfx_i32* ko, rtfx_i32* koe) {
    rtfx_i32 nqe = 0;
    std::vector<rtfx_i32> nq(static_cast<size_t>(L.Dk));
    if (!fx_norm(q, qe, L.Dk, nullptr, L.l2_eps, false, nq.data(), &nqe)) return false;
    if (!fx_norm(k, ke, L.Dk, nullptr, L.l2_eps, false, ko, koe)) return false;
    std::vector<rtfx_u128> P(static_cast<size_t>(L.Dk));
    std::vector<rtfx_i32> Pe(static_cast<size_t>(L.Dk), nqe - 62);
    std::vector<rtfx_i64> r(static_cast<size_t>(L.Dk));
    for (int j = 0; j < L.Dk; ++j) P[size_t(j)] = rtfx_mul_i64(nq[size_t(j)], rtfx_i64(L.rq));
    *qoe = fxg::round_block(P.data(), Pe.data(), L.Dk, 29, r.data());
    for (int j = 0; j < L.Dk; ++j) qo[j] = rtfx_i32(r[size_t(j)]);
    return true;
}

// 5. One value head's step. S [Dv][Dk] with *Se in; updated in place. q, k: the key head's int32 vectors
// (qe, ke); v [Dv] int64 (ve); g = G 2^ge; beta Q0.62. o [Dv] int64 (top 61) with *oe out. delta [Dv] and *delta_e,
// when given, receive the int32 delta (for test_fx_gdn's bound on it).
inline void fx_gdn_head(int Dk, int Dv, rtfx_i64* S, rtfx_i32* Se, const rtfx_i32* q, rtfx_i32 qe, const rtfx_i32* k,
                        rtfx_i32 ke, const rtfx_i64* v, rtfx_i32 ve, rtfx_u64 G, rtfx_i32 ge, rtfx_u64 beta,
                        rtfx_i64* o, rtfx_i32* oe, rtfx_i64* delta = nullptr, rtfx_i32* delta_e = nullptr) {
    const rtfx_i32 eS = *Se;
    // delta
    std::vector<rtfx_u128> dp(static_cast<size_t>(Dv));
    std::vector<rtfx_i32> dpe(static_cast<size_t>(Dv));
    for (int i = 0; i < Dv; ++i) {
        rtfx_u128 r = rtfx_mk(0, 0);
        for (int j = 0; j < Dk; ++j) r = rtfx_add(r, rtfx_mul_i64(S[size_t(i) * size_t(Dk) + size_t(j)], k[j]));
        rtfx_i32 y = 0;
        const rtfx_i64 d = rtfx_gdn_d(r, eS + ke, v[i], ve, G, ge, &y);
        dp[size_t(i)] = rtfx_mul_i64(d, rtfx_i64(beta));
        dpe[size_t(i)] = y - 62;
    }
    std::vector<rtfx_i64> dl(static_cast<size_t>(Dv));
    const rtfx_i32 de = fxg::round_block(dp.data(), dpe.data(), Dv, 29, dl.data());
    if (delta != nullptr) std::copy(dl.begin(), dl.end(), delta);
    if (delta_e != nullptr) *delta_e = de;
    // The state words: the head's grid from the top of either term over every word, then one rounding each.
    const rtfx_i32 e1 = eS + ge, e2 = ke + de;
    const size_t nw = size_t(Dv) * size_t(Dk);
    rtfx_i32 T = kFxgNone;
    for (int i = 0; i < Dv; ++i)
        for (int j = 0; j < Dk; ++j)
            T = std::max(T, rtfx_gdn_word_top(S[size_t(i) * size_t(Dk) + size_t(j)], G, e1, k[j], dl[size_t(i)], e2));
    if (T == kFxgNone) {
        std::fill(S, S + nw, 0);
        *Se = 0;
    } else {
        const rtfx_i32 y = T - 59;
        for (int i = 0; i < Dv; ++i)
            for (int j = 0; j < Dk; ++j) {
                const size_t w = size_t(i) * size_t(Dk) + size_t(j);
                S[w] = rtfx_gdn_word(S[w], G, e1, k[j], dl[size_t(i)], e2, y);
            }
        *Se = y;
    }
    // o = S' q
    std::vector<rtfx_u128> op(static_cast<size_t>(Dv));
    std::vector<rtfx_i32> ope(static_cast<size_t>(Dv), *Se + qe);
    for (int i = 0; i < Dv; ++i) {
        rtfx_u128 r = rtfx_mk(0, 0);
        for (int j = 0; j < Dk; ++j) r = rtfx_add(r, rtfx_mul_i64(S[size_t(i) * size_t(Dk) + size_t(j)], q[j]));
        op[size_t(i)] = r;
    }
    *oe = fxg::round_block(op.data(), ope.data(), Dv, kFxResidualTop, o);
}

// 6. The gated norm and gate of all heads: o [Hv Dv] int64 with oe [Hv], z [Hv Dv] int32 (ze), onto y (int32 block).
inline bool fx_gdn_out(const FxGdnLayer& L, const rtfx_i64* o, const rtfx_i32* oe, const rtfx_i32* z, rtfx_i32 ze,
                       rtfx_i32* y, rtfx_i32* ye) {
    const size_t n = size_t(L.Hv) * size_t(L.Dv);
    std::vector<rtfx_u128> P(n);
    std::vector<rtfx_i32> Pe(n);
    std::vector<rtfx_i32> nm(static_cast<size_t>(L.Dv));
    for (int h = 0; h < L.Hv; ++h) {
        const size_t off = size_t(h) * size_t(L.Dv);
        rtfx_i32 ne = 0;
        if (!fx_norm(o + off, oe[h], L.Dv, L.norm_w.data(), L.rms_eps, true, nm.data(), &ne)) return false;
        for (int i = 0; i < L.Dv; ++i) {
            P[off + size_t(i)] = rtfx_swiglu_elem(z[off + size_t(i)], ze, nm[size_t(i)]);
            Pe[off + size_t(i)] = ze + ne - 62;
        }
    }
    std::vector<rtfx_i64> r(n);
    *ye = fxg::round_block(P.data(), Pe.data(), int(n), 29, r.data());
    for (size_t i = 0; i < n; ++i) y[i] = rtfx_i32(r[i]);
    return true;
}

// One token of one sequence: qkv [cd] (qkv_e), z [Hv Dv] (z_e), a [Hv] (a_e), b [Hv] (b_e), each an int32 block
// vector (an FX-Q output), with st updated in place and y [Hv Dv] (*y_e) out. Returns nullptr, or the name of the
// refusal (then nothing is written). BAD as in the head comment.
inline const char* fx_gdn_step(const FxGdnLayer& L, FxGdnState& st, const rtfx_i32* qkv_m, rtfx_i32 qkv_e,
                               const rtfx_i32* z_m, rtfx_i32 z_e, const rtfx_i32* a_m, rtfx_i32 a_e,
                               const rtfx_i32* b_m, rtfx_i32 b_e, rtfx_i32* y_m, rtfx_i32* y_e) {
    if (!fx_gdn_state_fits(L, st)) return "fx_gdn_step: the state does not have this layer's shape";
    const int cd = L.cd, K = L.K, Hv = L.Hv, Dv = L.Dv, Dk = L.Dk, Hk = L.Hk;
    bool bad_state = qkv_e == RTFX_BAD || a_e == RTFX_BAD || b_e == RTFX_BAD;
    for (int j = 0; j < K - 1; ++j) bad_state = bad_state || st.conv_e[size_t(j)] == RTFX_BAD;
    for (int h = 0; h < Hv; ++h) bad_state = bad_state || st.S_e[size_t(h)] == RTFX_BAD;
    const size_t vd = size_t(Hv) * size_t(Dv);
    if (!bad_state) {
        std::vector<rtfx_i64> q(size_t(Hk) * size_t(Dk)), k(size_t(Hk) * size_t(Dk)), v(vd);
        std::vector<rtfx_i32> qe(static_cast<size_t>(Hk)), ke(static_cast<size_t>(Hk)), ve(static_cast<size_t>(Hv));
        fx_gdn_conv(L, st, qkv_m, qkv_e, q.data(), qe.data(), k.data(), ke.data(), v.data(), ve.data());
        std::vector<rtfx_i32> qn(size_t(Hk) * size_t(Dk)), kn(size_t(Hk) * size_t(Dk));
        std::vector<rtfx_i32> qne(static_cast<size_t>(Hk)), kne(static_cast<size_t>(Hk));
        for (int h = 0; h < Hk; ++h) {
            const size_t o = size_t(h) * size_t(Dk);
            if (!fx_gdn_qk(L, &q[o], qe[size_t(h)], &k[o], ke[size_t(h)], &qn[o], &qne[size_t(h)], &kn[o],
                           &kne[size_t(h)]))
                return "fx_gdn_step: an eps the norm refuses";
        }
        std::vector<rtfx_i64> o(vd);
        std::vector<rtfx_i32> oe(static_cast<size_t>(Hv));
        const int rep = Hv / Hk;
        for (int h = 0; h < Hv; ++h) {
            const size_t kh = size_t(h / rep) * size_t(Dk);
            rtfx_i32 ge = 0;
            const rtfx_u64 G = rtfx_gdn_decay(a_m[h], a_e, L.dt_sig[size_t(h)], L.dt_e[size_t(h)], L.A_m[size_t(h)],
                                              L.A_e[size_t(h)], &ge);
            const rtfx_u64 beta = rtfx_sigmoid62(b_m[h], b_e);
            fx_gdn_head(Dk, Dv, &st.S[size_t(h) * size_t(Dv) * size_t(Dk)], &st.S_e[size_t(h)], &qn[kh],
                        qne[size_t(h / rep)], &kn[kh], kne[size_t(h / rep)], &v[size_t(h) * size_t(Dv)], ve[size_t(h)],
                        G, ge, beta, &o[size_t(h) * size_t(Dv)], &oe[size_t(h)]);
        }
        if (z_e == RTFX_BAD) {
            std::fill(y_m, y_m + vd, 0);
            *y_e = RTFX_BAD;
        } else if (!fx_gdn_out(L, o.data(), oe.data(), z_m, z_e, y_m, y_e)) {
            return "fx_gdn_step: an eps the norm refuses";
        }
    } else {
        std::fill(st.S.begin(), st.S.end(), 0);
        std::fill(st.S_e.begin(), st.S_e.end(), RTFX_BAD);
        std::fill(y_m, y_m + vd, 0);
        *y_e = RTFX_BAD;
    }
    // The conv history: drop the oldest row, append this token's qkv (a BAD row stays BAD).
    if (K > 1) {
        for (int j = 0; j + 1 < K - 1; ++j) {
            std::copy(st.conv_m.begin() + std::ptrdiff_t(size_t(j + 1) * size_t(cd)),
                      st.conv_m.begin() + std::ptrdiff_t(size_t(j + 2) * size_t(cd)),
                      st.conv_m.begin() + std::ptrdiff_t(size_t(j) * size_t(cd)));
            st.conv_e[size_t(j)] = st.conv_e[size_t(j + 1)];
        }
        std::copy(qkv_m, qkv_m + cd, st.conv_m.begin() + std::ptrdiff_t(size_t(K - 2) * size_t(cd)));
        st.conv_e[size_t(K - 2)] = qkv_e;
        if (qkv_e == RTFX_BAD)
            std::fill(st.conv_m.begin() + std::ptrdiff_t(size_t(K - 2) * size_t(cd)), st.conv_m.end(), 0);
    }
    return nullptr;
}

// One token of each of n sequences (a decode batch), the rows taken in the order order[0..n) (nullptr: 0..n). Row r
// reads row r's inputs and writes row r's output; the result does not depend on the order (each row's arithmetic
// touches only its own state). Inputs are row-major: qkv [n][cd], z [n][Hv Dv], a, b [n][Hv]; exponents [n].
inline const char* fx_gdn_rows(const FxGdnLayer& L, FxGdnState* const* st, int n, const int* order,
                               const rtfx_i32* qkv_m, const rtfx_i32* qkv_e, const rtfx_i32* z_m, const rtfx_i32* z_e,
                               const rtfx_i32* a_m, const rtfx_i32* a_e, const rtfx_i32* b_m, const rtfx_i32* b_e,
                               rtfx_i32* y_m, rtfx_i32* y_e) {
    const size_t vd = size_t(L.Hv) * size_t(L.Dv);
    for (int t = 0; t < n; ++t) {
        const size_t r = size_t(order != nullptr ? order[t] : t);
        if (const char* why =
                fx_gdn_step(L, *st[r], qkv_m + r * size_t(L.cd), qkv_e[r], z_m + r * vd, z_e[r], a_m + r * size_t(L.Hv),
                            a_e[r], b_m + r * size_t(L.Hv), b_e[r], y_m + r * vd, &y_e[r]))
            return why;
    }
    return nullptr;
}

}  // namespace rt

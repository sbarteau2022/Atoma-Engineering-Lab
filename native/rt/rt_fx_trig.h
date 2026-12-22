// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R). The
// circular CORDIC is a port of crates/om-fixed/src/cordic.rs `sin_cos_pi` and `wrap_pi` (themselves the source's
// pi-unit CORDIC, sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524), with its table `ATAN_PI` and its
// constant `CIRCULAR_GAIN` copied digit for digit. No new transcendental code. PROPOSED.
//
// The port is integer arithmetic only, as shared text (C++ twin and Metal). The Rust works in i128; every value of
// the circular iteration fits int64 (|x|, |y| <= about 2^60, |z| <= 2^59 + 2^58 after the quadrant fold), and the
// Rust's arithmetic right shifts are int64 arithmetic right shifts here, so the port gives the Rust's bits:
// test_fx_attn checks it on the vectors crates/om-fixed/tests/fx_cordic_vectors.rs pins.
//
// Shared functions (RTFXT_SOURCE; no comment or preprocessor line inside, as in rt_fx.h):
//  rtfx_atan_pi_tab[48]        ATAN_PI: atan(2^-i) / pi at 2^60.
//  rtfx_sincos_pi60(z, s, c)   sin(pi z / 2^60) and cos(pi z / 2^60) at 2^60 for z in [-2^60, 2^60] (half turns at
//                              2^60). The Rust body after its lift: the four exact special angles, the fold of
//                              |z| > 2^59 by a half turn with a sign, then 48 rotations whose shifts truncate (floor),
//                              as the Rust's do. These truncations are the only non-ties-to-even steps in FX-3; they
//                              are the ported function's own, bit for bit.
//  rtfx_sin_cos_pi_q31(a, s, c) om_fixed::cordic::sin_cos_pi: a is a Q32.31 angle in half turns (any int64; wrapped
//                              into [-1, 1) as wrap_pi does), s and c are Q32.31: the 2^60 results floored by 29 bits.
//  rtfx_rope_z60(pos, ift)     the RoPE angle pos * ift (ift Q2.62 half turns per position, frozen in rt_fx_tables.h)
//                              as an exact 128-bit product, reduced modulo one turn (2 half turns = 2^63: a mask, exact),
//                              rounded to even onto 2^-60 half turns, and wrapped into [-2^60, 2^60).
#pragma once

#include "rt_fx.h"

// clang-format off
#define RTFXT_SOURCE(EMIT) EMIT( \
RTFX_CONST rtfx_i64 rtfx_atan_pi_tab[48] = { \
    288230376151711744, 170152326516859148, 89903816322610129, 45636580940690243, 22906848936661853, \
    11464591286504527, 5733694560339141, 2867022240843861, 1433532993509478, 716769230984550, 358384957273935, \
    179192521359766, 89596266020236, 44798133677662, 22399066922274, 11199533471567, 5599766737087, 2799883368706, \
    1399941684373, 699970842189, 349985421095, 174992710547, 87496355273, 43748177636, 21874088818, 10937044409, \
    5468522204, 2734261102, 1367130551, 683565275, 341782637, 170891318, 85445659, 42722829, 21361414, 10680707, \
    5340353, 2670176, 1335088, 667544, 333772, 166886, 83443, 41721, 20860, 10430, 5215, 2607 }; \
 \
RTFX_FN void rtfx_sincos_pi60(rtfx_i64 z, thread_or_host_i64 out_s, thread_or_host_i64 out_c) { \
    rtfx_i64 one = ((rtfx_i64)1) << 60; \
    rtfx_i64 qtr = ((rtfx_i64)1) << 59; \
    if (z == 0) { *out_s = 0; *out_c = one; return; } \
    if (z == -one) { *out_s = 0; *out_c = -one; return; } \
    if (z == qtr) { *out_s = one; *out_c = 0; return; } \
    if (z == -qtr) { *out_s = -one; *out_c = 0; return; } \
    rtfx_i64 sign = 1; \
    if (z > qtr) { z -= one; sign = -1; } \
    else if (z < -qtr) { z += one; sign = -1; } \
    rtfx_i64 x = (rtfx_i64)700114967507363238; \
    rtfx_i64 y = 0; \
    for (rtfx_i32 i = 0; i < 48; ++i) { \
        rtfx_i64 xs = x >> i; \
        rtfx_i64 ys = y >> i; \
        if (z >= 0) { x -= ys; y += xs; z -= rtfx_atan_pi_tab[i]; } \
        else { x += ys; y -= xs; z += rtfx_atan_pi_tab[i]; } \
    } \
    *out_s = sign * y; \
    *out_c = sign * x; \
} \
RTFX_FN void rtfx_sin_cos_pi_q31(rtfx_i64 a, thread_or_host_i64 out_s, thread_or_host_i64 out_c) { \
    rtfx_i64 w = (rtfx_i64)((rtfx_u64)a & (rtfx_u64)0xffffffffu); \
    if (w >= (((rtfx_i64)1) << 31)) w -= ((rtfx_i64)1) << 32; \
    rtfx_i64 s = 0; \
    rtfx_i64 c = 0; \
    rtfx_sincos_pi60(w * (((rtfx_i64)1) << 29), &s, &c); \
    *out_s = s >> 29; \
    *out_c = c >> 29; \
} \
RTFX_FN rtfx_i64 rtfx_rope_z60(rtfx_u32 pos, rtfx_u64 ift) { \
    rtfx_u128 p = rtfx_mul_u64((rtfx_u64)pos, ift); \
    rtfx_i64 a = (rtfx_i64)(p.lo & ((((rtfx_u64)1) << 63) - (rtfx_u64)1)); \
    rtfx_i64 z = rtfx_rne_sar64(a, 2) & ((((rtfx_i64)1) << 61) - 1); \
    if (z >= (((rtfx_i64)1) << 60)) z -= ((rtfx_i64)1) << 61; \
    return z; \
} \
)
// clang-format on

#define thread_or_host_i64 rtfx_i64*
RTFXT_SOURCE(RTFX_EMIT_CODE)
#undef thread_or_host_i64

// The functions as Metal text, after rtfx_metal_header(). The out-parameters are thread pointers.
inline const char* rtfxt_metal_header() {
    static const char* text = "#define thread_or_host_i64 thread rtfx_i64*\n" RTFXT_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}
inline const char* rtfxt_source_text() {
    static const char* text = RTFXT_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

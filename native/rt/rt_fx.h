// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-0 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The integer library of the fixed-point step. Every function is integer arithmetic only (no float type appears in
// the text; test_fx checks it), so the C++ twin compiled here and the same text compiled as Metal (rtfx_metal_header)
// give the same bits on every device: integer adds, multiplies and shifts have no rounding mode and no flush.
//
// The format (ONE_MIND.md 3.4.5.5). An activation vector is block fixed point: int32 values M_i and one exponent E
// for the vector, value_i = M_i * 2^E; E is chosen so the largest |M_i| has its top bit at bit 29 (rtfx_norm_shift),
// or 30 after a round carried. The only rounding anywhere is rtfx_rne_*: a right shift with ties to even.
//
// As in rt_pmath.h the functions are the argument of RTFX_SOURCE, with no comment or preprocessor line inside.
//  rtfx_u128            unsigned 128-bit integer as two 64-bit words (Metal has no 128-bit type); a signed value is
//                       its two's complement in the same struct.
//  rtfx_mk, rtfx_from_i64, rtfx_add, rtfx_sub, rtfx_neg, rtfx_shl, rtfx_shr, rtfx_sar, rtfx_lt, rtfx_eq, rtfx_is_neg
//                       the 128-bit basics (shift counts 0..127).
//  rtfx_mul_u64(a, b)   the full 128-bit product, from four 32x32 products.
//  rtfx_mul_i64(a, b)   the signed full product.
//  rtfx_msb64(v), rtfx_msb128(v)  index of the highest set bit, -1 for zero.
//  rtfx_rne_sar64(v, s) v / 2^s rounded to nearest, ties to even, for any s >= 0 (s = 0 returns v; s >= 64 gives 0,
//                       which is the rounded value since |v| <= 2^63).
//  rtfx_rne_sar128(v, s) the same for a signed 128-bit value; s >= 128 gives 0 (|v| <= 2^127). Before 2026-12-20 the
//                       domain was s <= 127 and s >= 129 returned 1 for a positive v; FX-1's requantisation could
//                       reach it for a row whose exponents sit more than about 98 binades below the vector's top.
//  rtfx_div128(n, d)    floor(n / d), both unsigned 128-bit, d nonzero (bitwise long division, 128 steps).
//  rtfx_isqrt128(n)     floor(sqrt(n)) for unsigned 128-bit n (64 steps).
//  rtfx_rsqrt(n, k)     floor(sqrt(floor(2^(2k) / n))) for n > 0, k in [0, 63]: the integer 1/sqrt of RMSNorm.
//                       ln 2 enters rtfx_exp2_frac as round(ln 2 * 2^64) = 0xb17217f7d1cf79ac.
//  rtfx_exp2_frac(f)    2^(f / 2^32) as Q1.62 for a fraction f in [0, 2^32): the frozen table entry of the top 12
//                       bits times a degree-3 integer polynomial in the remaining 20; error under 2^-53 relative.
//  rtfx_exp2(x, out_e)  2^(x / 2^32) for a signed Q32.32 x: returns M in [2^62, 2^63) with value M * 2^(*out_e).
//  rtfx_norm_shift(msb) the right shift (negative: left) that puts a top bit at bit 29.
//  rtfx_bf16_to_fx(b, e_vec)  a bfloat16 as an integer on the vector's grid 2^e_vec, rounded to even if it has more
//                       bits than the grid holds; subnormals read as zero (the pinned contract), inf/NaN refused by
//                       the caller (rt::fx_from_bf16). Domain: the value's exponent (biased - 134) at most 54 above
//                       e_vec, so the result is under 2^62; fx_from_bf16 keeps it at most 22 above.
#pragma once

#include "rt_fx_tables.h"

#include <cstdint>
#include <string>
#include <vector>

typedef int32_t rtfx_i32;
typedef int64_t rtfx_i64;
typedef uint32_t rtfx_u32;
typedef uint64_t rtfx_u64;
typedef uint16_t rtfx_u16;
#define RTFX_FN inline
#define RTFX_CONST static const
#define RTFX_CLZ32(x) ((rtfx_i32)__builtin_clz((unsigned)(x)))

#define RTFX_METAL_PRELUDE                                                                                   \
    "typedef int rtfx_i32;\n"                                                                                \
    "typedef long rtfx_i64;\n"                                                                               \
    "typedef uint rtfx_u32;\n"                                                                               \
    "typedef ulong rtfx_u64;\n"                                                                              \
    "typedef ushort rtfx_u16;\n"                                                                             \
    "#define RTFX_FN inline\n"                                                                               \
    "#define RTFX_CONST constant\n"                                                                          \
    "#define RTFX_CLZ32(x) ((rtfx_i32)metal::clz((uint)(x)))\n"

// The same names for CUDA (rt::gpu_kernel, rt_mlx_kernel.h). A constant table is a const array at file scope; a
// 64-bit integer is long long, as on the host. __clz(0) is 32, Metal's clz(0).
#define RTFX_CUDA_PRELUDE                                                                                    \
    "typedef int rtfx_i32;\n"                                                                                \
    "typedef long long rtfx_i64;\n"                                                                          \
    "typedef unsigned int rtfx_u32;\n"                                                                       \
    "typedef unsigned long long rtfx_u64;\n"                                                                 \
    "typedef unsigned short rtfx_u16;\n"                                                                     \
    "#define RTFX_FN inline\n"                                                                               \
    "#define RTFX_CONST static const\n"                                                                      \
    "#define RTFX_CLZ32(x) ((rtfx_i32)__clz((int)(x)))\n"

#define RTFX_SOURCE(EMIT) EMIT( \
RTFX_CONST rtfx_u64 rtfx_exp2_tab[4096] = { RTFX_EXP2_VALUES }; \
 \
struct rtfx_u128 { rtfx_u64 lo; rtfx_u64 hi; }; \
 \
RTFX_FN rtfx_u128 rtfx_mk(rtfx_u64 hi, rtfx_u64 lo) { rtfx_u128 r; r.lo = lo; r.hi = hi; return r; } \
RTFX_FN rtfx_u128 rtfx_from_i64(rtfx_i64 v) { \
    return rtfx_mk(v < 0 ? ~((rtfx_u64)0) : (rtfx_u64)0, (rtfx_u64)v); \
} \
RTFX_FN rtfx_u128 rtfx_add(rtfx_u128 a, rtfx_u128 b) { \
    rtfx_u64 lo = a.lo + b.lo; \
    return rtfx_mk(a.hi + b.hi + (lo < a.lo ? (rtfx_u64)1 : (rtfx_u64)0), lo); \
} \
RTFX_FN rtfx_u128 rtfx_neg(rtfx_u128 a) { return rtfx_add(rtfx_mk(~a.hi, ~a.lo), rtfx_mk(0, 1)); } \
RTFX_FN rtfx_u128 rtfx_sub(rtfx_u128 a, rtfx_u128 b) { return rtfx_add(a, rtfx_neg(b)); } \
RTFX_FN bool rtfx_is_neg(rtfx_u128 a) { return (a.hi >> 63) != (rtfx_u64)0; } \
RTFX_FN bool rtfx_eq(rtfx_u128 a, rtfx_u128 b) { return a.hi == b.hi && a.lo == b.lo; } \
RTFX_FN bool rtfx_lt(rtfx_u128 a, rtfx_u128 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); } \
RTFX_FN rtfx_u128 rtfx_shl(rtfx_u128 a, rtfx_i32 s) { \
    if (s <= 0) return a; \
    if (s >= 128) return rtfx_mk(0, 0); \
    if (s >= 64) return rtfx_mk(a.lo << (rtfx_u64)(s - 64), 0); \
    return rtfx_mk((a.hi << (rtfx_u64)s) | (a.lo >> (rtfx_u64)(64 - s)), a.lo << (rtfx_u64)s); \
} \
RTFX_FN rtfx_u128 rtfx_shr(rtfx_u128 a, rtfx_i32 s) { \
    if (s <= 0) return a; \
    if (s >= 128) return rtfx_mk(0, 0); \
    if (s >= 64) return rtfx_mk(0, a.hi >> (rtfx_u64)(s - 64)); \
    return rtfx_mk(a.hi >> (rtfx_u64)s, (a.lo >> (rtfx_u64)s) | (a.hi << (rtfx_u64)(64 - s))); \
} \
RTFX_FN rtfx_u128 rtfx_sar(rtfx_u128 a, rtfx_i32 s) { \
    if (!rtfx_is_neg(a)) return rtfx_shr(a, s); \
    return rtfx_neg(rtfx_add(rtfx_shr(rtfx_sub(rtfx_neg(a), rtfx_mk(0, 1)), s), rtfx_mk(0, 1))); \
} \
RTFX_FN rtfx_u128 rtfx_mul_u64(rtfx_u64 a, rtfx_u64 b) { \
    rtfx_u64 a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32; \
    rtfx_u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; \
    rtfx_u64 mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu); \
    return rtfx_mk(p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (mid << 32) | (p00 & 0xffffffffu)); \
} \
RTFX_FN rtfx_u128 rtfx_mul_i64(rtfx_i64 a, rtfx_i64 b) { \
    bool neg = (a < 0) != (b < 0); \
    rtfx_u64 ua = a < 0 ? ((rtfx_u64)0) - (rtfx_u64)a : (rtfx_u64)a; \
    rtfx_u64 ub = b < 0 ? ((rtfx_u64)0) - (rtfx_u64)b : (rtfx_u64)b; \
    rtfx_u128 p = rtfx_mul_u64(ua, ub); \
    return neg ? rtfx_neg(p) : p; \
} \
RTFX_FN rtfx_i32 rtfx_msb64(rtfx_u64 v) { \
    rtfx_u32 hi = (rtfx_u32)(v >> 32); \
    if (hi != 0u) return 63 - RTFX_CLZ32(hi); \
    if ((rtfx_u32)v != 0u) return 31 - RTFX_CLZ32((rtfx_u32)v); \
    return -1; \
} \
RTFX_FN rtfx_i32 rtfx_msb128(rtfx_u128 v) { return v.hi != (rtfx_u64)0 ? 64 + rtfx_msb64(v.hi) : rtfx_msb64(v.lo); } \
RTFX_FN rtfx_i64 rtfx_rne_sar64(rtfx_i64 v, rtfx_i32 s) { \
    if (s <= 0) return v; \
    if (s >= 64) return 0; \
    rtfx_i64 q = v >> s; \
    rtfx_u64 rem = (rtfx_u64)v & ((((rtfx_u64)1) << (rtfx_u64)s) - (rtfx_u64)1); \
    rtfx_u64 tie = ((rtfx_u64)1) << (rtfx_u64)(s - 1); \
    if (rem > tie || (rem == tie && (q & 1) != 0)) q += 1; \
    return q; \
} \
RTFX_FN rtfx_u128 rtfx_rne_sar128(rtfx_u128 v, rtfx_i32 s) { \
    if (s <= 0) return v; \
    if (s >= 128) return rtfx_mk(0, 0); \
    rtfx_u128 q = rtfx_sar(v, s); \
    rtfx_u128 rem = rtfx_sub(v, rtfx_shl(q, s)); \
    rtfx_u128 tie = rtfx_shl(rtfx_mk(0, 1), s - 1); \
    if (rtfx_lt(tie, rem) || (rtfx_eq(rem, tie) && (q.lo & (rtfx_u64)1) != (rtfx_u64)0)) \
        q = rtfx_add(q, rtfx_mk(0, 1)); \
    return q; \
} \
RTFX_FN rtfx_u128 rtfx_div128(rtfx_u128 n, rtfx_u128 d) { \
    rtfx_u128 q = rtfx_mk(0, 0); \
    rtfx_u128 r = rtfx_mk(0, 0); \
    for (rtfx_i32 i = 127; i >= 0; --i) { \
        rtfx_u64 bit = (i >= 64 ? (n.hi >> (rtfx_u64)(i - 64)) : (n.lo >> (rtfx_u64)i)) & (rtfx_u64)1; \
        bool top = (r.hi >> 63) != (rtfx_u64)0; \
        r = rtfx_shl(r, 1); \
        r.lo |= bit; \
        if (top || !rtfx_lt(r, d)) { \
            r = rtfx_sub(r, d); \
            if (i >= 64) q.hi |= ((rtfx_u64)1) << (rtfx_u64)(i - 64); else q.lo |= ((rtfx_u64)1) << (rtfx_u64)i; \
        } \
    } \
    return q; \
} \
RTFX_FN rtfx_u64 rtfx_isqrt128(rtfx_u128 n) { \
    rtfx_u64 r = 0; \
    for (rtfx_i32 b = 63; b >= 0; --b) { \
        rtfx_u64 c = r | (((rtfx_u64)1) << (rtfx_u64)b); \
        rtfx_u128 sq = rtfx_mul_u64(c, c); \
        if (!rtfx_lt(n, sq)) r = c; \
    } \
    return r; \
} \
RTFX_FN rtfx_u64 rtfx_rsqrt(rtfx_u128 n, rtfx_i32 k) { \
    return rtfx_isqrt128(rtfx_div128(rtfx_shl(rtfx_mk(0, 1), 2 * k), n)); \
} \
RTFX_FN rtfx_u64 rtfx_exp2_frac(rtfx_u32 f) { \
    rtfx_u64 t = rtfx_exp2_tab[f >> 20]; \
    rtfx_u64 r = (rtfx_u64)(f & 0xfffffu); \
    rtfx_u64 a = rtfx_shr(rtfx_mul_u64(r, (rtfx_u64)0xb17217f7d1cf79acul), 32).lo; \
    rtfx_u64 a2 = rtfx_shr(rtfx_mul_u64(a, a), 64).lo; \
    rtfx_u64 a3 = rtfx_shr(rtfx_mul_u64(a2, a), 64).lo; \
    rtfx_u64 p = a + (a2 >> 1) + a3 / (rtfx_u64)6; \
    return t + rtfx_shr(rtfx_mul_u64(t, p), 64).lo; \
} \
RTFX_FN rtfx_u64 rtfx_exp2(rtfx_i64 x, thread_or_host_i32 out_e) { \
    *out_e = (rtfx_i32)(x >> 32) - 62; \
    return rtfx_exp2_frac((rtfx_u32)((rtfx_u64)x & 0xffffffffu)); \
} \
RTFX_FN rtfx_i32 rtfx_norm_shift(rtfx_i32 msb) { return msb - 29; } \
RTFX_FN rtfx_i64 rtfx_bf16_to_fx(rtfx_u16 b, rtfx_i32 e_vec) { \
    rtfx_i32 be = (rtfx_i32)((b >> 7) & 0xffu); \
    if (be == 0) return 0; \
    rtfx_i64 m = (rtfx_i64)(128u | (b & 0x7fu)); \
    rtfx_i32 e = be - 134; \
    rtfx_i64 v = e >= e_vec ? (e - e_vec >= 62 ? (rtfx_i64)0 : m << (rtfx_i64)(e - e_vec)) \
                            : (e_vec - e >= 63 ? (rtfx_i64)0 : rtfx_rne_sar64(m, e_vec - e)); \
    return (b & 0x8000u) != 0u ? -v : v; \
} \
)

#define RTFX_EMIT_CODE(...) __VA_ARGS__
#define RTFX_EMIT_TEXT(...) #__VA_ARGS__

#define thread_or_host_i32 rtfx_i32*
RTFX_SOURCE(RTFX_EMIT_CODE)
#undef thread_or_host_i32

// The functions as Metal text, to put in a kernel's header. The out-parameter of rtfx_exp2 is a thread pointer.
inline const char* rtfx_metal_header() {
    static const char* text = RTFX_METAL_PRELUDE "#define RTFX_EXP2_VALUES " RTFX_EXP2_VALUES_TEXT "\n"
        "#define thread_or_host_i32 thread rtfx_i32*\n" RTFX_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}

// The functions as CUDA text, after rt::kCudaMetalShim (which spells `thread` and `device` as nothing, so the
// other FX headers' texts, rtfxq/rtfxo/rtfxt/rtfxa/rtfxg_metal_header, follow this one unchanged on CUDA).
inline const char* rtfx_cuda_header() {
    static const char* text = RTFX_CUDA_PRELUDE "#define RTFX_EXP2_VALUES " RTFX_EXP2_VALUES_TEXT "\n"
        "#define thread_or_host_i32 thread rtfx_i32*\n" RTFX_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}

// The source text of the integer functions alone (no prelude), for the check that no float type appears in it.
inline const char* rtfx_source_text() {
    static const char* text = RTFX_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

namespace rt {

// A block fixed-point vector: value_i = m[i] * 2^e.
struct FxVec {
    std::vector<rtfx_i32> m;
    rtfx_i32 e = 0;
};

// Converts bfloat16 bits to a block fixed-point vector: e is set so the largest magnitude's top bit is at bit 29,
// every value is put on that grid (exact unless it lies more than 22 binades below the largest, then rounded to
// even). Returns false, naming nothing, for an infinite or NaN input: the caller refuses by name.
inline bool fx_from_bf16(const rtfx_u16* x, size_t k, FxVec& out) {
    rtfx_i32 emax = 0;
    for (size_t i = 0; i < k; ++i) {
        const rtfx_i32 be = rtfx_i32((x[i] >> 7) & 0xffu);
        if (be == 255) return false;
        if (be > emax) emax = be;
    }
    out.m.assign(k, 0);
    // A normal bfloat16 of biased exponent emax is m * 2^(emax - 134) with m's top bit at bit 7; at bit 29 it is
    // m << 22, so the grid is 2^(emax - 134 - 22).
    out.e = emax == 0 ? 0 : emax - 156;
    if (emax == 0) return true;
    for (size_t i = 0; i < k; ++i) out.m[i] = rtfx_i32(rtfx_bf16_to_fx(x[i], out.e));
    return true;
}

// Requantizes wide values (value_i = v[i] * 2^e_in) onto a block fixed-point vector: the shift that puts the largest
// magnitude's top bit at bit 29, applied to every value with ties to even (a left shift when the values are narrow,
// exact). The one rounding of FX-Q and FX-N.
inline FxVec fx_requant(const std::vector<rtfx_u128>& v, rtfx_i32 e_in) {
    rtfx_i32 msb = -1;
    for (const rtfx_u128& w : v) {
        const rtfx_u128 a = rtfx_is_neg(w) ? rtfx_neg(w) : w;
        const rtfx_i32 b = rtfx_msb128(a);
        if (b > msb) msb = b;
    }
    FxVec out;
    out.m.assign(v.size(), 0);
    if (msb < 0) return out;
    const rtfx_i32 s = rtfx_norm_shift(msb);
    out.e = e_in + s;
    for (size_t i = 0; i < v.size(); ++i)
        out.m[i] = rtfx_i32(s >= 0 ? rtfx_rne_sar128(v[i], s).lo : rtfx_shl(v[i], -s).lo);
    return out;
}

}  // namespace rt

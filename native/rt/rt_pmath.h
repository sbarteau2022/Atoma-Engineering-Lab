// Provenance: written in Atoma-Engineering-Lab for packet T-S1c (ONE_MIND.md 3.4.5.3). No source counterpart. PROPOSED.
//
// Pinned float32 math for C++, Metal and CUDA: exp, log, log1p, recip, div, rsqrt, sigmoid, silu, softplus. Every function
// is built from add, subtract, multiply, fused multiply-add, comparisons and moves of bits, which IEEE-754 rounds the
// same on every machine; no division, square root or library call. No product is added to anything except through
// RTPM_FMA, so a compiler's own contraction of a*b+c has nothing to fuse. The digests in pmath_digests.txt are the
// contract: tests/test_pmath.cpp asserts them and the error bounds, and the M1 packet asserts the digests for
// the Metal build.
//
// Flush to zero (2026-12-20): Apple's GPUs flush subnormal floats in arithmetic (measured on the M1,
// evidence/m1/ts1c), and no kernel can turn that off. So the contract is that behaviour, on every device: every
// public function reads a subnormal input as a zero of its sign and returns a subnormal result as one (rtpm_ftz, by
// bits). rtpm_scale2 below 2^-126 decides zero on the unrounded value and rtpm_div scales operands below 2^-64, so
// no internal step rounds differently on a device that flushes; checked exhaustively against x86 FTZ|DAZ.
//
// One source for both languages: the functions are the argument of RTPM_SOURCE. C++ compiles them here; a Metal
// kernel gets them as text from rtpm_metal_header() (rt_pmath_mlx.h), its own prelude defining the RTPM_ macros
// for Metal. So the text has no preprocessor line and no comment inside RTPM_SOURCE (the preprocessor drops
// comments before it makes the text); the notes on each function are above the macro.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#define RTPM_FN inline
typedef uint32_t rtpm_u32;
typedef int32_t rtpm_i32;
typedef uint16_t rtpm_u16;
inline float rtpm_f(rtpm_u32 b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline rtpm_u32 rtpm_bits(float f) {
    rtpm_u32 b;
    std::memcpy(&b, &f, 4);
    return b;
}
#define RTPM_F(bits) rtpm_f((rtpm_u32)(bits))
#define RTPM_BITS(x) rtpm_bits(x)
#define RTPM_FMA(a, b, c) std::fma((float)(a), (float)(b), (float)(c))
#define RTPM_ISNAN(x) std::isnan(x)
#define RTPM_ISINF(x) std::isinf(x)
#define RTPM_INF RTPM_F(0x7f800000u)
#define RTPM_NAN RTPM_F(0x7fc00000u)

// The same macros for Metal, the prelude of the kernel text.
#define RTPM_METAL_PRELUDE                                                                                   \
    "#define RTPM_FN inline\n"                                                                               \
    "typedef uint rtpm_u32;\n"                                                                               \
    "typedef int rtpm_i32;\n"                                                                                \
    "typedef ushort rtpm_u16;\n"                                                                             \
    "#define RTPM_F(bits) as_type<float>((rtpm_u32)(bits))\n"                                                \
    "#define RTPM_BITS(x) as_type<rtpm_u32>(x)\n"                                                            \
    "#define RTPM_FMA(a, b, c) metal::fma((float)(a), (float)(b), (float)(c))\n"                             \
    "#define RTPM_ISNAN(x) metal::isnan(x)\n"                                                                \
    "#define RTPM_ISINF(x) metal::isinf(x)\n"                                                                \
    "#define RTPM_INF RTPM_F(0x7f800000u)\n"                                                                 \
    "#define RTPM_NAN RTPM_F(0x7fc00000u)\n"

// The functions, in order:
//  rtpm_ftz(x)          x, or a zero of its sign if x is subnormal.
//  rtpm_mul_low(a, b)   a * b, with a product at or below 2^-125 formed scaled by 2^24 so that one landing just
//                       under 2^-126 rounds the same where subnormals are flushed (silu's last product).
//  rtpm_pow2(e)         2^e for e in [-126, 127].
//  rtpm_scale2(p, n)    p * 2^n with one rounding, for normal p with |p| < 2^24 and any n.
//  rtpm_exp_parts(x)    e^x = p * 2^k, p in [0.7, 1.42], for x in [EXP_MIN, EXP_MAX]: k by the shift trick, the
//                       reduction by a two-part ln 2, a degree-7 Taylor polynomial in Horner form.
//  rtpm_exp(x)          e^x.
//  rtpm_split_of(x)     x = m * 2^e, m in [1, 2), for finite x > 0.
//  rtpm_recip_unit(m)   1/m on [1, 2): line start 24/17 - 8/17 m, four Newton steps in fma.
//  Each public function f is f_n wrapped in rtpm_ftz on its input and output.
//  rtpm_recip, rtpm_div (div_core with operands below 2^-64 scaled by 2^80), rtpm_rsqrt (line start, five Newton steps), rtpm_log (fdlibm's log1p form on
//  [sqrt2/2, sqrt2]), rtpm_log1p, rtpm_sigmoid (by the sign of x), rtpm_silu (below -64 through exp_parts, so no
//  subnormal sigmoid is multiplied), rtpm_softplus (max(x, 0) + log1p(e^-|x|)).
//  rtpm_bf16_f(b)       the float a bfloat16 holds; rtpm_bf16(x) x rounded to bfloat16, to nearest even, NaN to the
//                       quiet NaN 0x7fc0 (the rounding MLX's own conversion does).
//  rtpm_silu_bf16, rtpm_swiglu_bf16, rtpm_sig_mul_bf16: MLX's bfloat16 graphs of those ops, each op rounded to
//  bfloat16 where MLX rounds it, with the pinned functions in place of the library's.
//  rtpm_gd_gate(a, b, dt_bias, A_log): the gated-delta gates, g = e^(-e^A_log * softplus(a + dt_bias)) in float32
//  and beta = sigmoid(b) in bfloat16, as the executor's library graph computes them.
#define RTPM_SOURCE(EMIT) EMIT( \
RTPM_FN float rtpm_ftz(float x) { \
    rtpm_u32 b = RTPM_BITS(x); \
    return (b & 0x7f800000u) == 0u ? RTPM_F(b & 0x80000000u) : x; \
} \
 \
RTPM_FN float rtpm_mul_low(float a, float b) { \
    float p = a * b; \
    if (!((p < 0.0f ? -p : p) <= RTPM_F(0x01000000u))) return p; \
    float ma = a < 0.0f ? -a : a; \
    float mb = b < 0.0f ? -b : b; \
    float q = ma < mb ? (a * RTPM_F(0x4b800000u)) * b : a * (b * RTPM_F(0x4b800000u)); \
    if ((q < 0.0f ? -q : q) < RTPM_F(0x0c800000u)) return 0.0f * q; \
    return q * RTPM_F(0x33800000u); \
} \
 \
RTPM_FN float rtpm_pow2(rtpm_i32 e) { return RTPM_F(((rtpm_u32)(e + 127)) << 23); } \
 \
RTPM_FN float rtpm_scale2(float p, rtpm_i32 n) { \
    n = n < -300 ? -300 : (n > 300 ? 300 : n); \
    if (n > 127) { \
        float a = p * rtpm_pow2(127); \
        rtpm_i32 m = n - 127; \
        if (m > 127) return a * rtpm_pow2(127) * rtpm_pow2(m - 127); \
        return a * rtpm_pow2(m); \
    } \
    if (n < -126) { \
        rtpm_i32 m = n + 126; \
        if (m < -126) return 0.0f * p; \
        float t = p * rtpm_pow2(m); \
        if ((t < 0.0f ? -t : t) < 1.0f) return 0.0f * p; \
        return t * rtpm_pow2(-126); \
    } \
    return p * rtpm_pow2(n); \
} \
 \
struct rtpm_parts { \
    float p; \
    rtpm_i32 k; \
}; \
 \
RTPM_FN rtpm_parts rtpm_exp_parts(float x) { \
    const float shift = RTPM_F(0x4b400000u); \
    const float k = RTPM_FMA(x, RTPM_F(0x3fb8aa3bu), shift) - shift; \
    float r = RTPM_FMA(-k, RTPM_F(0x3f317218u), x); \
    r = RTPM_FMA(-k, RTPM_F(0xb102e308u), r); \
    float p = RTPM_F(0x39500d01u); \
    p = RTPM_FMA(p, r, RTPM_F(0x3ab60b61u)); \
    p = RTPM_FMA(p, r, RTPM_F(0x3c088889u)); \
    p = RTPM_FMA(p, r, RTPM_F(0x3d2aaaabu)); \
    p = RTPM_FMA(p, r, RTPM_F(0x3e2aaaabu)); \
    p = RTPM_FMA(p, r, RTPM_F(0x3f000000u)); \
    p = RTPM_FMA(p, r, 1.0f); \
    p = RTPM_FMA(p, r, 1.0f); \
    rtpm_parts out; \
    out.p = p; \
    out.k = (rtpm_i32)k; \
    return out; \
} \
 \
RTPM_FN float rtpm_exp_n(float x) { \
    if (RTPM_ISNAN(x)) return x; \
    if (x > RTPM_F(0x42b17218u)) return RTPM_INF; \
    if (x < RTPM_F(0xc2cff1b4u)) return 0.0f; \
    rtpm_parts e = rtpm_exp_parts(x); \
    return rtpm_scale2(e.p, e.k); \
} \
RTPM_FN float rtpm_exp(float x) { return rtpm_ftz(rtpm_exp_n(rtpm_ftz(x))); } \
 \
struct rtpm_split { \
    float m; \
    rtpm_i32 e; \
}; \
RTPM_FN rtpm_split rtpm_split_of(float x) { \
    rtpm_u32 b = RTPM_BITS(x); \
    rtpm_i32 e = (rtpm_i32)((b >> 23) & 0xffu); \
    if (e == 0) { \
        b = RTPM_BITS(x * RTPM_F(0x4b000000u)); \
        e = (rtpm_i32)((b >> 23) & 0xffu) - 23; \
    } \
    rtpm_split out; \
    out.m = RTPM_F((b & 0x007fffffu) | 0x3f800000u); \
    out.e = e - 127; \
    return out; \
} \
 \
RTPM_FN float rtpm_recip_unit(float m) { \
    float y = RTPM_FMA(RTPM_F(0xbef0f0f1u), m, RTPM_F(0x3fb4b4b5u)); \
    for (int i = 0; i < 3; ++i) { \
        float e = RTPM_FMA(-m, y, 1.0f); \
        y = RTPM_FMA(y, e, y); \
    } \
    float e = RTPM_FMA(-m, y, 1.0f); \
    return RTPM_FMA(y, e, y); \
} \
 \
RTPM_FN float rtpm_recip_n(float x) { \
    if (RTPM_ISNAN(x)) return x; \
    if (x == 0.0f) return (RTPM_BITS(x) >> 31) ? -RTPM_INF : RTPM_INF; \
    if (RTPM_ISINF(x)) return x < 0.0f ? -0.0f : 0.0f; \
    rtpm_split s = rtpm_split_of(x < 0.0f ? -x : x); \
    float y = rtpm_scale2(rtpm_recip_unit(s.m), -s.e); \
    return x < 0.0f ? -y : y; \
} \
RTPM_FN float rtpm_recip(float x) { return rtpm_ftz(rtpm_recip_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_div_core(float a, float b) { \
    float y = rtpm_recip(b); \
    float q = a * y; \
    if (RTPM_ISNAN(q) || RTPM_ISINF(q) || q == 0.0f || RTPM_ISINF(y) || y == 0.0f) return q; \
    float r = RTPM_FMA(-q, b, a); \
    return RTPM_FMA(r, y, q); \
} \
 \
RTPM_FN float rtpm_div_n(float a, float b) { \
    float ma = a < 0.0f ? -a : a; \
    float mb = b < 0.0f ? -b : b; \
    bool sa = ma != 0.0f && ma < RTPM_F(0x1f800000u); \
    bool sb = mb != 0.0f && mb < RTPM_F(0x1f800000u); \
    float q = rtpm_div_core(sa ? a * RTPM_F(0x67800000u) : a, sb ? b * RTPM_F(0x67800000u) : b); \
    if (sa == sb) return q; \
    if (sb) return q * RTPM_F(0x67800000u); \
    if ((q < 0.0f ? -q : q) < RTPM_F(0x28800000u)) return 0.0f * q; \
    return q * RTPM_F(0x17800000u); \
} \
RTPM_FN float rtpm_div(float a, float b) { return rtpm_ftz(rtpm_div_n(rtpm_ftz(a), rtpm_ftz(b))); } \
 \
RTPM_FN float rtpm_rsqrt_n(float x) { \
    if (RTPM_ISNAN(x) || x < 0.0f) return RTPM_NAN; \
    if (x == 0.0f) return RTPM_INF; \
    if (RTPM_ISINF(x)) return 0.0f; \
    rtpm_split s = rtpm_split_of(x); \
    float m = s.m; \
    rtpm_i32 e = s.e; \
    if (e & 1) { \
        m = m * 2.0f; \
        e = e - 1; \
    } \
    float h = 0.5f * m; \
    float y = RTPM_FMA(RTPM_F(0xbeaaaaabu), m, RTPM_F(0x3faaaaabu)); \
    if (y < 0.5f) y = 0.5f; \
    for (int i = 0; i < 5; ++i) { \
        float t = y * y; \
        float d = RTPM_FMA(-h, t, 0.5f); \
        y = RTPM_FMA(y, d, y); \
    } \
    return rtpm_scale2(y, -(e / 2)); \
} \
RTPM_FN float rtpm_rsqrt(float x) { return rtpm_ftz(rtpm_rsqrt_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_log1p_reduced(float f) { \
    float s = rtpm_div(f, 2.0f + f); \
    float z = s * s; \
    float q = RTPM_F(0x3e1d89d9u); \
    q = RTPM_FMA(q, z, RTPM_F(0x3e3a2e8cu)); \
    q = RTPM_FMA(q, z, RTPM_F(0x3e638e39u)); \
    q = RTPM_FMA(q, z, RTPM_F(0x3e924925u)); \
    q = RTPM_FMA(q, z, RTPM_F(0x3ecccccdu)); \
    q = RTPM_FMA(q, z, RTPM_F(0x3f2aaaabu)); \
    float hfsq = 0.5f * f * f; \
    float w = RTPM_FMA(z, q, hfsq); \
    float c = RTPM_FMA(-s, w, hfsq); \
    return f - c; \
} \
 \
RTPM_FN float rtpm_log_n(float x) { \
    if (RTPM_ISNAN(x) || x < 0.0f) return RTPM_NAN; \
    if (x == 0.0f) return -RTPM_INF; \
    if (RTPM_ISINF(x)) return x; \
    rtpm_split s = rtpm_split_of(x); \
    float m = s.m; \
    rtpm_i32 e = s.e; \
    if (m > RTPM_F(0x3fb504f3u)) { \
        m = m * 0.5f; \
        e = e + 1; \
    } \
    float l = rtpm_log1p_reduced(m - 1.0f); \
    float k = (float)e; \
    float lo = RTPM_FMA(k, RTPM_F(0x35bfbe8eu), l); \
    return RTPM_FMA(k, RTPM_F(0x3f317200u), lo); \
} \
RTPM_FN float rtpm_log(float x) { return rtpm_ftz(rtpm_log_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_log1p_n(float u) { \
    if (RTPM_ISNAN(u) || u < -1.0f) return RTPM_NAN; \
    if (u == -1.0f) return -RTPM_INF; \
    if (RTPM_ISINF(u)) return u; \
    float v = 1.0f + u; \
    if (v == 1.0f) return u; \
    float c = u - (v - 1.0f); \
    return RTPM_FMA(c, rtpm_recip(v), rtpm_log(v)); \
} \
RTPM_FN float rtpm_log1p(float x) { return rtpm_ftz(rtpm_log1p_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_sigmoid_n(float x) { \
    if (RTPM_ISNAN(x)) return x; \
    if (x >= 0.0f) return rtpm_recip(1.0f + rtpm_exp(-x)); \
    float e = rtpm_exp(x); \
    return e * rtpm_recip(1.0f + e); \
} \
RTPM_FN float rtpm_sigmoid(float x) { return rtpm_ftz(rtpm_sigmoid_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_silu_n(float x) { \
    if (RTPM_ISNAN(x)) return x; \
    if (x < -64.0f) { \
        if (x < RTPM_F(0xc2cff1b4u)) return -0.0f; \
        rtpm_parts e = rtpm_exp_parts(x); \
        return rtpm_scale2(x * e.p, e.k); \
    } \
    return rtpm_mul_low(x, rtpm_sigmoid(x)); \
} \
RTPM_FN float rtpm_silu(float x) { return rtpm_ftz(rtpm_silu_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_softplus_n(float x) { \
    if (RTPM_ISNAN(x)) return x; \
    float m = x > 0.0f ? x : 0.0f; \
    return m + rtpm_log1p(rtpm_exp(-(x < 0.0f ? -x : x))); \
} \
RTPM_FN float rtpm_softplus(float x) { return rtpm_ftz(rtpm_softplus_n(rtpm_ftz(x))); } \
 \
RTPM_FN float rtpm_bf16_f(rtpm_u16 b) { return rtpm_ftz(RTPM_F(((rtpm_u32)b) << 16)); } \
 \
RTPM_FN rtpm_u16 rtpm_bf16(float x) { \
    if (RTPM_ISNAN(x)) return (rtpm_u16)0x7fc0u; \
    rtpm_u32 b = RTPM_BITS(rtpm_ftz(x)); \
    b = b + 0x7fffu + ((b >> 16) & 1u); \
    return (rtpm_u16)(b >> 16); \
} \
 \
RTPM_FN rtpm_u16 rtpm_silu_bf16(rtpm_u16 x) { \
    float f = rtpm_bf16_f(x); \
    float s = rtpm_bf16_f(rtpm_bf16(rtpm_sigmoid(f))); \
    return rtpm_bf16(f * s); \
} \
 \
RTPM_FN rtpm_u16 rtpm_swiglu_bf16(rtpm_u16 x, rtpm_u16 y) { \
    return rtpm_bf16(rtpm_bf16_f(rtpm_silu_bf16(x)) * rtpm_bf16_f(y)); \
} \
 \
RTPM_FN rtpm_u16 rtpm_sig_mul_bf16(rtpm_u16 x, rtpm_u16 y) { \
    float s = rtpm_bf16_f(rtpm_bf16(rtpm_sigmoid(rtpm_bf16_f(y)))); \
    return rtpm_bf16(rtpm_bf16_f(x) * s); \
} \
 \
struct rtpm_gate { \
    float g; \
    rtpm_u16 beta; \
}; \
 \
RTPM_FN rtpm_gate rtpm_gd_gate(rtpm_u16 a, rtpm_u16 b, float dt_bias, float a_log) { \
    float sp = rtpm_softplus(rtpm_bf16_f(a) + dt_bias); \
    rtpm_gate out; \
    out.g = rtpm_exp(-(rtpm_exp(a_log) * sp)); \
    out.beta = rtpm_bf16(rtpm_sigmoid(rtpm_bf16_f(b))); \
    return out; \
} \
)

#define RTPM_EMIT_CODE(...) __VA_ARGS__
#define RTPM_EMIT_TEXT(...) #__VA_ARGS__

RTPM_SOURCE(RTPM_EMIT_CODE)

// The functions as Metal text, to put in a kernel's header.
inline const char* rtpm_metal_header() {
    static const char* text = RTPM_METAL_PRELUDE RTPM_SOURCE(RTPM_EMIT_TEXT);
    return text;
}

// The same macros for CUDA (NVRTC through mx::fast::cuda_kernel, rt_mlx_kernel.h): bit casts by intrinsic, the one
// fused multiply-add by __fmaf_rn. MLX compiles with --device-as-default-execution-space, so `inline` functions are
// device functions.
#define RTPM_CUDA_PRELUDE                                                                                    \
    "#define RTPM_FN inline\n"                                                                               \
    "typedef unsigned int rtpm_u32;\n"                                                                       \
    "typedef int rtpm_i32;\n"                                                                                \
    "typedef unsigned short rtpm_u16;\n"                                                                     \
    "#define RTPM_F(bits) __uint_as_float((rtpm_u32)(bits))\n"                                               \
    "#define RTPM_BITS(x) __float_as_uint(x)\n"                                                              \
    "#define RTPM_FMA(a, b, c) __fmaf_rn((float)(a), (float)(b), (float)(c))\n"                              \
    "#define RTPM_ISNAN(x) isnan(x)\n"                                                                       \
    "#define RTPM_ISINF(x) isinf(x)\n"                                                                       \
    "#define RTPM_INF RTPM_F(0x7f800000u)\n"                                                                 \
    "#define RTPM_NAN RTPM_F(0x7fc00000u)\n"

// The functions as CUDA text.
inline const char* rtpm_cuda_header() {
    static const char* text = RTPM_CUDA_PRELUDE RTPM_SOURCE(RTPM_EMIT_TEXT);
    return text;
}

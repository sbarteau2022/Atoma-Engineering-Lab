// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R and FX-A,
// with the FX KV pages). No source counterpart. PROPOSED.
//
// Fixed-point RoPE and attention (Softermax form), integer only, as shared text (C++ twin and Metal), and the C++
// twin built from it. The twin is model-agnostic: head_dim, rope_dims, the pair layout, theta, attn_scale, q_heads
// and kv_heads are parameters; nothing about Qwen3.5 is a constant here. Qwen3.5 (rt_mlx_model_executor.cpp
// attention()): q/k RMSNorm per head (FX-2's fx_norm), then half-split RoPE on the first rope_dims of each head
// (mx::fast::rope traditional=false: pairs (i, i + rope_dims/2), inv_freq_i = theta^(-2i/rope_dims)), GQA with
// q_heads/kv_heads query heads per KV head, scaled dot-product attention with attn_scale, and the output gate
// sigmoid(g) * y before o_proj.
//
// FX-R, RoPE (fx_rope). Each pair (x0, x1) of a head becomes x0 c - x1 s, x0 s + x1 c with c, s = cos, sin of the
// angle at 2^60 (rt_fx_trig.h: the angle pos * ift is exact, reduced modulo a turn exactly, rounded to even onto
// 2^-60 half turns; the ported CORDIC gives s and c). The products are exact in 128 bits; each output element is
// rounded once, ties to even, onto the grid that puts the head vector's largest magnitude at bit 29. ift comes from
// the frozen tables (rt_fx_tables.h); a (theta, rope_dims) pair that is not frozen is refused by name.
//
// FX-A, attention (fx_smx_*, fx_attention). For one query head and keys t:
//  1. The score dot_t = q . k_t is an exact 128-bit sum (|m| < 2^31, head_dim <= 512: below 2^71).
//  2. The scale is frozen at load from attn_scale's float32 bits: C = attn_scale * log2(e) as a 52-bit integer
//     C 2^eC (the float's 24-bit significand times round(log2(e) 2^62), rounded to even once to 52 bits).
//  3. u_t = dot_t C 2^(qe + ke_t + eC) is the score in base 2, rounded to even once onto Q32.32 and saturated to
//     |u| <= 2^30 (beyond any real score; listed).
//  4. Softermax: the weight 2^(u_t - M) for an integer M splits into a table part and a shift. With fu = floor(u_t)
//     and the fraction f, 2^u = E_t 2^(fu - 62), E_t = rtfx_exp2_frac(f) in [2^62, 2^63) (FX-0's table and
//     polynomial), rounded to even onto 40 bits: E'_t = round(E_t / 2^23) in [2^39, 2^40]. E'_t depends on u_t's
//     fraction alone, never on the running maximum, so rescaling for a new maximum is a shift, never a new lookup.
//  5. Every sum is exact. Z = sum E'_t 2^fu_t and N_j = sum E'_t vm_tj 2^(fu_t + ve_t) are kept in buckets of 32
//     binades: a term whose binade b (fu for Z, fu + ve for N) lies in bucket k = floor(b / 32) is the exact integer
//     E'_t (vm_tj) 2^(b - 32k) added to bucket k. Three buckets are kept, K, K-1 and K-2, where K is the largest
//     bucket any term reached (the running maximum, an integer). A rise of K renames buckets (a power-of-two shift
//     of 32 binades per step) and drops those below K-2: a term more than 64 binades below the largest is zero.
//     The kept set and every bucket are functions of the whole set of keys, not of their order or grouping, so any
//     chunking merged in any order gives the same bits (split-invariance; test_fx_attn checks it). A V row whose
//     mantissas are all zero adds nothing to N and does not move N's maximum.
//  6. Finish: N_j = A_j 2^(32(KN - 2)), Z = B 2^(32(KZ - 2)) with A_j, B exact 192-bit integers. A_j is rounded to
//     even onto 126 significant bits and B onto 62 (no rounding when they are narrower). Then one integer division
//     per output element, Q_j = floor(A'_j 2^L / B') with its remainder kept as a sticky bit, and one rounding to
//     even of that exact quotient onto the grid that puts the head's largest |y_j| at bit 29.
//  The output gate (fx_attn_gate): y_i sigmoid(g_i) with FX-2's rtfx_sigmoid62 (|error| < 2^-34) as an exact
//  128-bit product, rounded to even once onto the grid that puts the vector's largest magnitude at bit 29.
//
// The FX KV page (FxKvLayout). A row is head_dim int32 mantissas followed by one int32 exponent (RTFX_BAD for a
// non-finite row). A slot of a page holds [kv: 0 = K, 1 = V][slot in page][kv_head][head_dim + 1] words, the order
// of KvLayout (rt_internal.h) with one more word per row. Bytes per page per layer: 8 page_tokens kv_heads
// (head_dim + 1), against 4 page_tokens kv_heads head_dim for bf16: 2 + 2/head_dim times (POOL-FLUX, PR 119).
// K is stored after RoPE.
//
// RTFX_BAD (an exponent of INT32_MIN, mantissas zero) marks a vector made from a non-finite input; it propagates:
// a BAD query head, or a BAD K or V row of a KV head, makes that head's output BAD; a BAD gate or head makes the
// gated vector BAD.
#pragma once

#include "rt_fx_ops.h"
#include "rt_fx_trig.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifndef RTFX_BAD
#define RTFX_BAD (-2147483647 - 1)
#endif

// clang-format off
#define RTFXA_SOURCE(EMIT) EMIT( \
struct rtfx_u192 { rtfx_u64 lo; rtfx_u64 mid; rtfx_u64 hi; }; \
 \
RTFX_FN rtfx_u192 rtfx_mk192(rtfx_u64 hi, rtfx_u64 mid, rtfx_u64 lo) { \
    rtfx_u192 r; r.lo = lo; r.mid = mid; r.hi = hi; return r; \
} \
RTFX_FN rtfx_u192 rtfx_s192_from128(rtfx_u128 v, rtfx_i32 limbs32) { \
    rtfx_u64 ext = rtfx_is_neg(v) ? ~((rtfx_u64)0) : (rtfx_u64)0; \
    if (limbs32 == 0) return rtfx_mk192(ext, v.hi, v.lo); \
    if (limbs32 == 1) return rtfx_mk192((ext << 32) | (v.hi >> 32), (v.hi << 32) | (v.lo >> 32), v.lo << 32); \
    return rtfx_mk192(v.hi, v.lo, 0); \
} \
RTFX_FN rtfx_u192 rtfx_add192(rtfx_u192 a, rtfx_u192 b) { \
    rtfx_u64 lo = a.lo + b.lo; \
    rtfx_u64 c0 = lo < a.lo ? (rtfx_u64)1 : (rtfx_u64)0; \
    rtfx_u64 m1 = a.mid + b.mid; \
    rtfx_u64 c1 = m1 < a.mid ? (rtfx_u64)1 : (rtfx_u64)0; \
    rtfx_u64 mid = m1 + c0; \
    c1 += mid < m1 ? (rtfx_u64)1 : (rtfx_u64)0; \
    return rtfx_mk192(a.hi + b.hi + c1, mid, lo); \
} \
RTFX_FN bool rtfx_is_neg192(rtfx_u192 a) { return (a.hi >> 63) != (rtfx_u64)0; } \
RTFX_FN rtfx_u192 rtfx_neg192(rtfx_u192 a) { return rtfx_add192(rtfx_mk192(~a.hi, ~a.mid, ~a.lo), rtfx_mk192(0, 0, 1)); } \
RTFX_FN rtfx_u64 rtfx_word192(rtfx_u192 a, rtfx_i32 i) { return i == 0 ? a.lo : (i == 1 ? a.mid : (i == 2 ? a.hi : (rtfx_u64)0)); } \
RTFX_FN rtfx_i32 rtfx_msb192(rtfx_u192 a) { \
    if (a.hi != (rtfx_u64)0) return 128 + rtfx_msb64(a.hi); \
    if (a.mid != (rtfx_u64)0) return 64 + rtfx_msb64(a.mid); \
    return rtfx_msb64(a.lo); \
} \
RTFX_FN rtfx_u192 rtfx_shr192(rtfx_u192 a, rtfx_i32 s) { \
    if (s <= 0) return a; \
    if (s >= 192) return rtfx_mk192(0, 0, 0); \
    rtfx_i32 w = s >> 6; \
    rtfx_i32 r = s & 63; \
    rtfx_u64 o[3]; \
    for (rtfx_i32 i = 0; i < 3; ++i) { \
        rtfx_u64 lo = rtfx_word192(a, i + w); \
        rtfx_u64 hi = rtfx_word192(a, i + w + 1); \
        o[i] = r == 0 ? lo : ((lo >> (rtfx_u64)r) | (hi << (rtfx_u64)(64 - r))); \
    } \
    return rtfx_mk192(o[2], o[1], o[0]); \
} \
RTFX_FN bool rtfx_bit192(rtfx_u192 a, rtfx_i32 b) { \
    if (b < 0 || b >= 192) return false; \
    return ((rtfx_word192(a, b >> 6) >> (rtfx_u64)(b & 63)) & (rtfx_u64)1) != (rtfx_u64)0; \
} \
RTFX_FN bool rtfx_low_nonzero192(rtfx_u192 a, rtfx_i32 b) { \
    for (rtfx_i32 i = 0; i < 3; ++i) { \
        rtfx_i32 base = 64 * i; \
        if (b <= base) return false; \
        rtfx_u64 w = rtfx_word192(a, i); \
        if (b - base < 64) w &= (((rtfx_u64)1) << (rtfx_u64)(b - base)) - (rtfx_u64)1; \
        if (w != (rtfx_u64)0) return true; \
    } \
    return false; \
} \
RTFX_FN rtfx_u128 rtfx_round192(rtfx_u192 mag, rtfx_i32 keep, thread_or_host_i32 out_shift) { \
    rtfx_i32 s = rtfx_msb192(mag) - keep + 1; \
    if (s <= 0) { *out_shift = 0; return rtfx_mk(mag.mid, mag.lo); } \
    rtfx_u192 q = rtfx_shr192(mag, s); \
    bool rbit = rtfx_bit192(mag, s - 1); \
    bool sticky = rtfx_low_nonzero192(mag, s - 1); \
    rtfx_u128 r = rtfx_mk(q.mid, q.lo); \
    if (rbit && (sticky || (r.lo & (rtfx_u64)1) != (rtfx_u64)0)) r = rtfx_add(r, rtfx_mk(0, 1)); \
    *out_shift = s; \
    return r; \
} \
RTFX_FN rtfx_i64 rtfx_attn_u(rtfx_u128 dot, rtfx_u64 C, rtfx_i32 sh) { \
    rtfx_i64 lim = ((rtfx_i64)1) << 62; \
    if (dot.hi == (rtfx_u64)0 && dot.lo == (rtfx_u64)0) return 0; \
    bool neg = rtfx_is_neg(dot); \
    rtfx_u128 p = rtfx_mul128_lo(neg ? rtfx_neg(dot) : dot, rtfx_mk(0, C)); \
    rtfx_i64 v = 0; \
    if (sh >= 0) { \
        if (rtfx_msb128(p) + sh > 62) v = lim; \
        else { rtfx_u64 w = rtfx_shl(p, sh).lo; v = w > (rtfx_u64)lim ? lim : (rtfx_i64)w; } \
    } else { \
        rtfx_u128 q = rtfx_rne_sar128(p, -sh); \
        v = (q.hi != (rtfx_u64)0 || q.lo > (rtfx_u64)lim) ? lim : (rtfx_i64)q.lo; \
    } \
    return neg ? -v : v; \
} \
RTFX_FN rtfx_u64 rtfx_attn_w40(rtfx_i64 u) { \
    return (rtfx_u64)rtfx_rne_sar64((rtfx_i64)rtfx_exp2_frac((rtfx_u32)((rtfx_u64)u & (rtfx_u64)0xffffffffu)), 23); \
} \
RTFX_FN void rtfx_smx_rebase(thread_or_host_u128 b, rtfx_i64 d) { \
    if (d <= 0) return; \
    for (rtfx_i32 i = 2; i >= 0; --i) b[i] = (rtfx_i64)i >= d ? b[i - (rtfx_i32)d] : rtfx_mk(0, 0); \
} \
RTFX_FN void rtfx_smx_put(thread_or_host_u128 b, rtfx_i64 d, rtfx_u128 t) { \
    if (d >= 0 && d <= 2) b[d] = rtfx_add(b[d], t); \
} \
RTFX_FN rtfx_u192 rtfx_smx_sum(rtfx_u128 b0, rtfx_u128 b1, rtfx_u128 b2) { \
    return rtfx_add192(rtfx_add192(rtfx_s192_from128(b0, 2), rtfx_s192_from128(b1, 1)), rtfx_s192_from128(b2, 0)); \
} \
RTFX_FN rtfx_u64 rtfx_rne_sticky(rtfx_u128 q, bool sticky, rtfx_i32 s) { \
    if (s <= 0) return rtfx_shl(q, -s).lo; \
    if (s >= 128) return 0; \
    rtfx_u128 t = rtfx_shr(q, s); \
    rtfx_u128 rem = rtfx_sub(q, rtfx_shl(t, s)); \
    rtfx_u128 tie = rtfx_shl(rtfx_mk(0, 1), s - 1); \
    bool up = rtfx_lt(tie, rem) || (rtfx_eq(rem, tie) && (sticky || (t.lo & (rtfx_u64)1) != (rtfx_u64)0)); \
    return up ? t.lo + (rtfx_u64)1 : t.lo; \
} \
)
// clang-format on

#define thread_or_host_i32 rtfx_i32*
#define thread_or_host_u128 rtfx_u128*
RTFXA_SOURCE(RTFX_EMIT_CODE)
#undef thread_or_host_u128
#undef thread_or_host_i32

// The functions as Metal text, after rtfx_metal_header(), rtfxo_metal_header() and rtfxt_metal_header(). The
// bucket arrays are thread arrays.
inline const char* rtfxa_metal_header() {
    static const char* text = "#define thread_or_host_u128 thread rtfx_u128*\n" RTFXA_SOURCE(RTFX_EMIT_TEXT) "\n";
    return text;
}
inline const char* rtfxa_source_text() {
    static const char* text = RTFXA_SOURCE(RTFX_EMIT_TEXT);
    return text;
}

namespace rt {

constexpr int kFxAttnMaxHeadDim = 512;           // |q . k| < 2^71: the score stays exact in 128 bits
constexpr long long kFxAttnMaxCtx = 1ll << 24;   // a bucket of N stays below 2^126
constexpr rtfx_i64 kFxSmxEmpty = INT64_MIN;      // the maximum of a state that has seen no term

// ---- FX-R ------------------------------------------------------------------------------------------------------

// A float32's bits as a positive integer theta, or a refusal naming the value.
inline std::string fx_rope_theta(rtfx_u32 bits, rtfx_u64* theta) {
    const rtfx_u32 be = (bits >> 23) & 0xffu;
    if ((bits >> 31) != 0 || be == 0 || be == 255)
        return "rope theta (float bits " + std::to_string(bits) + ") is not a positive finite normal float";
    const rtfx_i32 e = rtfx_i32(be) - 150;  // value = sig * 2^e
    const rtfx_u64 sig = (1u << 23) | (bits & 0x7fffffu);
    if (e >= 0) {
        if (e > 39) return "rope theta is above 2^63";
        *theta = sig << e;
        return "";
    }
    if (e <= -24 || (sig & ((rtfx_u64(1) << (-e)) - 1)) != 0)
        return "rope theta (float bits " + std::to_string(bits) + ") is not an integer; only integer thetas are frozen";
    *theta = sig >> (-e);
    return "";
}

// The frozen inverse frequencies of (theta, rope_dims), or a refusal naming the pair and the frozen pairs.
inline std::string fx_rope_table(rtfx_u64 theta, int rope_dims, const rtfx_u64** ift) {
    static const rtfx_u64 thetas[RTFX_ROPE_CONFIGS] = {RTFX_ROPE_THETA_VALUES};
    static const int dims[RTFX_ROPE_CONFIGS] = {RTFX_ROPE_DIMS_VALUES};
    static const int offs[RTFX_ROPE_CONFIGS] = {RTFX_ROPE_OFFSET_VALUES};
    static const rtfx_u64 vals[RTFX_ROPE_IFT_COUNT] = {RTFX_ROPE_IFT_VALUES};
    std::string frozen;
    for (int c = 0; c < RTFX_ROPE_CONFIGS; ++c) {
        if (thetas[c] == theta && dims[c] == rope_dims) {
            *ift = vals + offs[c];
            return "";
        }
        frozen += (c ? ", (" : "(") + std::to_string(thetas[c]) + ", " + std::to_string(dims[c]) + ")";
    }
    return "rope (theta " + std::to_string(theta) + ", rope_dims " + std::to_string(rope_dims) +
           ") has no frozen inverse-frequency table (frozen: " + frozen +
           "); add it to scripts/fx/gen_fx_tables.py and record the new digest";
}

struct FxRope {
    int head_dim = 0;
    int rope_dims = 0;
    bool interleaved = false;  // false: pairs (i, i + rope_dims/2) (mx::fast::rope traditional=false); true: (2i, 2i+1)
    const rtfx_u64* ift = nullptr;
};

// The RoPE of one layer, or a refusal naming the hole.
inline std::string fx_rope_spec(int head_dim, int rope_dims, bool interleaved, rtfx_u32 theta_f32_bits, FxRope& out) {
    if (head_dim <= 0 || head_dim > kFxAttnMaxHeadDim)
        return "rope head_dim " + std::to_string(head_dim) + " is not in 1.." + std::to_string(kFxAttnMaxHeadDim);
    if (rope_dims <= 0 || rope_dims % 2 != 0 || rope_dims > head_dim)
        return "rope_dims " + std::to_string(rope_dims) + " is not even, positive and at most head_dim " +
               std::to_string(head_dim);
    rtfx_u64 theta = 0;
    std::string why = fx_rope_theta(theta_f32_bits, &theta);
    if (!why.empty()) return why;
    const rtfx_u64* ift = nullptr;
    why = fx_rope_table(theta, rope_dims, &ift);
    if (!why.empty()) return why;
    out.head_dim = head_dim;
    out.rope_dims = rope_dims;
    out.interleaved = interleaved;
    out.ift = ift;
    return "";
}

// RoPE of one head vector (xm[head_dim] 2^xe) at position pos onto ym[head_dim] 2^ye, its top bit at 29 (30 after a
// carry). One rounding per element; the dims past rope_dims pass through (exact unless the grid moved).
inline void fx_rope(const FxRope& r, const rtfx_i32* xm, rtfx_i32 xe, rtfx_u32 pos, rtfx_i32* ym, rtfx_i32* ye) {
    const int D = r.head_dim, h = r.rope_dims / 2;
    if (xe == RTFX_BAD) {
        std::fill(ym, ym + D, 0);
        *ye = RTFX_BAD;
        return;
    }
    std::vector<rtfx_u128> P(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) P[static_cast<size_t>(i)] = rtfx_shl(rtfx_from_i64(xm[i]), 60);
    for (int i = 0; i < h; ++i) {
        const int a = r.interleaved ? 2 * i : i, b = r.interleaved ? 2 * i + 1 : i + h;
        rtfx_i64 s = 0, c = 0;
        rtfx_sincos_pi60(rtfx_rope_z60(pos, r.ift[i]), &s, &c);
        P[static_cast<size_t>(a)] = rtfx_sub(rtfx_mul_i64(xm[a], c), rtfx_mul_i64(xm[b], s));
        P[static_cast<size_t>(b)] = rtfx_add(rtfx_mul_i64(xm[a], s), rtfx_mul_i64(xm[b], c));
    }
    rtfx_i32 msb = -1;
    for (const rtfx_u128& p : P) msb = std::max(msb, rtfx_msb128(rtfx_abs128(p)));
    if (msb < 0) {
        std::fill(ym, ym + D, 0);
        *ye = xe;
        return;
    }
    const rtfx_i32 sft = msb - 29;  // the grid 2^(xe - 60 + sft)
    for (int i = 0; i < D; ++i) ym[i] = rtfx_i32(rtfx_round_onto(P[static_cast<size_t>(i)], sft));
    *ye = xe - 60 + sft;
}

// ---- FX-A ------------------------------------------------------------------------------------------------------

// attn_scale * log2(e) as C 2^eC with C of 52 bits, frozen at load.
struct FxAttnScale {
    rtfx_u64 C = 0;
    rtfx_i32 eC = 0;
};

// The frozen scale from attn_scale's float32 bits, or a refusal naming the value.
inline std::string fx_attn_scale(rtfx_u32 bits, FxAttnScale& out) {
    const rtfx_u32 be = (bits >> 23) & 0xffu;
    if ((bits >> 31) != 0 || be == 0 || be == 255)
        return "attn_scale bits " + std::to_string(bits) + " are not a positive finite normal float";
    const rtfx_u64 sig = (1u << 23) | (bits & 0x7fffffu);
    const rtfx_u128 P = rtfx_mul_u64(sig, 0x5c551d94ae0bf85eull);  // sig * round(log2(e) 2^62), below 2^87
    const rtfx_i32 s = rtfx_msb128(P) - 51;
    out.C = rtfx_rne_sar128(P, s).lo;  // in [2^51, 2^52]
    out.eC = rtfx_i32(be) - 150 - 62 + s;
    return "";
}

// The attention's shape, or a refusal naming the hole.
inline std::string fx_attn_refusal(int q_heads, int kv_heads, int head_dim, long long n_ctx) {
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0)
        return "q_heads " + std::to_string(q_heads) + " is not a positive multiple of kv_heads " +
               std::to_string(kv_heads);
    if (head_dim <= 0 || head_dim > kFxAttnMaxHeadDim)
        return "head_dim " + std::to_string(head_dim) + " is not in 1.." + std::to_string(kFxAttnMaxHeadDim) +
               " (the exact score bound)";
    if (n_ctx <= 0) return "attention over " + std::to_string(n_ctx) + " keys (at least one is needed)";
    if (n_ctx >= kFxAttnMaxCtx)
        return "attention over " + std::to_string(n_ctx) + " keys, at or above the exact-sum bound 2^24";
    return "";
}

// The base-2 score u (Q32.32) of q (qm 2^qe) against one key row (km 2^ke): one rounding.
inline rtfx_i64 fx_attn_score(const rtfx_i32* qm, rtfx_i32 qe, const rtfx_i32* km, rtfx_i32 ke, int D,
                              const FxAttnScale& sc) {
    rtfx_u128 dot = rtfx_mk(0, 0);
    for (int i = 0; i < D; ++i) dot = rtfx_add(dot, rtfx_mul_i64(qm[i], km[i]));
    return rtfx_attn_u(dot, sc.C, qe + ke + sc.eC + 32);
}

// The Softermax state of one query head: three exact buckets of Z and of each N_j, and their integer maxima.
struct FxSmx {
    int dim = 0;
    bool bad = false;
    rtfx_i64 kz = kFxSmxEmpty;  // the largest bucket of Z (floor(fu / 32))
    rtfx_i64 kn = kFxSmxEmpty;  // the largest bucket of N (floor((fu + ve) / 32))
    rtfx_u128 z[3] = {rtfx_mk(0, 0), rtfx_mk(0, 0), rtfx_mk(0, 0)};
    std::vector<rtfx_u128> n;  // [dim][3]
};

inline void fx_smx_init(FxSmx& s, int dim) {
    s = FxSmx();
    s.dim = dim;
    s.n.assign(size_t(dim) * 3, rtfx_mk(0, 0));
}

// Moves a state's maximum up to k (k >= its maximum): buckets rename, the ones below k - 2 drop.
inline void fx_smx_raise(rtfx_u128* b, rtfx_i64& kmax, rtfx_i64 k) {
    if (kmax == kFxSmxEmpty) {
        kmax = k;
        return;
    }
    if (k > kmax) {
        rtfx_smx_rebase(b, k - kmax > 3 ? 3 : k - kmax);
        kmax = k;
    }
}

// Adds one key: its score u and its V row (vm[dim] 2^ve).
inline void fx_smx_add(FxSmx& s, rtfx_i64 u, const rtfx_i32* vm, rtfx_i32 ve) {
    if (ve == RTFX_BAD) s.bad = true;
    if (s.bad) return;
    const rtfx_u64 w = rtfx_attn_w40(u);
    const rtfx_i64 fu = u >> 32;
    const rtfx_i64 kz = fu >> 5;
    if (s.kz == kFxSmxEmpty || kz > s.kz) fx_smx_raise(s.z, s.kz, kz);
    rtfx_smx_put(s.z, s.kz - kz, rtfx_shl(rtfx_mk(0, w), rtfx_i32(fu & 31)));
    bool any = false;
    for (int j = 0; j < s.dim; ++j) any = any || vm[j] != 0;
    if (!any) return;
    const rtfx_i64 b = fu + ve, kn = b >> 5;
    const rtfx_i32 off = rtfx_i32(b & 31);
    if (s.kn == kFxSmxEmpty || kn > s.kn) {
        const rtfx_i64 old = s.kn;
        for (int j = 0; j < s.dim; ++j) {
            rtfx_i64 k = old;
            fx_smx_raise(&s.n[size_t(j) * 3], k, kn);
        }
        s.kn = kn;
    }
    const rtfx_i64 d = s.kn - kn;
    if (d > 2) return;
    for (int j = 0; j < s.dim; ++j)
        if (vm[j] != 0) rtfx_smx_put(&s.n[size_t(j) * 3], d, rtfx_shl(rtfx_mul_i64(rtfx_i64(w), vm[j]), off));
}

// into += from: the same buckets as one state that saw both sets of keys.
inline void fx_smx_merge(FxSmx& into, const FxSmx& from) {
    into.bad = into.bad || from.bad;
    if (into.bad) return;
    auto join = [](rtfx_u128* a, rtfx_i64& ka, const rtfx_u128* b, rtfx_i64 kb) {
        if (kb == kFxSmxEmpty) return;
        rtfx_u128 t[3] = {b[0], b[1], b[2]};
        if (ka != kFxSmxEmpty && ka > kb) rtfx_smx_rebase(t, ka - kb > 3 ? 3 : ka - kb);
        fx_smx_raise(a, ka, kb);
        for (int i = 0; i < 3; ++i) a[i] = rtfx_add(a[i], t[i]);
    };
    rtfx_i64 kz = into.kz;
    join(into.z, kz, from.z, from.kz);
    into.kz = kz;
    for (int j = 0; j < into.dim; ++j) {
        rtfx_i64 kn = into.kn;
        join(&into.n[size_t(j) * 3], kn, &from.n[size_t(j) * 3], from.kn);
        if (j + 1 == into.dim) into.kn = kn;
    }
}

// The head's output y = N / Z onto ym[dim] 2^ye (top bit at 29, or 30 after a carry), or a refusal. A BAD state
// gives ye = RTFX_BAD and zeros.
inline std::string fx_smx_finish(const FxSmx& s, rtfx_i32* ym, rtfx_i32* ye) {
    const int D = s.dim;
    if (s.bad) {
        std::fill(ym, ym + D, 0);
        *ye = RTFX_BAD;
        return "";
    }
    if (s.kz == kFxSmxEmpty) return "attention finish of a state that saw no key";
    std::fill(ym, ym + D, 0);
    if (s.kn == kFxSmxEmpty) {  // every V row was zero
        *ye = 0;
        return "";
    }
    rtfx_u192 Bw = rtfx_smx_sum(s.z[0], s.z[1], s.z[2]);  // Z's buckets are nonnegative
    rtfx_i32 sb = 0;
    const rtfx_u128 Bq = rtfx_round192(Bw, 62, &sb);
    // B' is below 2^62 or exactly 2^62 after a carry: one 64-bit divisor.
    const rtfx_u64 B = Bq.lo;
    std::vector<rtfx_u128> Q(static_cast<size_t>(D));
    std::vector<rtfx_i64> eq(static_cast<size_t>(D));
    std::vector<char> st(static_cast<size_t>(D)), neg(static_cast<size_t>(D));
    rtfx_i64 top = kFxSmxEmpty;
    for (int j = 0; j < D; ++j) {
        rtfx_u192 A = rtfx_smx_sum(s.n[size_t(j) * 3], s.n[size_t(j) * 3 + 1], s.n[size_t(j) * 3 + 2]);
        neg[size_t(j)] = rtfx_is_neg192(A);
        if (neg[size_t(j)]) A = rtfx_neg192(A);
        if (rtfx_msb192(A) < 0) {
            Q[size_t(j)] = rtfx_mk(0, 0);
            continue;
        }
        rtfx_i32 sa = 0;
        const rtfx_u128 Ar = rtfx_round192(A, 126, &sa);
        const rtfx_i32 L = 126 - rtfx_msb128(Ar);
        const rtfx_u128 num = rtfx_shl(Ar, L);
        const rtfx_u128 q = rtfx_div128(num, rtfx_mk(0, B));
        Q[size_t(j)] = q;
        st[size_t(j)] = !rtfx_eq(rtfx_mul128_lo(q, rtfx_mk(0, B)), num);
        // y_j = Q 2^e: N_j's base 2^(32(kn - 2) + sa), Z's 2^(32(kz - 2) + sb), and the L of the shifted numerator.
        eq[size_t(j)] = 32 * (s.kn - s.kz) + sa - sb - L;
        top = std::max(top, rtfx_i64(rtfx_msb128(q)) + eq[size_t(j)]);
    }
    if (top == kFxSmxEmpty) {
        *ye = 0;
        return "";
    }
    const rtfx_i64 g = top - 29;
    if (g < INT32_MIN + 1 || g > INT32_MAX)
        return "attention output exponent " + std::to_string(g) + " is outside the int32 exponent range";
    for (int j = 0; j < D; ++j) {
        if (rtfx_msb128(Q[size_t(j)]) < 0) continue;
        const rtfx_i64 sft = g - eq[size_t(j)];
        const rtfx_u64 m = rtfx_rne_sticky(Q[size_t(j)], st[size_t(j)] != 0, sft > 200 ? 200 : rtfx_i32(sft));
        ym[j] = neg[size_t(j)] ? -rtfx_i32(m) : rtfx_i32(m);
    }
    *ye = rtfx_i32(g);
    return "";
}

// ---- The FX KV page --------------------------------------------------------------------------------------------

// One layer's slot in a page of the FX KV pool, in int32 words: [kv][slot in page][kv_head][head_dim + 1].
struct FxKvLayout {
    uint32_t page_tokens = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint64_t base = 0;        // the slot's first word inside a page
    uint64_t page_words = 0;  // the stride between pages (at least base + slot_words())

    uint64_t row_words() const { return uint64_t(head_dim) + 1; }
    uint64_t slot_words() const { return 2ull * page_tokens * kv_heads * row_words(); }
    uint64_t offset(uint32_t kv, uint32_t page_slot, uint32_t head) const {
        return base + ((uint64_t(kv) * page_tokens + page_slot) * kv_heads + head) * row_words();
    }
};

// Bytes of one layer's slot in an FX KV page, and the same slot in bf16.
inline uint64_t fx_kv_slot_bytes(uint32_t page_tokens, uint32_t kv_heads, uint32_t head_dim) {
    return 4ull * 2 * page_tokens * kv_heads * (uint64_t(head_dim) + 1);
}
inline uint64_t bf16_kv_slot_bytes(uint32_t page_tokens, uint32_t kv_heads, uint32_t head_dim) {
    return 2ull * 2 * page_tokens * kv_heads * head_dim;
}

// The layout, or a refusal naming the hole.
inline std::string fx_kv_refusal(const FxKvLayout& L) {
    if (L.page_tokens == 0 || L.kv_heads == 0 || L.head_dim == 0 || L.head_dim > uint32_t(kFxAttnMaxHeadDim))
        return "fx kv layout with page_tokens " + std::to_string(L.page_tokens) + ", kv_heads " +
               std::to_string(L.kv_heads) + ", head_dim " + std::to_string(L.head_dim);
    if (L.page_words < L.base + L.slot_words())
        return "fx kv page_words " + std::to_string(L.page_words) + " is below the slot's end " +
               std::to_string(L.base + L.slot_words());
    return "";
}

// Writes one row (K or V of one token and KV head) into page `page` of the pool.
inline void fx_kv_write(rtfx_i32* pool, const FxKvLayout& L, uint32_t page, uint32_t page_slot, uint32_t kv,
                        uint32_t head, const rtfx_i32* m, rtfx_i32 e) {
    rtfx_i32* row = pool + uint64_t(page) * L.page_words + L.offset(kv, page_slot, head);
    for (uint32_t i = 0; i < L.head_dim; ++i) row[i] = e == RTFX_BAD ? 0 : m[i];
    row[L.head_dim] = e;
}

// A sequence's KV through its block table: token t is in page block_table[t / page_tokens], slot t % page_tokens.
struct FxKvView {
    const rtfx_i32* pool = nullptr;
    const uint32_t* block_table = nullptr;
    FxKvLayout L;
    const rtfx_i32* row(uint32_t kv, uint32_t t, uint32_t head) const {
        return pool + uint64_t(block_table[t / L.page_tokens]) * L.page_words + L.offset(kv, t % L.page_tokens, head);
    }
};

// Attention of one query row: qm [q_heads * head_dim] with per-head exponents qe [q_heads], over keys 0..n_ctx-1 of
// the view, onto ym [q_heads * head_dim] and ye [q_heads]. chunk = 0 runs one state over every key; chunk > 0 runs
// one state per run of `chunk` keys and merges them (the result is the same bits; the test checks every chunking).
inline std::string fx_attention(int q_heads, int kv_heads, int head_dim, const FxAttnScale& sc, const rtfx_i32* qm,
                                const rtfx_i32* qe, const FxKvView& kv, long long n_ctx, rtfx_i32* ym, rtfx_i32* ye,
                                long long chunk = 0) {
    std::string why = fx_attn_refusal(q_heads, kv_heads, head_dim, n_ctx);
    if (why.empty() && kv.L.head_dim != uint32_t(head_dim)) why = "fx kv layout head_dim differs from the attention's";
    if (why.empty() && kv.L.kv_heads != uint32_t(kv_heads)) why = "fx kv layout kv_heads differs from the attention's";
    if (why.empty()) why = fx_kv_refusal(kv.L);
    if (!why.empty()) return why;
    const int D = head_dim, per = q_heads / kv_heads;
    const long long step = chunk > 0 ? chunk : n_ctx;
    for (int h = 0; h < q_heads; ++h) {
        const uint32_t g = uint32_t(h / per);
        const rtfx_i32* q = qm + size_t(h) * D;
        FxSmx all;
        fx_smx_init(all, D);
        if (qe[h] == RTFX_BAD) all.bad = true;
        for (long long c0 = 0; c0 < n_ctx && !all.bad; c0 += step) {
            FxSmx part;
            fx_smx_init(part, D);
            for (long long t = c0; t < std::min(n_ctx, c0 + step); ++t) {
                const rtfx_i32* k = kv.row(0, uint32_t(t), g);
                const rtfx_i32* v = kv.row(1, uint32_t(t), g);
                if (k[D] == RTFX_BAD || v[D] == RTFX_BAD) {
                    part.bad = true;
                    break;
                }
                fx_smx_add(part, fx_attn_score(q, qe[h], k, k[D], D, sc), v, v[D]);
            }
            fx_smx_merge(all, part);
        }
        why = fx_smx_finish(all, ym + size_t(h) * D, ye + h);
        if (!why.empty()) return "head " + std::to_string(h) + ": " + why;
    }
    return "";
}

// The output gate: om = y * sigmoid(g) over q_heads * head_dim, y per head (ym 2^ye[h]), g one block vector (gm 2^ge),
// onto one block vector om 2^oe (top bit at 29): one exact product and one rounding per element.
inline void fx_attn_gate(const rtfx_i32* ym, const rtfx_i32* ye, int heads, int D, const rtfx_i32* gm, rtfx_i32 ge,
                         rtfx_i32* om, rtfx_i32* oe) {
    const size_t n = size_t(heads) * D;
    bool bad = ge == RTFX_BAD;
    for (int h = 0; h < heads; ++h) bad = bad || ye[h] == RTFX_BAD;
    std::fill(om, om + n, 0);
    if (bad) {
        *oe = RTFX_BAD;
        return;
    }
    std::vector<rtfx_u128> P(n);
    rtfx_i64 top = kFxSmxEmpty;
    for (size_t i = 0; i < n; ++i) {
        P[i] = rtfx_mul_i64(ym[i], rtfx_i64(rtfx_sigmoid62(gm[i], ge)));
        const rtfx_i32 b = rtfx_msb128(rtfx_abs128(P[i]));
        if (b >= 0) top = std::max(top, rtfx_i64(b) + ye[i / size_t(D)] - 62);
    }
    if (top == kFxSmxEmpty) {
        *oe = 0;
        return;
    }
    const rtfx_i64 grid = top - 29;
    for (size_t i = 0; i < n; ++i) {
        const rtfx_i64 sft = grid - (rtfx_i64(ye[i / size_t(D)]) - 62);
        om[i] = rtfx_i32(rtfx_round_onto(P[i], sft > 200 ? 200 : rtfx_i32(sft)));
    }
    *oe = rtfx_i32(grid);
}

}  // namespace rt

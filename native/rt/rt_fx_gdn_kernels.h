// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-4 (ONE_MIND.md 3.4.5.5, FX-G and the FX
// state). No source counterpart. PROPOSED.
//
// The bodies of the FX-4 Metal kernels (the fixed-point Gated DeltaNet layer), written once, as rt_fx_kernels.h's:
// each RTFXK_GDN_* macro takes an EMIT. RTFX_EMIT_TEXT gives the string rt_fx_gdn_mlx.h hands to
// mx::fast::metal_kernel; RTFX_EMIT_CODE gives the same statements as C++, which test_fx_kernels runs with one host
// thread per Metal thread and real barriers against the twin (rt_fx_gdn.h). Every per-element step calls the shared
// text (rt_fx.h, rt_fx_ops.h, rt_fx_gdn.h's RTFXG_SOURCE); a body adds only indexing, the threadgroup reductions of
// a top bit, broadcasts and the RTFX_BAD rules. As in rt_fx.h, no comment or preprocessor line sits inside a body.
//
// One call of the layer (rt_fx_gdn_mlx.h's fx_gdn) on n sequences of LT tokens each, in this order:
//  conv    one threadgroup of 256 a (segment, sequence-token): the segments are the 2 HK key-dim blocks (q then k)
//          and the HV value blocks of the cd channels. Per channel (one thread): the K taps over the window (the
//          state's history rows, then the earlier tokens of this call, then this token) with rtfx_gdn_tap, their top
//          bit, rtfx_acc_sticky onto 2^(T - 118), rtfx_gdn_c62, the SiLU product with rtfx_sigmoid62; then the
//          segment's top bit (reduction) and one rtfx_round_onto per channel onto the int64 grid (top 61).
//          Outputs c64 int64 [n, LT, cd] and ce int32 [n, LT, NS] (NS = 2 HK + HV segment exponents).
//  (norm)  FX-2's fx_norm node (RTFXK_NORM on the GPU) as the L2 norm of every q and k block: nqk int32
//          [n, LT, 2 HK, DK], nqke [n, LT, 2 HK]. Not restated here: the same node, the same twin.
//  head    one threadgroup of 256 a (value head, sequence), stepping the call's tokens in order. The state is
//          copied from S_in to S_out once, then S_out is the resident state, read and written in place for every
//          token. Per token: q times Dk^-1/2 (rq = rtfx_rsqrt(Dk, 62), the load-time integer) onto int32 (top-bit
//          reduction); thread 0 computes g (rtfx_gdn_decay) and beta (rtfx_sigmoid62) and broadcasts them; each
//          thread a row i: r_i = sum_j S_ij k_j exact, rtfx_gdn_d, the product d beta; the rows' top bit
//          (reduction) and delta onto int32; the head's top bit over every state word's two terms
//          (rtfx_gdn_word_top, reduction) and each word rounded once (rtfx_gdn_word) onto T - 59; after a device
//          barrier the readout o_i = sum_j S'_ij q_j exact, its top bit (reduction) and o onto int64 (top 61).
//          Outputs S_out int64 [n, HV, DV, DK], Se_out int32 [n, HV], o int64 [n, LT, HV, DV], oe [n, LT, HV].
//  (norm)  FX-2's fx_norm node as the gated RMSNorm of every o head with the bf16 weight: nm, ne.
//  out     one threadgroup of 256 a (sequence-token): rtfx_swiglu_elem(z, ze, nm) per element (exponent ze + ne -
//          62, ne the element's head's), written to the scratch output scr and read back by the same thread after
//          the top-bit reduction, then one rtfx_round_onto onto the int32 grid (top 29) over all HV DV outputs.
//  hist    one threadgroup of 256 a (history row, sequence): the new conv history, the last K - 1 rows of the old
//          history followed by this call's qkv rows (a BAD row's mantissas zero, its exponent RTFX_BAD).
//
// RTFX_BAD, as the twin (rt_fx_gdn.h's head comment): token t of a sequence is bad when the state it starts from
// was bad (any head's Se_in or any history exponent RTFX_BAD) or any token up to t has qkv, a or b RTFX_BAD; a bad
// token zeroes the head's state words, writes o zero with oe RTFX_BAD, and the sequence stays bad. The conv writes a
// segment zero with RTFX_BAD when its window holds a BAD row (always a bad token), so no arithmetic runs on a bad
// exponent. out gives zero and RTFX_BAD when z or any head's norm exponent is RTFX_BAD.
//
// What a body may name: its inputs and outputs (conv: qkv, qkv_e, conv_m, conv_e, conv_w, c64, ce; head: nqk, nqke,
// c64, ce, am, ae, bm, be, qkv_e, conv_e, A_m, A_e, dt_sig, dt_e, S_in, Se_in, S_out, Se_out, o, oe; out: z, ze, nm,
// ne, y, ye, scr; hist: qkv, qkv_e, conv_m, conv_e, hm, he), qkv_e_shape (LT is qkv_e_shape[1]), the template
// constants (HK, HV, DK, DV, KC the conv width, NS, CD = cd, SEG = max(DK, DV)), thread_position_in_threadgroup,
// threadgroup_position_in_grid, threadgroup_barrier, mem_flags, max, RTFX_BAD and the rtfx_ functions. No local
// variable takes a buffer's name. The threadgroup arrays are sized by DK, DV and SEG, which rt_fx_gdn_mlx.h caps at
// 256 (kFxGdnMaxHeadDim): at most 12 KiB of threadgroup memory a kernel.
#pragma once

#include "rt_fx_gdn.h"

#define RTFXK_GDN_CONV(EMIT) \
    EMIT(  const uint sg = threadgroup_position_in_grid.x; \
  const uint row = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const int LT = qkv_e_shape[1]; \
  const uint sq = row / uint(LT); \
  const int tok = int(row % uint(LT)); \
  const uint off = sg < uint(2 * HK) ? sg * uint(DK) : uint(2 * HK * DK) + (sg - uint(2 * HK)) * uint(DV); \
  const uint len = sg < uint(2 * HK) ? uint(DK) : uint(DV); \
  threadgroup rtfx_u64 p_lo[SEG]; \
  threadgroup rtfx_u64 p_hi[SEG]; \
  threadgroup int p_e[SEG]; \
  threadgroup int red_top[256]; \
  bool wbad = false; \
  for (int j = 0; j < KC; ++j) { \
    const int pos = tok + j; \
    const int ex = pos < KC - 1 ? conv_e[sq * uint(KC - 1) + uint(pos)] : qkv_e[sq * uint(LT) + uint(pos - (KC - 1))]; \
    if (ex == RTFX_BAD) wbad = true; \
  } \
  int top = -1000000; \
  for (uint i = t; i < len; i += 256) { \
    const uint c = off + i; \
    rtfx_u128 p = rtfx_mk(0, 0); \
    int pe = 0; \
    if (!wbad) { \
      int T = -1000000; \
      for (int j = 0; j < KC; ++j) { \
        const int pos = tok + j; \
        const int xm = pos < KC - 1 ? conv_m[(sq * uint(KC - 1) + uint(pos)) * uint(CD) + c] \
                                    : qkv[(sq * uint(LT) + uint(pos - (KC - 1))) * uint(CD) + c]; \
        const int xe = pos < KC - 1 ? conv_e[sq * uint(KC - 1) + uint(pos)] : qkv_e[sq * uint(LT) + uint(pos - (KC - 1))]; \
        const rtfx_u16 w = conv_w[c * uint(KC) + uint(j)]; \
        T = max(T, rtfx_top128(rtfx_gdn_tap(w, xm), rtfx_bf16_exp(w) + xe)); \
      } \
      if (T != -1000000) { \
        const int W = T - 118; \
        rtfx_u128 sum = rtfx_mk(0, 0); \
        int sticky = 0; \
        for (int j = 0; j < KC; ++j) { \
          const int pos = tok + j; \
          const int xm = pos < KC - 1 ? conv_m[(sq * uint(KC - 1) + uint(pos)) * uint(CD) + c] \
                                      : qkv[(sq * uint(LT) + uint(pos - (KC - 1))) * uint(CD) + c]; \
          const int xe = pos < KC - 1 ? conv_e[sq * uint(KC - 1) + uint(pos)] : qkv_e[sq * uint(LT) + uint(pos - (KC - 1))]; \
          const rtfx_u16 w = conv_w[c * uint(KC) + uint(j)]; \
          sum = rtfx_acc_sticky(sum, rtfx_gdn_tap(w, xm), rtfx_bf16_exp(w) + xe, W, &sticky); \
        } \
        int Ce = W; \
        const rtfx_i64 C = rtfx_gdn_c62(sum, sticky, W, &Ce); \
        p = rtfx_mul_i64(C, (rtfx_i64)rtfx_sigmoid62(C, Ce)); \
        pe = Ce - 62; \
      } \
    } \
    p_lo[i] = p.lo; \
    p_hi[i] = p.hi; \
    p_e[i] = pe; \
    top = max(top, rtfx_top128(p, pe)); \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const bool none = wbad || top == -1000000; \
  const int grid = top - 61; \
  for (uint i = t; i < len; i += 256) \
    c64[row * uint(CD) + off + i] = none ? (rtfx_i64)0 : rtfx_round_onto(rtfx_mk(p_hi[i], p_lo[i]), grid - p_e[i]); \
  if (t == 0) ce[row * uint(NS) + sg] = wbad ? RTFX_BAD : (top == -1000000 ? 0 : grid);)

#define RTFXK_GDN_HEAD(EMIT) \
    EMIT(  const uint h = threadgroup_position_in_grid.x; \
  const uint sq = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const int LT = qkv_e_shape[1]; \
  const uint kh = h / uint(HV / HK); \
  const uint nw = uint(DV) * uint(DK); \
  const uint sb = (sq * uint(HV) + h) * nw; \
  threadgroup int qq[DK]; \
  threadgroup int kk[DK]; \
  threadgroup rtfx_u64 p_lo[DV]; \
  threadgroup rtfx_u64 p_hi[DV]; \
  threadgroup int p_e[DV]; \
  threadgroup rtfx_i64 dl[DV]; \
  threadgroup int red_top[256]; \
  threadgroup rtfx_u64 bc_u[3]; \
  threadgroup int bc_i[1]; \
  bool bad = false; \
  for (int hh = 0; hh < HV; ++hh) \
    if (Se_in[sq * uint(HV) + uint(hh)] == RTFX_BAD) bad = true; \
  for (int j = 0; j < KC - 1; ++j) \
    if (conv_e[sq * uint(KC - 1) + uint(j)] == RTFX_BAD) bad = true; \
  int eS = bad ? 0 : Se_in[sq * uint(HV) + h]; \
  for (uint w = t; w < nw; w += 256) S_out[sb + w] = bad ? (rtfx_i64)0 : S_in[sb + w]; \
  if (t == 0) bc_u[2] = rtfx_rsqrt(rtfx_mk(0, (rtfx_u64)DK), 62); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  const rtfx_u64 rq = bc_u[2]; \
  for (int tok = 0; tok < LT; ++tok) { \
    threadgroup_barrier(mem_flags::mem_device); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const uint row = sq * uint(LT) + uint(tok); \
    const uint ob = (row * uint(HV) + h) * uint(DV); \
    if (qkv_e[row] == RTFX_BAD || ae[row] == RTFX_BAD || be[row] == RTFX_BAD) bad = true; \
    if (bad) { \
      for (uint w = t; w < nw; w += 256) S_out[sb + w] = 0; \
      for (uint i = t; i < uint(DV); i += 256) o[ob + i] = 0; \
      if (t == 0) oe[row * uint(HV) + h] = RTFX_BAD; \
      continue; \
    } \
    const uint qb = (row * uint(2 * HK) + kh) * uint(DK); \
    const uint kb = (row * uint(2 * HK) + uint(HK) + kh) * uint(DK); \
    const int nqe = nqke[row * uint(2 * HK) + kh]; \
    const int ke = nqke[row * uint(2 * HK) + uint(HK) + kh]; \
    int top = -1000000; \
    for (uint j = t; j < uint(DK); j += 256) { \
      kk[j] = nqk[kb + j]; \
      top = max(top, rtfx_top128(rtfx_mul_i64(nqk[qb + j], (rtfx_i64)rq), nqe - 62)); \
    } \
    red_top[t] = top; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint s = 128; s > 0; s >>= 1) { \
      if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    top = red_top[0]; \
    const int qe = top == -1000000 ? 0 : top - 29; \
    for (uint j = t; j < uint(DK); j += 256) \
      qq[j] = top == -1000000 ? 0 : (int)rtfx_round_onto(rtfx_mul_i64(nqk[qb + j], (rtfx_i64)rq), qe - (nqe - 62)); \
    if (t == 0) { \
      int gx = 0; \
      bc_u[0] = rtfx_gdn_decay(am[row * uint(HV) + h], ae[row], dt_sig[h], dt_e[h], A_m[h], A_e[h], &gx); \
      bc_u[1] = rtfx_sigmoid62(bm[row * uint(HV) + h], be[row]); \
      bc_i[0] = gx; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const rtfx_u64 G = bc_u[0]; \
    const rtfx_u64 beta = bc_u[1]; \
    const int ge = bc_i[0]; \
    const int ve = ce[row * uint(NS) + uint(2 * HK) + h]; \
    const uint vb = row * uint(CD) + uint(2 * HK * DK) + h * uint(DV); \
    top = -1000000; \
    for (uint i = t; i < uint(DV); i += 256) { \
      rtfx_u128 r = rtfx_mk(0, 0); \
      for (int j = 0; j < DK; ++j) r = rtfx_add(r, rtfx_mul_i64(S_out[sb + i * uint(DK) + uint(j)], (rtfx_i64)kk[j])); \
      int yd = 0; \
      const rtfx_i64 d = rtfx_gdn_d(r, eS + ke, c64[vb + i], ve, G, ge, &yd); \
      const rtfx_u128 dp = rtfx_mul_i64(d, (rtfx_i64)beta); \
      p_lo[i] = dp.lo; \
      p_hi[i] = dp.hi; \
      p_e[i] = yd - 62; \
      top = max(top, rtfx_top128(dp, yd - 62)); \
    } \
    red_top[t] = top; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint s = 128; s > 0; s >>= 1) { \
      if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    top = red_top[0]; \
    const int dlx = top == -1000000 ? 0 : top - 29; \
    for (uint i = t; i < uint(DV); i += 256) \
      dl[i] = top == -1000000 ? (rtfx_i64)0 : rtfx_round_onto(rtfx_mk(p_hi[i], p_lo[i]), dlx - p_e[i]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const int e1 = eS + ge; \
    const int e2 = ke + dlx; \
    top = -1000000; \
    for (uint w = t; w < nw; w += 256) \
      top = max(top, rtfx_gdn_word_top(S_out[sb + w], G, e1, kk[w % uint(DK)], dl[w / uint(DK)], e2)); \
    red_top[t] = top; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint s = 128; s > 0; s >>= 1) { \
      if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    top = red_top[0]; \
    for (uint w = t; w < nw; w += 256) \
      S_out[sb + w] = top == -1000000 ? (rtfx_i64)0 \
                                      : rtfx_gdn_word(S_out[sb + w], G, e1, kk[w % uint(DK)], dl[w / uint(DK)], e2, top - 59); \
    eS = top == -1000000 ? 0 : top - 59; \
    threadgroup_barrier(mem_flags::mem_device); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const int oeb = eS + qe; \
    top = -1000000; \
    for (uint i = t; i < uint(DV); i += 256) { \
      rtfx_u128 r = rtfx_mk(0, 0); \
      for (int j = 0; j < DK; ++j) r = rtfx_add(r, rtfx_mul_i64(S_out[sb + i * uint(DK) + uint(j)], (rtfx_i64)qq[j])); \
      p_lo[i] = r.lo; \
      p_hi[i] = r.hi; \
      top = max(top, rtfx_top128(r, oeb)); \
    } \
    red_top[t] = top; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint s = 128; s > 0; s >>= 1) { \
      if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    top = red_top[0]; \
    const int og = top == -1000000 ? 0 : top - 61; \
    for (uint i = t; i < uint(DV); i += 256) \
      o[ob + i] = top == -1000000 ? (rtfx_i64)0 : rtfx_round_onto(rtfx_mk(p_hi[i], p_lo[i]), og - oeb); \
    if (t == 0) oe[row * uint(HV) + h] = og; \
  } \
  if (t == 0) Se_out[sq * uint(HV) + h] = bad ? RTFX_BAD : eS;)

#define RTFXK_GDN_OUT(EMIT) \
    EMIT(  const uint row = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const uint nv = uint(HV) * uint(DV); \
  threadgroup int red_top[256]; \
  const int zx = ze[row]; \
  bool bad = zx == RTFX_BAD; \
  for (int hh = 0; hh < HV; ++hh) \
    if (ne[row * uint(HV) + uint(hh)] == RTFX_BAD) bad = true; \
  int top = -1000000; \
  for (uint i = t; i < nv; i += 256) { \
    const uint j = row * nv + i; \
    rtfx_u128 p = rtfx_mk(0, 0); \
    int pe = 0; \
    if (!bad) { \
      p = rtfx_swiglu_elem(z[j], zx, nm[j]); \
      pe = zx + ne[row * uint(HV) + i / uint(DV)] - 62; \
    } \
    scr[j * 2] = p.lo; \
    scr[j * 2 + 1] = p.hi; \
    top = max(top, rtfx_top128(p, pe)); \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const bool none = bad || top == -1000000; \
  const int grid = top - 29; \
  for (uint i = t; i < nv; i += 256) { \
    const uint j = row * nv + i; \
    y[j] = none ? 0 : (int)rtfx_round_onto(rtfx_mk(scr[j * 2 + 1], scr[j * 2]), grid - (zx + ne[row * uint(HV) + i / uint(DV)] - 62)); \
  } \
  if (t == 0) ye[row] = bad ? RTFX_BAD : (top == -1000000 ? 0 : grid);)

#define RTFXK_GDN_HIST(EMIT) \
    EMIT(  const uint r = threadgroup_position_in_grid.x; \
  const uint sq = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const int LT = qkv_e_shape[1]; \
  const int src = LT + int(r); \
  const bool from_hist = src < KC - 1; \
  const uint hrow = sq * uint(KC - 1) + uint(from_hist ? src : 0); \
  const uint qrow = sq * uint(LT) + uint(from_hist ? 0 : src - (KC - 1)); \
  const int ex = from_hist ? conv_e[hrow] : qkv_e[qrow]; \
  for (uint c = t; c < uint(CD); c += 256) \
    hm[(sq * uint(KC - 1) + r) * uint(CD) + c] = from_hist ? conv_m[hrow * uint(CD) + c] \
                                                           : (ex == RTFX_BAD ? 0 : qkv[qrow * uint(CD) + c]); \
  if (t == 0) he[sq * uint(KC - 1) + r] = ex;)

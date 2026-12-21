// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-3 (ONE_MIND.md 3.4.5.5, FX-R and FX-A).
// No source counterpart. PROPOSED.
//
// The bodies of the FX-3 Metal kernels, written once, in rt_fx_kernels.h's pattern: each RTFXK_* macro takes an EMIT;
// RTFX_EMIT_TEXT gives the string rt_fx_attn_mlx.h hands to mx::fast::metal_kernel, RTFX_EMIT_CODE gives the same
// statements as C++, which test_fx_kernels runs with one host thread per Metal thread and real barriers against the
// twin (rt_fx_attn.h). Every step calls the shared text (rt_fx.h, rt_fx_ops.h, rt_fx_trig.h, rt_fx_attn.h's
// RTFXA_SOURCE); none restates its arithmetic. As in rt_fx.h, no comment or preprocessor line sits inside a body.
// Every threadgroup is 256 threads; a thread owns elements t and t + 256 of a head (head_dim <= 512), so the thread
// arrays have two entries.
//
// What a body may name: its buffers (rope: xm, xe, pos, ift, ym, ye; gate: am, ae, gm, ge, om, oe; attn_part: qm, qe,
// pool, pool_shape, bt, lens, st; attn_finish: st, ym, ye, why), the template constants (rope: D, H, RH, IL; gate:
// N, D; attn_part: D, HQ, HKV, PT, BASE, PW, MAXB, CHUNK, NSPLIT, CH, CL, EC; attn_finish: D, NSPLIT),
// thread_position_in_threadgroup, threadgroup_position_in_grid, threadgroup_barrier, mem_flags, max (on int only;
// 64-bit maxima go through rtfx_max64), RTFX_BAD and the rtfx_ functions. No local variable takes a buffer's name.
//
//  rope         one threadgroup a head vector (grid y = token * H + head). Each thread forms its elements' exact
//               128-bit products with rtfx_rope_elem (the pair's sin and cos from rtfx_rope_z60 and the CORDIC),
//               keeps them in thread memory across the top-bit max reduction, and rounds each once.
//  gate         one threadgroup a row of N = HQ * D. A BAD flag (the gate's exponent or any head's) and the top bit of
//               rtfx_gate_prod over the row are reduced; each element is rtfx_gate_out of its recomputed product.
//  attn_part    one threadgroup per (query head: grid y, sequence and split: grid z = seq * NSPLIT + split). Split
//               s owns keys [s CHUNK, min(len, (s + 1) CHUNK)). In blocks of 256 keys: each thread scores one key
//               (rtfx_attn_score, rtfx_attn_w40) into threadgroup memory; then every thread walks the block's keys in
//               order, thread 0 adding Z (rtfx_smx_add_z) and each thread adding N for its own dims
//               (rtfx_smx_kmax, rtfx_smx_add_n). The state is the twin's fx_attn_part state over the same keys
//               (test_fx_kernels checks it word for word). It is written as SW = 9 + 6 D words: why code, kz, kn,
//               Z's three buckets (low, high words), then N's three buckets for each dim.
//  attn_finish  one threadgroup a (sequence, query head): every thread joins the NSPLIT states (rtfx_smx_join, the
//               why codes by max), forms Z's divisor (rtfx_smx_den) and its dims' quotients (rtfx_smx_quot); the
//               output's top bit is a max reduction; each element is rtfx_smxq_out.
// The why codes are rt_fx_attn.h's FxAttnWhy: 1 BAD, 2 exponent range (finish only), 3 no key, 4 page outside the
// pool, 5 length beyond the table; a split's code is the max of what it saw, the finish takes the max over splits,
// so the precedence is the twin's. A head with a nonzero code gets zero mantissas and RTFX_BAD.
#pragma once

#include "rt_fx_attn.h"

#define RTFXK_ROPE(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const device rtfx_i32* xv = xm + v * uint(D); \
  threadgroup int red_top[256]; \
  const int ex = xe[v]; \
  const rtfx_u32 ps = (rtfx_u32)pos[v / uint(H)]; \
  rtfx_u128 pv[2]; \
  pv[0] = rtfx_mk(0, 0); \
  pv[1] = rtfx_mk(0, 0); \
  int top = -1; \
  for (uint k = 0; k < 2; ++k) { \
    const uint i = t + 256 * k; \
    if (i < uint(D) && ex != RTFX_BAD) { \
      const int p = rtfx_rope_pair((int)i, RH, IL); \
      rtfx_i64 sn = 0; \
      rtfx_i64 cs = 0; \
      if (p >= 0) rtfx_sincos_pi60(rtfx_rope_z60(ps, ift[p]), &sn, &cs); \
      pv[k] = rtfx_rope_elem((int)i, RH, IL, xv[i], p >= 0 ? xv[rtfx_rope_mate((int)i, RH, IL)] : 0, sn, cs); \
      top = max(top, rtfx_msb128(rtfx_abs128(pv[k]))); \
    } \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const int sft = top - 29; \
  for (uint k = 0; k < 2; ++k) { \
    const uint i = t + 256 * k; \
    if (i < uint(D)) ym[v * uint(D) + i] = (ex == RTFX_BAD || top < 0) ? 0 : (int)rtfx_round_onto(pv[k], sft); \
  } \
  if (t == 0) ye[v] = ex == RTFX_BAD ? RTFX_BAD : (top < 0 ? ex : ex - 60 + sft);)

#define RTFXK_GATE(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  threadgroup rtfx_i64 red_top[256]; \
  threadgroup int red_bad[256]; \
  const uint nh = uint(N / D); \
  const int eg = ge[v]; \
  int nb = eg == RTFX_BAD ? 1 : 0; \
  for (uint hh = t; hh < nh; hh += 256) \
    if (ae[v * nh + hh] == RTFX_BAD) nb = 1; \
  red_bad[t] = nb; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_bad[t] = red_bad[t] | red_bad[t + s]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  const bool bad = red_bad[0] != 0; \
  rtfx_i64 top = rtfx_smx_empty(); \
  if (!bad) \
    for (uint i = t; i < uint(N); i += 256) \
      top = rtfx_max64(top, rtfx_gate_top(rtfx_gate_prod(am[v * uint(N) + i], gm[v * uint(N) + i], eg), ae[v * nh + i / uint(D)])); \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = rtfx_max64(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const bool none = bad || top == rtfx_smx_empty(); \
  const rtfx_i64 grid = none ? 0 : top - 29; \
  for (uint i = t; i < uint(N); i += 256) \
    om[v * uint(N) + i] = none ? 0 \
        : rtfx_gate_out(rtfx_gate_prod(am[v * uint(N) + i], gm[v * uint(N) + i], eg), ae[v * nh + i / uint(D)], grid); \
  if (t == 0) oe[v] = bad ? RTFX_BAD : (none ? 0 : (int)grid);)

#define RTFXK_ATTN_PART(EMIT) \
    EMIT(  const uint t = thread_position_in_threadgroup.x; \
  const uint hq = threadgroup_position_in_grid.y; \
  const uint sq = threadgroup_position_in_grid.z / uint(NSPLIT); \
  const uint sp = threadgroup_position_in_grid.z % uint(NSPLIT); \
  const uint kvh = hq / uint(HQ / HKV); \
  const rtfx_u64 cs = (((rtfx_u64)CH) << 26) | (rtfx_u64)CL; \
  const rtfx_i64 npages = (rtfx_i64)pool_shape[0]; \
  const rtfx_i64 rw = (rtfx_i64)D + 1; \
  threadgroup rtfx_i64 s_u[256]; \
  threadgroup rtfx_u64 s_w[256]; \
  threadgroup rtfx_u64 s_off[256]; \
  threadgroup int s_ve[256]; \
  threadgroup int s_f[256]; \
  const device rtfx_i32* qv = qm + (sq * uint(HQ) + hq) * uint(D); \
  const int eq = qe[sq * uint(HQ) + hq]; \
  const rtfx_i64 n = (rtfx_i64)lens[sq]; \
  int code = 0; \
  if (n <= 0) code = 3; \
  else if (n > (rtfx_i64)MAXB * (rtfx_i64)PT || n >= (((rtfx_i64)1) << 24)) code = 5; \
  const rtfx_i64 k0 = (rtfx_i64)sp * (rtfx_i64)CHUNK; \
  rtfx_i64 k1 = k0 + (rtfx_i64)CHUNK; \
  if (k1 > n) k1 = n; \
  if (code != 0) k1 = k0; \
  if (eq == RTFX_BAD && code == 0) code = 1; \
  rtfx_i64 kz = rtfx_smx_empty(); \
  rtfx_i64 kn = rtfx_smx_empty(); \
  rtfx_u128 zb[3]; \
  rtfx_u128 nb[6]; \
  for (int i = 0; i < 3; ++i) zb[i] = rtfx_mk(0, 0); \
  for (int i = 0; i < 6; ++i) nb[i] = rtfx_mk(0, 0); \
  for (rtfx_i64 c0 = k0; c0 < k1; c0 += 256) { \
    const rtfx_i64 key = c0 + (rtfx_i64)t; \
    int f = 0; \
    rtfx_i64 u = 0; \
    rtfx_u64 w = 0; \
    rtfx_u64 off = 0; \
    int ve = 0; \
    if (key < k1) { \
      const rtfx_i64 pg = (rtfx_i64)bt[(rtfx_i64)sq * (rtfx_i64)MAXB + key / (rtfx_i64)PT]; \
      if (pg < 0 || pg >= npages) f = 8; \
      else { \
        const rtfx_i64 slot = key % (rtfx_i64)PT; \
        const rtfx_u64 kof = (rtfx_u64)(pg * (rtfx_i64)PW + (rtfx_i64)BASE + (slot * (rtfx_i64)HKV + (rtfx_i64)kvh) * rw); \
        const rtfx_u64 vof = (rtfx_u64)(pg * (rtfx_i64)PW + (rtfx_i64)BASE + (((rtfx_i64)PT + slot) * (rtfx_i64)HKV + (rtfx_i64)kvh) * rw); \
        const int ke = pool[kof + (rtfx_u64)D]; \
        ve = pool[vof + (rtfx_u64)D]; \
        if (ke == RTFX_BAD || ve == RTFX_BAD) f = 2; \
        else { \
          f = 1; \
          for (int j = 0; j < D; ++j) \
            if (pool[vof + (rtfx_u64)j] != 0) f = 5; \
          if (eq != RTFX_BAD) { \
            u = rtfx_attn_score(qv, eq, pool + kof, ke, D, cs, EC); \
            w = rtfx_attn_w40(u); \
          } \
          off = vof; \
        } \
      } \
    } \
    s_u[t] = u; \
    s_w[t] = w; \
    s_off[t] = off; \
    s_ve[t] = ve; \
    s_f[t] = f; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const rtfx_i64 cnt = k1 - c0 < 256 ? k1 - c0 : 256; \
    for (rtfx_i64 i = 0; i < cnt; ++i) { \
      const int fi = s_f[i]; \
      if (fi == 8) code = max(code, 4); \
      if (fi == 2) code = max(code, 1); \
      if ((fi & 1) == 0 || eq == RTFX_BAD) continue; \
      if (t == 0) kz = rtfx_smx_add_z(zb, kz, s_u[i], s_w[i]); \
      if ((fi & 4) != 0) { \
        const rtfx_i64 b = rtfx_smx_bin(s_u[i], s_ve[i]); \
        const rtfx_i64 k2 = rtfx_smx_kmax(kn, b >> 5); \
        for (uint jj = 0; jj < 2; ++jj) { \
          const uint j = t + 256 * jj; \
          if (j < uint(D)) rtfx_smx_add_n(nb + 3 * jj, kn, k2, s_w[i], b, pool[s_off[i] + (rtfx_u64)j]); \
        } \
        kn = k2; \
      } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  const bool ok = code == 0; \
  device rtfx_u64* so = st + ((rtfx_u64)(sq * uint(HQ) + hq) * (rtfx_u64)NSPLIT + (rtfx_u64)sp) * (rtfx_u64)(9 + 6 * D); \
  if (t == 0) { \
    so[0] = (rtfx_u64)code; \
    so[1] = (rtfx_u64)(ok ? kz : rtfx_smx_empty()); \
    so[2] = (rtfx_u64)(ok ? kn : rtfx_smx_empty()); \
    for (int i = 0; i < 3; ++i) { \
      so[3 + 2 * i] = ok ? zb[i].lo : (rtfx_u64)0; \
      so[4 + 2 * i] = ok ? zb[i].hi : (rtfx_u64)0; \
    } \
  } \
  for (uint jj = 0; jj < 2; ++jj) { \
    const uint j = t + 256 * jj; \
    if (j < uint(D)) \
      for (uint i = 0; i < 3; ++i) { \
        so[9 + 6 * j + 2 * i] = ok ? nb[3 * jj + i].lo : (rtfx_u64)0; \
        so[10 + 6 * j + 2 * i] = ok ? nb[3 * jj + i].hi : (rtfx_u64)0; \
      } \
  })

#define RTFXK_ATTN_FINISH(EMIT) \
    EMIT(  const uint t = thread_position_in_threadgroup.x; \
  const uint r = threadgroup_position_in_grid.y; \
  const rtfx_u64 sw = (rtfx_u64)(9 + 6 * D); \
  const device rtfx_u64* sv = st + (rtfx_u64)r * (rtfx_u64)NSPLIT * sw; \
  threadgroup rtfx_i64 red_top[256]; \
  int code = 0; \
  rtfx_i64 kz = rtfx_smx_empty(); \
  rtfx_i64 kn = rtfx_smx_empty(); \
  rtfx_u128 zb[3]; \
  rtfx_u128 nb[6]; \
  for (int i = 0; i < 3; ++i) zb[i] = rtfx_mk(0, 0); \
  for (int i = 0; i < 6; ++i) nb[i] = rtfx_mk(0, 0); \
  for (uint p = 0; p < uint(NSPLIT); ++p) { \
    const device rtfx_u64* ps = sv + (rtfx_u64)p * sw; \
    code = max(code, (int)ps[0]); \
    const rtfx_i64 kb = (rtfx_i64)ps[2]; \
    kz = rtfx_smx_join(zb, kz, rtfx_mk(ps[4], ps[3]), rtfx_mk(ps[6], ps[5]), rtfx_mk(ps[8], ps[7]), (rtfx_i64)ps[1]); \
    for (uint jj = 0; jj < 2; ++jj) { \
      const uint j = t + 256 * jj; \
      if (j < uint(D)) { \
        const device rtfx_u64* pn = ps + 9 + 6 * j; \
        rtfx_smx_join(nb + 3 * jj, kn, rtfx_mk(pn[1], pn[0]), rtfx_mk(pn[3], pn[2]), rtfx_mk(pn[5], pn[4]), kb); \
      } \
    } \
    kn = rtfx_smx_kjoin(kn, kb); \
  } \
  if (code == 0 && kz == rtfx_smx_empty()) code = 3; \
  const bool live = code == 0 && kn != rtfx_smx_empty(); \
  rtfx_i32 sb = 0; \
  rtfx_u64 dv = 1; \
  if (live) dv = rtfx_smx_den(zb[0], zb[1], zb[2], &sb); \
  const rtfx_i64 base = live ? 32 * (kn - kz) - (rtfx_i64)sb : 0; \
  rtfx_smxq qq[2]; \
  qq[0] = rtfx_smxq_zero(); \
  qq[1] = rtfx_smxq_zero(); \
  rtfx_i64 top = rtfx_smx_empty(); \
  for (uint jj = 0; jj < 2; ++jj) { \
    const uint j = t + 256 * jj; \
    if (live && j < uint(D)) { \
      qq[jj] = rtfx_smx_quot(nb[3 * jj], nb[3 * jj + 1], nb[3 * jj + 2], dv, base); \
      top = rtfx_max64(top, rtfx_smxq_top(qq[jj])); \
    } \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = rtfx_max64(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const bool some = live && top != rtfx_smx_empty(); \
  const rtfx_i64 g = some ? top - 29 : 0; \
  if (some && (g < -2147483647 || g > 2147483647)) code = 2; \
  const bool val = some && code == 0; \
  for (uint jj = 0; jj < 2; ++jj) { \
    const uint j = t + 256 * jj; \
    if (j < uint(D)) ym[r * uint(D) + j] = val ? rtfx_smxq_out(qq[jj], g) : 0; \
  } \
  if (t == 0) { \
    ye[r] = code != 0 ? RTFX_BAD : (val ? (int)g : 0); \
    why[r] = code; \
  })

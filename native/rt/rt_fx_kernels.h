// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stage FX-1 (ONE_MIND.md 3.4.5.5). No source
// counterpart. PROPOSED.
//
// The bodies of the FX-1 Metal kernels, written once. Each RTFXK_* macro takes an EMIT: RTFX_EMIT_TEXT gives the
// string rt_fx_qmv_mlx.h hands to mx::fast::metal_kernel, RTFX_EMIT_CODE gives the same statements as C++, which
// test_fx_kernels runs with one host thread per Metal thread and real barriers against the twin. So the kernel
// indexing, the threadgroup reductions and the RTFX_BAD rules are checked on any machine, before the M1 compiles the
// text. As in rt_fx.h, no comment or preprocessor line sits inside a body.
//
// What a body may name: its inputs and outputs (from_bf16: x, m, e; rows: x, w, scales, biases, emin, rows, x_shape;
// requant: rows, emin, e_x, ym, ye; argmax: rows, emin, e_x, idx), the template constants (K, BITS, G, R, VB, OUT),
// thread_position_in_threadgroup, threadgroup_position_in_grid, threadgroup_barrier, mem_flags, max, RTFX_BAD and
// the rtfx_ / rtfxq_ functions. Launch shapes (rt_fx_qmv_mlx.h): from_bf16, requant and argmax are one threadgroup
// of 256 a vector; rows is R rows of G groups a threadgroup (R = max(1, 256 / G)) and VB <= 4 vectors.
#pragma once

#include "rt_fx_qmv.h"

#define RTFXK_FROM_BF16(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const device rtfx_u16* xv = (const device rtfx_u16*)x + v * uint(K); \
  threadgroup int red[256]; \
  threadgroup int bad[256]; \
  int emx = 0; \
  int nf = 0; \
  for (uint i = t; i < uint(K); i += 256) { \
    const int be = (int)((xv[i] >> 7) & 0xffu); \
    if (be == 255) nf = 1; \
    else if (be > emx) emx = be; \
  } \
  red[t] = emx; \
  bad[t] = nf; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) { \
      red[t] = max(red[t], red[t + s]); \
      bad[t] = bad[t] | bad[t + s]; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  const int emax = red[0]; \
  const bool nonfinite = bad[0] != 0; \
  const int ev = emax == 0 ? 0 : emax - 156; \
  for (uint i = t; i < uint(K); i += 256) \
    m[v * uint(K) + i] = (nonfinite || emax == 0) ? 0 : (int)rtfx_bf16_to_fx(xv[i], ev); \
  if (t == 0) e[v] = nonfinite ? RTFX_BAD : ev;)

#define RTFXK_ROWS(EMIT) \
    EMIT(  constexpr int WPG = 64 * BITS / 32; \
  constexpr int WPR = K * BITS / 32; \
  const uint tid = thread_position_in_threadgroup.x; \
  const uint r = tid / uint(G); \
  const uint g = tid % uint(G); \
  const uint row = threadgroup_position_in_grid.x * uint(R) + r; \
  const uint m0 = threadgroup_position_in_grid.y * uint(VB); \
  const uint M = uint(x_shape[0]); \
  threadgroup rtfx_u64 acc_lo[VB * R * G]; \
  threadgroup rtfx_u64 acc_hi[VB * R * G]; \
  const bool live = row < uint(OUT); \
  rtfx_u32 wq[16]; \
  for (int j = 0; j < 16; ++j) wq[j] = 0u; \
  rtfx_u16 sc = 0; \
  rtfx_u16 bi = 0; \
  int em = 0; \
  if (live) { \
    for (int j = 0; j < WPG; ++j) wq[j] = w[row * uint(WPR) + g * uint(WPG) + uint(j)]; \
    sc = ((const device rtfx_u16*)scales)[row * uint(G) + g]; \
    bi = ((const device rtfx_u16*)biases)[row * uint(G) + g]; \
    em = emin[row]; \
  } \
  for (int mm = 0; mm < VB; ++mm) { \
    const uint mv = m0 + uint(mm); \
    rtfx_u128 term = rtfx_mk(0, 0); \
    if (live && mv < M) { \
      const device rtfx_i32* xg = (const device rtfx_i32*)x + mv * uint(K) + g * 64; \
      const rtfx_i64 s = BITS == 8 ? rtfxq_dot8(wq, xg) : rtfxq_dot4(wq, xg); \
      term = rtfxq_term(s, rtfxq_xsum(xg), sc, bi, em); \
    } \
    const uint i = (uint(mm) * uint(R) + r) * uint(G) + g; \
    acc_lo[i] = term.lo; \
    acc_hi[i] = term.hi; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint stride = 1; stride < uint(G); stride *= 2) { \
    if ((g % (2 * stride)) == 0 && g + stride < uint(G)) { \
      for (int mm = 0; mm < VB; ++mm) { \
        const uint i = (uint(mm) * uint(R) + r) * uint(G) + g; \
        const rtfx_u128 a = rtfx_add(rtfx_mk(acc_hi[i], acc_lo[i]), rtfx_mk(acc_hi[i + stride], acc_lo[i + stride])); \
        acc_lo[i] = a.lo; \
        acc_hi[i] = a.hi; \
      } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  if (g == 0 && live) { \
    for (int mm = 0; mm < VB; ++mm) { \
      const uint mv = m0 + uint(mm); \
      if (mv < M) { \
        const uint i = (uint(mm) * uint(R) + r) * uint(G); \
        rows[(mv * uint(OUT) + row) * 2] = acc_lo[i]; \
        rows[(mv * uint(OUT) + row) * 2 + 1] = acc_hi[i]; \
      } \
    } \
  })

#define RTFXK_REQUANT(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  threadgroup int red[256]; \
  const int ex = e_x[v]; \
  int top = -100000; \
  for (uint r = t; r < uint(OUT); r += 256) { \
    const uint i = (v * uint(OUT) + r) * 2; \
    top = max(top, rtfxq_top(rtfx_mk(rows[i + 1], rows[i]), emin[r])); \
  } \
  red[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red[t] = max(red[t], red[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red[0]; \
  const int grid = top - 29; \
  for (uint r = t; r < uint(OUT); r += 256) { \
    const uint i = (v * uint(OUT) + r) * 2; \
    const rtfx_u128 a = rtfx_mk(rows[i + 1], rows[i]); \
    const int s = grid - emin[r]; \
    ym[v * uint(OUT) + r] = (ex == RTFX_BAD || top == -100000) ? 0 \
                            : (int)(s >= 0 ? rtfx_rne_sar128(a, s).lo : rtfx_shl(a, -s).lo); \
  } \
  if (t == 0) ye[v] = ex == RTFX_BAD ? RTFX_BAD : (top == -100000 ? 0 : grid - 134 + ex);)

#define RTFXK_ARGMAX(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  threadgroup uint best[256]; \
  uint b = 0xffffffffu; \
  for (uint r = t; r < uint(OUT); r += 256) { \
    if (b == 0xffffffffu) { b = r; continue; } \
    const uint i = (v * uint(OUT) + r) * 2, j = (v * uint(OUT) + b) * 2; \
    if (rtfxq_gt(rtfx_mk(rows[i + 1], rows[i]), emin[r], rtfx_mk(rows[j + 1], rows[j]), emin[b])) b = r; \
  } \
  best[t] = b; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) { \
      const uint a = best[t], c = best[t + s]; \
      if (c != 0xffffffffu) { \
        bool take = a == 0xffffffffu; \
        if (!take) { \
          const uint i = (v * uint(OUT) + c) * 2, j = (v * uint(OUT) + a) * 2; \
          const rtfx_u128 vc = rtfx_mk(rows[i + 1], rows[i]), va = rtfx_mk(rows[j + 1], rows[j]); \
          take = rtfxq_gt(vc, emin[c], va, emin[a]) || (!rtfxq_gt(va, emin[a], vc, emin[c]) && c < a); \
        } \
        if (take) best[t] = c; \
      } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  if (t == 0) idx[v] = e_x[v] == RTFX_BAD ? 0xffffffffu : best[0];)


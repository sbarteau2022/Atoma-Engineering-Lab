// Provenance: written in Atoma-Engineering-Lab for packet T-S1e, stages FX-1 and FX-2 (ONE_MIND.md 3.4.5.5). No
// source counterpart. PROPOSED.
//
// The bodies of the FX-1 and FX-2 Metal kernels, written once. Each RTFXK_* macro takes an EMIT: RTFX_EMIT_TEXT gives the
// string rt_fx_qmv_mlx.h hands to mx::fast::metal_kernel, RTFX_EMIT_CODE gives the same statements as C++, which
// test_fx_kernels runs with one host thread per Metal thread and real barriers against the twin. So the kernel
// indexing, the threadgroup reductions and the RTFX_BAD rules are checked on any machine, before the M1 compiles the
// text. As in rt_fx.h, no comment or preprocessor line sits inside a body.
//
// What a body may name: its inputs and outputs (from_bf16: x, m, e; rows: x, w, scales, biases, emin, rows, x_shape;
// requant: rows, emin, e_x, ym, ye; argmax: rows, emin, e_x, idx; norm: xm, xe, w, ym, ye; swiglu: gm, ge, um, ue,
// ym, ye, scr; resid: rm, re, dm, de, om, oe), the template constants (K, BITS, G, R, RB, YC, OUT; FX-2: N, HAS_W,
// MEAN, EPS), thread_position_in_threadgroup, threadgroup_position_in_grid, threadgroup_barrier, mem_flags, max,
// RTFX_BAD and the rtfx_ / rtfxq_ functions (FX-2's from rt_fx_ops.h). No local variable takes a buffer's name.
// Launch shapes (rt_fx_qmv_mlx.h, rt_fx_ops_mlx.h): from_bf16, requant, argmax, norm, swiglu and resid are one
// threadgroup of 256 a vector; rows is R rows of G groups a threadgroup (R = max(1, 256 / G)) over any number of
// vectors, in blocks of RB (rtfxk_rows_launch below).
//
// FX-2 (the twin is rt_fx_ops.h; every step below calls its shared text, none restates its arithmetic):
//  norm    reduce the top bit of |xm| and a non-finite-weight flag; the exact 128-bit sum of squares of the
//          inputs rounded by 2^u, as a tree of 128-bit adds in threadgroup lo/hi words (exact, so the order of the
//          adds changes nothing); thread 0 calls rtfx_norm_rs and broadcasts s and the shift; a max pass finds the
//          output's top bit; each thread writes its elements with rtfx_norm_elem and rtfx_round_onto.
//  swiglu  each element's exact 128-bit rtfx_swiglu_elem goes to the scratch output scr, read back by the same
//          thread after the top-bit reduction, then rounded once.
//  resid   reduce the top absolute bit T of either operand, then rtfx_add_round per element onto
//          y = max(min(re, de), T - 59).
// RTFX_BAD (the vector's input was not finite, or for the norm a weight is not finite): the outputs are zero and
// the exponent is RTFX_BAD, and no arithmetic runs on the bad exponent; the CPU node does the same around the twin.
#pragma once

#include "rt_fx_ops.h"
#include "rt_fx_qmv.h"

#include <algorithm>
#include <string>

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

// RTFXK_ROWS, weight-stationary (2026-12-21; replaces the VB <= 4 vectors-a-launch body, ONE_MIND H-ROWS-SPILL). A
// thread owns one (output row, group of 64 inputs): it loads that group's packed words, scale, bias and the row's
// emin once, into registers, and keeps them for the whole launch. The activation vectors stream through in blocks
// of RB: for each vector of the block the thread forms its group's exact 128-bit term and stores it at once in
// threadgroup memory, the threadgroup sums the G terms of each (vector, row) by a tree of 128-bit adds, thread g = 0
// writes the finished row to device memory, and the next block reuses the same threadgroup words. So nothing a
// thread holds, and nothing a threadgroup holds, depends on M: M is read from x_shape at run time and is not a
// template constant, so one compiled instance serves every M. A launch covers any M: grid y is
// min(ceil(M / RB), YC) threadgroups and threadgroup y takes row blocks y, y + gy, ... YC is set by the matrix's
// shape alone (rtfxk_rows_launch): 1 unless OUT / R threadgroups are too few to fill the GPU, the narrow-matrix case
// of the frontier report (multi-row-qmv-frontier.md F6, §5.3); a second y re-reads the weights (from cache, as
// llama.cpp's grid y does), so for the served shapes YC is 1 and each weight word leaves DRAM once a launch. Every
// sum is an exact integer sum, so a vector's row is the same bits for any M, RB, YC or position in the batch.
//
// The register budget, a hand count of live 32-bit words a thread (not compiler output: the applegpu disassembly of
// frontier report §6 M1 is the measurement). RB costs no registers: a row's term is stored before the next row's
// starts, and a block's rows are never held together in a thread. RB costs threadgroup memory instead, 16 bytes a
// thread a row of the block (lo and hi), so RB is bounded by the M1's 32 KiB, not by registers. The count, at the
// deepest point (rtfxq_term of one vector while its group's dot is still live):
//   wq           64 * BITS / 32   the group's packed words (16 at 8 bits, 8 at 4), loaded once a launch
//   sc, bi, em   3                the group's scale and bias bits, the row's emin
//   indices      11               tid, r, g, row, live, M, nb, gy, the block b, mm, mv
//   xg           2                the vector's group pointer (64-bit device address)
//   S, X         4                the group's dot and sum of inputs (int64 each)
//   term         8                rtfxq_term's 128-bit product and its shifted copy
//   inner        4                the dot loop's word, input, and 64-bit product
// Total 48 at 8 bits, 40 at 4, for every RB and M, under the 64 that keeps the occupancy floor of frontier report F4
// (about 69 a thread) and far under the 128-register ceiling. A private array added to the body changes the count:
// test_fx_kernels refuses a body whose private arrays are not exactly wq[WPG], so that change cannot pass silently.
#define RTFXK_ROWS_RB_MAX 8
#define RTFXK_ROWS_RB_DEFAULT 4
#define RTFXK_ROWS_TG_TARGET 32
#define RTFXK_ROWS_YC_MAX 8

constexpr int rtfxk_rows_live_words(int bits) { return 64 * bits / 32 + 3 + 11 + 2 + 4 + 8 + 4; }
constexpr int rtfxk_rows_tg_bytes(int rb, int threads) { return 16 * rb * threads; }
static_assert(rtfxk_rows_live_words(8) == 48 && rtfxk_rows_live_words(4) == 40, "RTFXK_ROWS register count moved");
static_assert(rtfxk_rows_live_words(8) <= 64 && rtfxk_rows_live_words(4) <= 64,
              "RTFXK_ROWS live words a thread over the occupancy budget of 64");
static_assert(rtfxk_rows_tg_bytes(RTFXK_ROWS_RB_MAX, 256) <= 32768,
              "RTFXK_ROWS threadgroup memory at RB_MAX over the M1's 32 KiB");
static_assert(RTFXK_ROWS_RB_DEFAULT >= 1 && RTFXK_ROWS_RB_DEFAULT <= RTFXK_ROWS_RB_MAX, "RTFXK_ROWS default RB");

// The launch of RTFXK_ROWS for a k-wide matrix of out rows, m vectors and RB rows a block: G groups, R rows a
// threadgroup, tg threads, nx threadgroups along x, YC (a template constant, from the shape only) and gy, the
// threadgroups along y (what the kernel computes from x_shape as min(ceil(m / RB), YC)).
struct RtfxkRowsLaunch {
    int g, r, tg, nx, yc, gy;
};
inline RtfxkRowsLaunch rtfxk_rows_launch(int k, int out, int m, int rb) {
    RtfxkRowsLaunch l{};
    l.g = k / 64;
    l.r = std::max(1, 256 / l.g);
    l.tg = l.r * l.g;
    l.nx = (out + l.r - 1) / l.r;
    l.yc = std::min(RTFXK_ROWS_YC_MAX, std::max(1, (RTFXK_ROWS_TG_TARGET + l.nx - 1) / l.nx));
    const int nb = (m + rb - 1) / rb;
    l.gy = std::min(nb, l.yc);
    return l;
}

// What a launch of RTFXK_ROWS cannot represent, by name, or "" (the matrix's own refusals are fx_qmv_refusal's).
// The kernel's offsets are 32-bit: (m * out + row) * 2 into the rows and m * k into x; RB is bounded by
// threadgroup memory. No constant caps m.
inline std::string rtfxk_rows_refusal(long long m, long long k, long long out, int rb) {
    if (rb < 1 || rb > RTFXK_ROWS_RB_MAX)
        return "rows a block " + std::to_string(rb) + " (the row kernel takes 1 to " +
               std::to_string(RTFXK_ROWS_RB_MAX) + ", the threadgroup-memory bound)";
    if (m < 0) return "negative vector count " + std::to_string(m);
    if (m >= (1ll << 31)) return "vector count " + std::to_string(m) + " over the kernel's 32-bit shape";
    if (m * out * 2 > (1ll << 32))
        return "vectors " + std::to_string(m) + " times outputs " + std::to_string(out) +
               " over the rows' 32-bit offsets";
    if (m * k > (1ll << 32))
        return "vectors " + std::to_string(m) + " times width " + std::to_string(k) + " over the input's 32-bit offsets";
    return "";
}

#define RTFXK_ROWS(EMIT) \
    EMIT(  constexpr int WPG = 64 * BITS / 32; \
  constexpr int WPR = K * BITS / 32; \
  const uint tid = thread_position_in_threadgroup.x; \
  const uint r = tid / uint(G); \
  const uint g = tid % uint(G); \
  const uint row = threadgroup_position_in_grid.x * uint(R) + r; \
  const uint M = uint(x_shape[0]); \
  const uint nb = (M + uint(RB) - 1) / uint(RB); \
  const uint gy = nb < uint(YC) ? nb : uint(YC); \
  threadgroup rtfx_u64 acc_lo[RB * R * G]; \
  threadgroup rtfx_u64 acc_hi[RB * R * G]; \
  const bool live = row < uint(OUT); \
  rtfx_u32 wq[WPG]; \
  for (int j = 0; j < WPG; ++j) wq[j] = 0u; \
  rtfx_u16 sc = 0; \
  rtfx_u16 bi = 0; \
  int em = 0; \
  if (live) { \
    for (int j = 0; j < WPG; ++j) wq[j] = w[row * uint(WPR) + g * uint(WPG) + uint(j)]; \
    sc = ((const device rtfx_u16*)scales)[row * uint(G) + g]; \
    bi = ((const device rtfx_u16*)biases)[row * uint(G) + g]; \
    em = emin[row]; \
  } \
  for (uint b = threadgroup_position_in_grid.y; b < nb; b += gy) { \
    const uint m0 = b * uint(RB); \
    for (int mm = 0; mm < RB; ++mm) { \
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
        for (int mm = 0; mm < RB; ++mm) { \
          const uint i = (uint(mm) * uint(R) + r) * uint(G) + g; \
          const rtfx_u128 a = rtfx_add(rtfx_mk(acc_hi[i], acc_lo[i]), rtfx_mk(acc_hi[i + stride], acc_lo[i + stride])); \
          acc_lo[i] = a.lo; \
          acc_hi[i] = a.hi; \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (g == 0 && live) { \
      for (int mm = 0; mm < RB; ++mm) { \
        const uint mv = m0 + uint(mm); \
        if (mv < M) { \
          const uint i = (uint(mm) * uint(R) + r) * uint(G); \
          rows[(mv * uint(OUT) + row) * 2] = acc_lo[i]; \
          rows[(mv * uint(OUT) + row) * 2 + 1] = acc_hi[i]; \
        } \
      } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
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



#define RTFXK_NORM(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  const device rtfx_i64* xv = (const device rtfx_i64*)xm + v * uint(N); \
  threadgroup int red_msb[256]; \
  threadgroup int red_bad[256]; \
  threadgroup int red_top[256]; \
  threadgroup rtfx_u64 red_lo[256]; \
  threadgroup rtfx_u64 red_hi[256]; \
  threadgroup rtfx_u64 bc_s[1]; \
  threadgroup int bc_shift[1]; \
  const int ex = xe[v]; \
  int mb = -1; \
  int nf = 0; \
  for (uint i = t; i < uint(N); i += 256) { \
    mb = max(mb, rtfx_msb_abs64(xv[i])); \
    if (HAS_W && ((w[i] >> 7) & 0xffu) == 255u) nf = 1; \
  } \
  red_msb[t] = mb; \
  red_bad[t] = nf; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) { \
      red_msb[t] = max(red_msb[t], red_msb[t + s]); \
      red_bad[t] = red_bad[t] | red_bad[t + s]; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  const bool bad = ex == RTFX_BAD || red_bad[0] != 0; \
  const int u = red_msb[0] - 54 > 0 ? red_msb[0] - 54 : 0; \
  rtfx_u128 dsq = rtfx_mk(0, 0); \
  if (!bad) { \
    for (uint i = t; i < uint(N); i += 256) { \
      const rtfx_i64 q = rtfx_rne_sar64(xv[i], u); \
      dsq = rtfx_add(dsq, rtfx_mul_i64(q, q)); \
    } \
  } \
  red_lo[t] = dsq.lo; \
  red_hi[t] = dsq.hi; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) { \
      const rtfx_u128 a = rtfx_add(rtfx_mk(red_hi[t], red_lo[t]), rtfx_mk(red_hi[t + s], red_lo[t + s])); \
      red_lo[t] = a.lo; \
      red_hi[t] = a.hi; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  if (t == 0) { \
    int sh = 0; \
    rtfx_u64 sv = 0; \
    if (!bad) \
      sv = rtfx_norm_rs(rtfx_mk(red_hi[0], red_lo[0]), 2 * (ex + u), MEAN ? (rtfx_u64)N : (rtfx_u64)1, \
                        (rtfx_u32)EPS, &sh); \
    bc_s[0] = sv; \
    bc_shift[0] = sh; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  const rtfx_u64 sr = bc_s[0]; \
  const int base = bad ? 0 : ex - bc_shift[0]; \
  int top = -1000000; \
  if (!bad) { \
    for (uint i = t; i < uint(N); i += 256) { \
      int we = 0; \
      const rtfx_u128 p = rtfx_norm_elem(xv[i], sr, HAS_W ? w[i] : (rtfx_u16)0, HAS_W, &we); \
      const rtfx_u128 mag = rtfx_abs128(p); \
      if (mag.hi != (rtfx_u64)0 || mag.lo != (rtfx_u64)0) top = max(top, rtfx_msb128(mag) + base + we); \
    } \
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
  for (uint i = t; i < uint(N); i += 256) { \
    int o = 0; \
    if (!none) { \
      int we = 0; \
      const rtfx_u128 p = rtfx_norm_elem(xv[i], sr, HAS_W ? w[i] : (rtfx_u16)0, HAS_W, &we); \
      o = (int)rtfx_round_onto(p, grid - (base + we)); \
    } \
    ym[v * uint(N) + i] = o; \
  } \
  if (t == 0) ye[v] = bad ? RTFX_BAD : (top == -1000000 ? 0 : grid);)

#define RTFXK_SWIGLU(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  threadgroup int red_top[256]; \
  const int eg = ge[v]; \
  const int eu = ue[v]; \
  const bool bad = eg == RTFX_BAD || eu == RTFX_BAD; \
  int top = -1; \
  for (uint i = t; i < uint(N); i += 256) { \
    const uint j = v * uint(N) + i; \
    rtfx_u128 p = rtfx_mk(0, 0); \
    if (!bad) p = rtfx_swiglu_elem(gm[j], eg, um[j]); \
    scr[j * 2] = p.lo; \
    scr[j * 2 + 1] = p.hi; \
    top = max(top, rtfx_msb128(rtfx_abs128(p))); \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const int sft = top - 29; \
  for (uint i = t; i < uint(N); i += 256) { \
    const uint j = v * uint(N) + i; \
    ym[j] = (bad || top < 0) ? 0 : (int)rtfx_round_onto(rtfx_mk(scr[j * 2 + 1], scr[j * 2]), sft); \
  } \
  if (t == 0) ye[v] = bad ? RTFX_BAD : (top < 0 ? 0 : eg + eu - 62 + sft);)

#define RTFXK_RESID(EMIT) \
    EMIT(  const uint v = threadgroup_position_in_grid.y; \
  const uint t = thread_position_in_threadgroup.x; \
  threadgroup int red_top[256]; \
  const int er = re[v]; \
  const int ed = de[v]; \
  const bool bad = er == RTFX_BAD || ed == RTFX_BAD; \
  int top = -1000000; \
  if (!bad) { \
    for (uint i = t; i < uint(N); i += 256) { \
      const uint j = v * uint(N) + i; \
      const int a = rtfx_msb_abs64(rm[j]); \
      const int b = rtfx_msb_abs64((rtfx_i64)dm[j]); \
      if (a >= 0) top = max(top, a + er); \
      if (b >= 0) top = max(top, b + ed); \
    } \
  } \
  red_top[t] = top; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint s = 128; s > 0; s >>= 1) { \
    if (t < s) red_top[t] = max(red_top[t], red_top[t + s]); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  top = red_top[0]; \
  const bool none = bad || top == -1000000; \
  const int lo = er < ed ? er : ed; \
  const int y = none ? lo : (top - 59 > lo ? top - 59 : lo); \
  for (uint i = t; i < uint(N); i += 256) { \
    const uint j = v * uint(N) + i; \
    om[j] = none ? (rtfx_i64)0 : rtfx_add_round(rm[j], er, (rtfx_i64)dm[j], ed, y); \
  } \
  if (t == 0) oe[v] = bad ? RTFX_BAD : y;)

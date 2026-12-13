// S1 paged decode attention. See rt_paged_sdpa.h.
//
// The three kernel bodies below are MLX 0.32.5 kernels/sdpa_vector.h
// (sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_2) with these changes
// only:
//   - K/V pointers are computed per key index by rt_paged_kv() instead of
//     being advanced by a fixed stride;
//   - mask, sinks, window and query_transposed paths are dropped (callers
//     never use them; paged_sdpa_select rejects such shapes);
//   - function constants become template arguments; Limits<float>::finite_min
//     is written as its value, -FLT_MAX.
// Arithmetic, its order, fast::exp and the reductions are unchanged, so the
// output can be bitwise equal to mx::fast::scaled_dot_product_attention on the
// same values laid out contiguously (gate U-BIT).
#include "rt_paged_sdpa.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

namespace rt {

PagedSdpaSelect paged_sdpa_select(const std::string& arch, int N, int Hq, int Hkv, int L, int D) {
    PagedSdpaSelect sel;
    if (arch.empty() || N <= 0 || L < 1 || L > 8 || Hkv <= 0 || Hq % Hkv != 0) return sel;
    if (D % 32 != 0 || !(D == 64 || D == 96 || D == 128 || D == 256)) return sel;
    const int gqa = Hq / Hkv;
    // MLX has_fused_kernel: vector kernels only when L <= N and L * gqa <= 32;
    // otherwise MLX runs unfused attention, which S1 does not reproduce.
    if (L > N || L * gqa > 32) return sel;
    const char devc = arch.back();
    const bool two_pass = ((devc == 'd' || devc == 's') && N >= 1024) || (Hkv < Hq && N >= 4096);
    if (!two_pass) {
        sel.kind = PagedSdpaSelect::kVector1Pass;
        return sel;
    }
    // MLX routes these shapes to sdpa_vector_2pass_1_gqa; not ported.
    const bool gqa_dims = (gqa == 8 && (D == 64 || D == 128)) || ((gqa == 12 || gqa == 16) && D == 128);
    if (L == 1 && gqa_dims && N >= 8192) return sel;
    const int n_simds = gqa * L;
    int blocks;
    if (devc == 's') {
        blocks = 64;
        if (N > 1024 && n_simds > 4) {
            if (N <= 8192) blocks = 128;
            else if (N <= 32768) blocks = 256;
            else if (N <= 65536) blocks = 512;
            else blocks = 1024;
        }
    } else if (devc == 'd') {
        blocks = 128;
        if (n_simds <= 2 && N > 8192) {
            blocks = 256;
        } else if (n_simds >= 6) {
            if (N >= 16384 && N < 65536) blocks = 512;
            else if (N >= 65536) blocks = 1024;
        }
    } else {
        blocks = n_simds >= 4 ? 64 : 32;
    }
    if (const char* env = std::getenv("MLX_SDPA_BLOCKS")) {
        const int b = std::atoi(env);
        if (b > 0) blocks = ((b + 31) / 32) * 32;
    }
    sel.kind = PagedSdpaSelect::kVector2Pass;
    sel.blocks = blocks;
    return sel;
}

namespace {

const char* kHeader = R"METAL(
// Address of key/value element row for token i of kv head `kvh`.
// plane 0 = K, 1 = V. Tokens [0, ctx) live in pages; [ctx, N) in new_kv [Hkv, L, D].
template <typename T, typename BT>
METAL_FUNC const device T* rt_paged_kv(const device T* pool, const device T* new_kv,
                                       BT bt, int i, int plane, int kvh,
                                       int ctx, int P, int page_floats, int slot_base,
                                       int Hkv, int L, int D) {
  if (i < ctx) {
    const int blk = i / P;
    const int pos = i - blk * P;
    const ulong off = ulong(bt[blk]) * ulong(page_floats) + ulong(slot_base) +
        ulong(plane * P + pos) * ulong(Hkv * D) + ulong(kvh * D);
    return pool + off;
  }
  return new_kv + (ulong(kvh) * ulong(L) + ulong(i - ctx)) * ulong(D);
}
// S1-opt C1: same address as rt_paged_kv, computed with a compile-time page size
// (PT > 0: divide/modulo become shifts/masks on unsigned values), a loop-invariant
// in-page term `lane_base` = slot_base + plane*P*Hkv*D + kvh*D, and 32-bit offsets
// when the host proved pool.size() < 2^32 (OFF32). Integer-only: no float changes.
template <typename T, int PT, bool OFF32, typename BT>
METAL_FUNC const device T* rt_paged_kv_fast(const device T* pool, const device T* new_kv,
                                            BT bt, int i, int kvh, int ctx, int P, int page_floats,
                                            int lane_base, int row_stride, int L, int D) {
  if (i < ctx) {
    const uint ui = uint(i);
    const uint blk = PT > 0 ? ui / uint(PT) : ui / uint(P);
    const uint pos = PT > 0 ? ui % uint(PT) : ui - blk * uint(P);
    if (OFF32) {
      return pool + (uint(bt[blk]) * uint(page_floats) + uint(lane_base) + pos * uint(row_stride));
    }
    return pool + (ulong(bt[blk]) * ulong(page_floats) + ulong(lane_base) + ulong(pos) * ulong(row_stride));
  }
  return new_kv + (ulong(kvh) * ulong(L) + ulong(i - ctx)) * ulong(D);
}
)METAL";

// sdpa_vector (one pass). Grid: threadgroups (Hq, L), 1024 threads each.
const char* kVec1 = R"METAL(
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  typedef float U;

  thread U qv[qk_per_thread];
  thread U kk[qk_per_thread];
  thread U o[v_per_thread];

  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];

  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;

  const int N = int(meta[0]);
  const int ctx = int(meta[1]);
  const int P = int(meta[2]);
  const int page_floats = int(meta[3]);
  const int slot_base = int(meta[4]);
  const int Hkv = int(meta[5]);
  const int L = int(meta[6]);
  const int gqa_factor = int(meta[7]);

  const int q_batch_head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int kv_head_idx = q_batch_head_idx / gqa_factor;
  const int k_lane_base = slot_base + kv_head_idx * D;
  const int v_lane_base = slot_base + P * Hkv * D + kv_head_idx * D;
  const int o_offset = q_batch_head_idx * tpg.y + q_seq_idx;

  const device T* queries = q + o_offset * D + simd_lid * qk_per_thread;
  device T* outp = out + o_offset * V + simd_gid * v_per_thread;

  for (int i = 0; i < qk_per_thread; i++) {
    qv[i] = static_cast<U>(scale[0]) * queries[i];
  }
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0;
  }

  U max_score = -3.40282346638528859812e+38f;
  U sum_exp_score = 0;

  for (int i = int(simd_gid); i < N; i += BN) {
    bool use_key = true;
    if (DO_CAUSAL) {
      use_key = i <= (N - int(tpg.y) + int(q_seq_idx));
    }
    if (use_key) {
      const device T* keys = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_k, block_table, i, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      const device T* values = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_v, block_table, i, kv_head_idx,
          ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
          simd_lid * v_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        kk[j] = keys[j];
      }
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * kk[j];
      }
      score = simd_sum(score);

      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
    }
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      outp[i] = static_cast<T>(o[i]);
    }
  }
)METAL";

// sdpa_vector_2pass_1. Grid: threadgroups (Hkv, 1, BLOCKS), threadgroup (32, gqa, L).
const char* kVec2p1 = R"METAL(
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int blocks = BLOCKS;
  typedef float U;

  thread U qv[qk_per_thread];
  thread U o[v_per_thread] = {0};

  const uint3 tptg = threads_per_threadgroup;
  const uint3 tidtg = thread_position_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint simd_lid = thread_index_in_simdgroup;

  const int N = int(meta[0]);
  const int ctx = int(meta[1]);
  const int P = int(meta[2]);
  const int page_floats = int(meta[3]);
  const int slot_base = int(meta[4]);
  const int Hkv = int(meta[5]);
  const int L = int(meta[6]);

  const int kv_head_idx = tid.x;
  const int k_lane_base = slot_base + kv_head_idx * D;
  const int v_lane_base = slot_base + P * Hkv * D + kv_head_idx * D;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_seq_len = tptg.z;
  const int q_seq_idx = tidtg.z;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = (batch_idx * num_q_heads + q_head_idx);
  const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;

  const device T* queries = q + o_offset * D + simd_lid * qk_per_thread;
  device T* outp = partials + o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
  device float* sp = sums + o_offset * blocks + block_idx;
  device float* mp = maxs + o_offset * blocks + block_idx;

  for (int i = 0; i < qk_per_thread; i++) {
    qv[i] = static_cast<U>(scale[0]) * queries[i];
  }

  U max_score = -3.40282346638528859812e+38f;
  U sum_exp_score = 0;

  int i = block_idx;

  for (; i + (TK - 1) * blocks < N; i += blocks * TK) {
    T k_reg[TK][qk_per_thread];
    T v_reg[TK][v_per_thread];
    for (int t = 0; t < TK; t++) {
      const device T* kp = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_k, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      const device T* vp = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_v, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
          simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        v_reg[t][j] = vp[j];
      }
    }

    for (int t = 0; t < TK; t++) {
      int ii = i + t * blocks;
      bool use_key = true;
      if (DO_CAUSAL) {
        use_key = ii <= (N - q_seq_len + int(q_seq_idx));
      }
      if (use_key) {
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += qv[j] * static_cast<U>(k_reg[t][j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) {
          o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
        }
      }
    }
  }

  for (; i < N; i += blocks) {
    bool use_key = true;
    if (DO_CAUSAL) {
      use_key = i <= (N - q_seq_len + int(q_seq_idx));
    }
    if (use_key) {
      const device T* keys = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_k, block_table, i, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      const device T* values = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_v, block_table, i, kv_head_idx,
          ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
          simd_lid * v_per_thread;
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv[j] * keys[j];
      }
      score = simd_sum(score);

      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
    }
  }

  if (simd_lid == 0) {
    sp[0] = sum_exp_score;
    mp[0] = max_score;
  }

  for (int i = 0; i < v_per_thread; i++) {
    outp[i] = static_cast<T>(o[i]);
  }
)METAL";

// sdpa_vector_2pass_2. Grid: threadgroups (Hq, L), 1024 threads each.
const char* kVec2p2 = R"METAL(
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  constexpr int blocks = BLOCKS;
  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;

  const int head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int q_offset = head_idx * tpg.y + q_seq_idx;
  const device T* pp = partials + q_offset * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
  const device float* sp = sums + q_offset * blocks;
  const device float* mp = maxs + q_offset * blocks;
  device T* outp = out + q_offset * D + simd_gid * elem_per_thread;

  U sum_exp_score = 0.0;
  U max_score = -3.40282346638528859812e+38f;

  for (int b = 0; b < blocks / BN; ++b) {
    max_score = max(max_score, mp[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sp[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(mp[simd_gid] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * static_cast<U>(pp[i]);
    }
    mp += BN;
    sp += BN;
    pp += BN * D;
  }

  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      outp[i] = static_cast<T>(o[i]);
    }
  }
)METAL";

// M1 row-sharing stage 1. Same arithmetic, per row, as sdpa_vector_2pass_1 above (so the rows are bitwise
// equal to M = 1 calls), but one threadgroup streams the K/V of its (kv head, block) once for RR query rows
// per simdgroup: each key/value element is loaded once and reused for all RR rows from registers.
// `blocks` and TK come from N alone; the per-row key sequence (block_idx, block_idx + blocks, ...) and the
// reduction order are therefore independent of M. Grid: threadgroups (Hkv, 1, BLOCKS), threadgroup
// (32, gqa, Mt) and grid y = gqa * tiles; rows [(tile * Mt + z) * RR, +RR) belong to simdgroup (head, z) of row tile `tile`. q [Hq, M, D]; partials/sums/maxs laid out as in the 1-row kernel
// with L := M so kVec2p2 reduces them unchanged. meta[8] = M.
// Per-row state lives in named scalars/arrays: the text between @REP{ and }@ is replicated RR times by
// expand_rep() with @@ replaced by the row slot, so no register array is indexed dynamically.
const char* kVec2p1Rows = R"METAL(
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int blocks = BLOCKS;
  typedef float U;

  const uint3 tptg = threads_per_threadgroup;
  const uint3 tidtg = thread_position_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_lid = thread_index_in_simdgroup;

  const int N = int(meta[0]);
  const int ctx = int(meta[1]);
  const int P = int(meta[2]);
  const int page_floats = int(meta[3]);
  const int slot_base = int(meta[4]);
  const int Hkv = int(meta[5]);
  const int L = int(meta[6]);
  const int M = int(meta[8]);

  const int kv_head_idx = tid.x;
  const int k_lane_base = slot_base + kv_head_idx * D;
  const int v_lane_base = slot_base + P * Hkv * D + kv_head_idx * D;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int rbase = (int(tid.y) * int(tptg.z) + int(tidtg.z)) * RR;

  @REP{
  const int row@@ = rbase + @@;
  thread U qv@@[qk_per_thread];
  thread U o@@[v_per_thread];
  U max@@ = -3.40282346638528859812e+38f;
  U sum@@ = 0;
  {
    const device T* queries = q + (q_head_idx * M + min(row@@, M - 1)) * D + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
      qv@@[i] = static_cast<U>(scale[0]) * queries[i];
    }
    for (int i = 0; i < v_per_thread; i++) {
      o@@[i] = 0;
    }
  }
  }@

  int i = block_idx;

  for (; i + (TK - 1) * blocks < N; i += blocks * TK) {
    T k_reg[TK][qk_per_thread];
    T v_reg[TK][v_per_thread];
    for (int t = 0; t < TK; t++) {
      const device T* kp = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_k, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      const device T* vp = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_v, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
          simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        v_reg[t][j] = vp[j];
      }
    }

    if (ABL == 1) {  // measurement only: drop the K/V loads (values stay thread dependent so the ALU work remains)
      for (int t = 0; t < TK; t++) {
        for (int j = 0; j < qk_per_thread; j++) k_reg[t][j] = T(float(((i + j + t) & 7) + 1) * 0.125f);
        for (int j = 0; j < v_per_thread; j++) v_reg[t][j] = T(float(((i + j + t) & 7) + 1) * 0.125f);
      }
    }
    for (int t = 0; t < TK; t++) {
      int ii = i + t * blocks;
      @REP{
      if (row@@ < M && ii <= (N - M + row@@)) {
        U score = 0;
        for (int j = 0; j < qk_per_thread; j++) {
          score += qv@@[j] * static_cast<U>(k_reg[t][j]);
        }
        score = simd_sum(score);

        U new_max = max(max@@, score);
        U factor = fast::exp(max@@ - new_max);
        U exp_score = fast::exp(score - new_max);
        max@@ = new_max;
        sum@@ = sum@@ * factor + exp_score;
        for (int j = 0; j < v_per_thread; j++) {
          o@@[j] = o@@[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
        }
      }
      }@
    }
  }

  for (; i < N; i += blocks) {
    const device T* keys = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_k, block_table, i, kv_head_idx,
        ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
        simd_lid * qk_per_thread;
    const device T* values = rt_paged_kv_fast<T, PT, OFF32>(kv_pool, new_v, block_table, i, kv_head_idx,
        ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
        simd_lid * v_per_thread;
    @REP{
    if (row@@ < M && i <= (N - M + row@@)) {
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += qv@@[j] * keys[j];
      }
      score = simd_sum(score);

      U new_max = max(max@@, score);
      U factor = fast::exp(max@@ - new_max);
      U exp_score = fast::exp(score - new_max);

      max@@ = new_max;
      sum@@ = sum@@ * factor + exp_score;

      for (int j = 0; j < v_per_thread; j++) {
        o@@[j] = o@@[j] * factor + exp_score * values[j];
      }
    }
    }@
  }

  @REP{
  if (row@@ < M) {
    const int o_offset = q_head_idx * M + row@@;
    device T* outp = partials + o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
    if (simd_lid == 0) {
      sums[o_offset * blocks + block_idx] = sum@@;
      maxs[o_offset * blocks + block_idx] = max@@;
    }
    for (int i2 = 0; i2 < v_per_thread; i2++) {
      outp[i2] = static_cast<T>(o@@[i2]);
    }
  }
  }@
)METAL";

// Replicates every @REP{ ... }@ section n times, substituting @@ with the copy index.
std::string expand_rep(const std::string& src, int n) {
    std::string out;
    size_t pos = 0;
    for (;;) {
        const size_t a = src.find("@REP{", pos);
        if (a == std::string::npos) { out += src.substr(pos); break; }
        const size_t b = src.find("}@", a);
        out += src.substr(pos, a - pos);
        const std::string body = src.substr(a + 5, b - a - 5);
        for (int r = 0; r < n; ++r) {
            std::string c = body;
            for (size_t f; (f = c.find("@@")) != std::string::npos;) c.replace(f, 2, std::to_string(r));
            out += c;
        }
        pos = b + 2;
    }
    return out;
}

const mx::fast::CustomKernelFunction& vec1_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector", {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"}, {"out"},
        kVec1, kHeader);
    return k;
}
const mx::fast::CustomKernelFunction& vec2p1_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1", {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
        {"partials", "sums", "maxs"}, kVec2p1, kHeader);
    return k;
}
const mx::fast::CustomKernelFunction& vec2p1_rows_kernel(int rr) {
    static std::map<int, mx::fast::CustomKernelFunction> cache;
    auto it = cache.find(rr);
    if (it == cache.end())
        it = cache.emplace(rr, mx::fast::metal_kernel("rt_paged_sdpa_vector_2pass_1_rows_r" + std::to_string(rr),
                                                      {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
                                                      {"partials", "sums", "maxs"}, expand_rep(kVec2p1Rows, rr), kHeader))
                 .first;
    return it->second;
}
const mx::fast::CustomKernelFunction& vec2p2_kernel() {
    static const auto k = mx::fast::metal_kernel("rt_paged_sdpa_vector_2pass_2",
                                                 {"partials", "sums", "maxs"}, {"out"}, kVec2p2);
    return k;
}

}  // namespace

mx::array paged_sdpa(const mx::array& q, const mx::array& new_k, const mx::array& new_v, const PagedKvView& kv,
                     float scale, const PagedSdpaSelect& sel, mx::StreamOrDevice s) {
    if (sel.kind == PagedSdpaSelect::kUnsupported) throw std::invalid_argument("paged_sdpa: unsupported shape");
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.shape() != new_k.shape())
        throw std::invalid_argument("paged_sdpa: q [Hq,L,D], new_k/new_v [Hkv,n_new,D]");
    const int Hq = q.shape(0), L = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0), n_new = new_k.shape(1);
    // The L query rows are the last L of the n_new new tokens (causal offset N - L + row).
    if (n_new < L || new_k.shape(2) != D || Hkv <= 0 || Hq % Hkv != 0 || L < 1 || L > 8)
        throw std::invalid_argument("paged_sdpa: shape mismatch");
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 || kv.pool->dtype() != mx::bfloat16 ||
        kv.block_table->dtype() != mx::uint32)
        throw std::invalid_argument("paged_sdpa: bf16 q/k/v/pool and uint32 block table required");
    const int gqa = Hq / Hkv;
    const uint32_t N = kv.ctx + uint32_t(n_new);
    // meta[6] is the new-token row stride of new_k/new_v (n_new); the kernels take the
    // query-row count from the grid. For S1 calls n_new == L.
    const uint32_t meta_vals[8] = {N, kv.ctx, kv.page_tokens, kv.page_floats, kv.slot_base,
                                   uint32_t(Hkv), uint32_t(n_new), uint32_t(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const bool causal = L > 1;
    // S1-opt C1 specialisation (integer addressing only): compile-time page size for
    // power-of-two P <= 256, 32-bit offsets when every pool element index fits in uint32.
    const uint32_t P = kv.page_tokens;
    const int pt = (P > 0 && P <= 256 && (P & (P - 1)) == 0) ? int(P) : 0;
    const bool off32 = kv.pool->size() <= size_t(0xFFFFFFFFu);
    const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, *kv.block_table, meta, sc};
    if (sel.kind == PagedSdpaSelect::kVector1Pass) {
        return vec1_kernel()(ins, {mx::Shape{Hq, L, D}}, {mx::bfloat16}, {Hq * 1024, L, 1}, {1024, 1, 1},
                             {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"DO_CAUSAL", causal}, {"PT", pt}, {"OFF32", off32}}, std::nullopt,
                             false, s)[0];
    }
    const int blocks = sel.blocks;
    if (blocks <= 0 || blocks % 32 != 0) throw std::invalid_argument("paged_sdpa: blocks must be a positive multiple of 32");
    auto p1 = vec2p1_kernel()(
        ins, {mx::Shape{Hq * L * blocks * D}, mx::Shape{Hq * L * blocks}, mx::Shape{Hq * L * blocks}},
        {mx::bfloat16, mx::float32, mx::float32}, {Hkv * 32, gqa, blocks * L}, {32, gqa, L},
        {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks}, {"DO_CAUSAL", causal},
         {"PT", pt}, {"OFF32", off32}},
        std::nullopt, false, s);
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16}, {Hq * 1024, L, 1},
                           {1024, 1, 1}, {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt, false,
                           s)[0];
}

int paged_sdpa_group_rows(int Hq, int Hkv) {
    if (Hkv <= 0 || Hq % Hkv != 0) return 0;
    return std::min(8, 32 / (Hq / Hkv));
}

mx::array paged_sdpa_grouped(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                             const PagedKvView& kv, float scale, const std::string& arch, mx::StreamOrDevice s) {
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_k.shape(1) != q.shape(1))
        throw std::invalid_argument("paged_sdpa_grouped: q [Hq,L,D], new_k/new_v [Hkv,L,D]");
    const int Hq = q.shape(0), L = q.shape(1), D = q.shape(2), Hkv = new_k.shape(0);
    const int g = paged_sdpa_group_rows(Hq, Hkv);
    if (g <= 0) throw std::invalid_argument("paged_sdpa_grouped: bad head counts");
    std::vector<mx::array> outs;
    for (int r0 = 0; r0 < L; r0 += g) {
        const int r1 = std::min(L, r0 + g);
        const auto sel = paged_sdpa_select(arch, int(kv.ctx) + r1, Hq, Hkv, r1 - r0, D);
        if (sel.kind == PagedSdpaSelect::kUnsupported)
            throw std::invalid_argument("paged_sdpa_grouped: unsupported row group");
        auto qg = mx::slice(q, {0, r0, 0}, {Hq, r1, D}, s);
        auto kg = mx::slice(new_k, {0, 0, 0}, {Hkv, r1, D}, s);
        auto vg = mx::slice(new_v, {0, 0, 0}, {Hkv, r1, D}, s);
        outs.push_back(paged_sdpa(qg, kg, vg, kv, scale, sel, s));
    }
    return outs.size() == 1 ? outs[0] : mx::concatenate(outs, 1, s);
}

namespace {
int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : dflt;
}
}  // namespace

mx::array paged_sdpa_rows(const mx::array& q, const mx::array& new_k, const mx::array& new_v, const PagedKvView& kv,
                          float scale, const std::string& arch, mx::StreamOrDevice s) {
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.shape() != new_k.shape())
        throw std::invalid_argument("paged_sdpa_rows: q [Hq,M,D], new_k/new_v [Hkv,M,D]");
    const int Hq = q.shape(0), M = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0);
    if (new_k.shape(1) != M || new_k.shape(2) != D || Hkv <= 0 || Hq % Hkv != 0 || M < 1 || M > 32)
        throw std::invalid_argument("paged_sdpa_rows: shape mismatch (1 <= M <= 32, n_new == M)");
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 || kv.pool->dtype() != mx::bfloat16 ||
        kv.block_table->dtype() != mx::uint32)
        throw std::invalid_argument("paged_sdpa_rows: bf16 q/k/v/pool and uint32 block table required");
    const int gqa = Hq / Hkv;
    // `blocks` is the split count of the M = 1 decode at the first new token (N = ctx + 1, L = 1): a function of the
    // context length only, never of M. Every row then reduces over the same split sequence as its M = 1 call.
    const auto sel = paged_sdpa_select(arch, int(kv.ctx) + 1, Hq, Hkv, 1, D);
    if (sel.kind != PagedSdpaSelect::kVector2Pass)
        throw std::invalid_argument("paged_sdpa_rows: M=1 selection is not the 2-pass vector kernel");
    const int blocks = sel.blocks;
    // Rows per simdgroup RR (power of two; default 1, RT_ROWS_R to tune) and Mt row slots per threadgroup, limited
    // to 32 simdgroups (gqa * Mt <= 32); rows beyond that go to further row tiles (grid y) of the same launch.
    // None of this affects a row's arithmetic: `blocks`, TK and each row's key sequence are fixed above.
    int rr = 1;
    while (rr < std::min(M, std::max(1, env_int("RT_ROWS_R", 1)))) rr *= 2;
    if (gqa > 32) throw std::invalid_argument("paged_sdpa_rows: gqa > 32");
    const int mt = std::min((M + rr - 1) / rr, 32 / gqa);
    const int tiles = (M + mt * rr - 1) / (mt * rr);
    const int tk = env_int("RT_ROWS_TK", 4);
    const uint32_t N = kv.ctx + uint32_t(M);
    const uint32_t meta_vals[9] = {N, kv.ctx, kv.page_tokens, kv.page_floats, kv.slot_base,
                                   uint32_t(Hkv), uint32_t(M), uint32_t(gqa), uint32_t(M)};
    mx::array meta(meta_vals, mx::Shape{9}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const uint32_t P = kv.page_tokens;
    const int pt = (P > 0 && P <= 256 && (P & (P - 1)) == 0) ? int(P) : 0;
    const bool off32 = kv.pool->size() <= size_t(0xFFFFFFFFu);
    const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, *kv.block_table, meta, sc};
    auto p1 = vec2p1_rows_kernel(rr)(
        ins, {mx::Shape{Hq * M * blocks * D}, mx::Shape{Hq * M * blocks}, mx::Shape{Hq * M * blocks}},
        {mx::bfloat16, mx::float32, mx::float32}, {Hkv * 32, gqa * tiles, blocks * mt}, {32, gqa, mt},
        {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", tk}, {"BLOCKS", blocks}, {"RR", rr}, {"ABL", env_int("RT_ROWS_ABL", 0)}, {"PT", pt},
         {"OFF32", off32}},
        std::nullopt, false, s);
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, M, D}}, {mx::bfloat16}, {Hq * 1024, M, 1},
                           {1024, 1, 1}, {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt, false,
                           s)[0];
}

}  // namespace rt

// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_paged_sdpa.cpp.
// Intake IR-A-PAGED-01 (ONE_MIND.md 4.6).
//
// S1 paged decode attention. See rt_paged_sdpa.h.
//
// The kernel bodies below are MLX 0.32.5 kernels/sdpa_vector.h
// (sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_2) with these changes
// only:
//   - K/V pointers are computed per key index by rt_paged_kv_fast() instead of
//     being advanced by a fixed stride;
//   - mask, sinks, window and query_transposed paths are dropped (callers
//     never use them; paged_sdpa_select refuses such shapes by name);
//   - function constants become template arguments; Limits<float>::finite_min
//     is written as its value, -3.40282346638528859812e+38f.
// Arithmetic, its order, fast::exp and the reductions are unchanged, so the
// output can be bitwise equal to mx::fast::scaled_dot_product_attention on the
// same values laid out contiguously.
#include "rt_paged_sdpa.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>

#include "metal_cpp/Metal/MTLComputePipeline.hpp"
#include "mlx/backend/common/custom_kernel.h"

namespace MTL {
class Library;
class Function;
enum DataType : unsigned long;
}  // namespace MTL

namespace mlx::core::metal {
class Device {
 public:
    MTL::Library* get_library(const std::string& name, const fast::CompileOptions& options,
                              const std::function<std::string(void)>& builder);
    void* get_kernel(const std::string& base_name, MTL::Library* lib, const std::string& hash_name,
                     const std::vector<std::tuple<const void*, MTL::DataType, unsigned long>>& consts,
                     const std::vector<MTL::Function*>& linked);
};
Device& device(mlx::core::Device);
}  // namespace mlx::core::metal
#endif

namespace mx = mlx::core;

namespace rt {
namespace {

PagedSdpaSelect unsup(const std::string& msg) {
    PagedSdpaSelect sel;
    sel.kind = PagedSdpaSelect::kUnsupported;
    sel.blocks = 0;
    sel.refusal = msg;
    return sel;
}

bool is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

// Common shape checks shared by paged_sdpa_select and paged_sdpa_select_with_blocks.
// Returns true if eligible for vector SDPA, setting `two_pass` and `default_blocks`.
// Returns false and populates `err` with `<site>: <what> (<k>=<v>, ...)` otherwise.
bool validate_vector_shape(const char* site, const std::string& arch, int N, int Hq, int Hkv,
                           int L, int D, bool& two_pass, int& default_blocks, std::string& err) {
    auto fail = [&](const std::string& detail) {
        err = std::string(site) + ": " + detail;
        return false;
    };
    if (arch.empty()) return fail("empty GPU architecture string (arch=\"\")");
    if (N <= 0) return fail("key length N must be positive (N=" + std::to_string(N) + ")");
    if (L < 1 || L > 8)
        return fail("query length L outside vector range 1..8 (L=" + std::to_string(L) + ")");
    if (Hkv <= 0)
        return fail("kv head count Hkv must be positive (Hkv=" + std::to_string(Hkv) + ")");
    if (Hq <= 0 || Hq % Hkv != 0)
        return fail("query heads Hq must be a positive multiple of Hkv (Hq=" + std::to_string(Hq) +
                    ", Hkv=" + std::to_string(Hkv) + ")");
    if (!(D == 64 || D == 96 || D == 128 || D == 256))
        return fail("head dim D not in {64, 96, 128, 256} (D=" + std::to_string(D) + ")");
    const int gqa = Hq / Hkv;
    if (L > N)
        return fail("query length L exceeds key length N (L=" + std::to_string(L) +
                    ", N=" + std::to_string(N) + ")");
    if (L * gqa > 32)
        return fail("L * gqa exceeds vector simdgroup limit 32 (L=" + std::to_string(L) +
                    ", gqa=" + std::to_string(gqa) + ", product=" + std::to_string(L * gqa) + ")");

    const char devc = arch.back();
    two_pass = ((devc == 'd' || devc == 's') && N >= 1024) || (Hkv < Hq && N >= 4096);
    if (!two_pass) {
        default_blocks = 0;
        return true;
    }

    // MLX routes these shapes to sdpa_vector_2pass_1_gqa; not ported.
    const bool gqa_dims = (gqa == 8 && (D == 64 || D == 128)) || ((gqa == 12 || gqa == 16) && D == 128);
    if (L == 1 && gqa_dims && N >= 8192) {
        return fail("shape routes to unported sdpa_vector_2pass_1_gqa (L=" + std::to_string(L) +
                    ", gqa=" + std::to_string(gqa) + ", D=" + std::to_string(D) +
                    ", N=" + std::to_string(N) + ")");
    }

    const int n_simds = gqa * L;
    if (devc == 's') {
        default_blocks = 64;
        if (N > 1024 && n_simds > 4) {
            if (N <= 8192) default_blocks = 128;
            else if (N <= 32768) default_blocks = 256;
            else if (N <= 65536) default_blocks = 512;
            else default_blocks = 1024;
        }
    } else if (devc == 'd') {
        default_blocks = 128;
        if (n_simds <= 2 && N > 8192) {
            default_blocks = 256;
        } else if (n_simds >= 6) {
            if (N >= 16384 && N < 65536) default_blocks = 512;
            else if (N >= 65536) default_blocks = 1024;
        }
    } else {
        default_blocks = n_simds >= 4 ? 64 : 32;
    }
    return true;
}

void validate_kv_view(const char* site, const PagedKvView& kv, int Hkv, int D) {
    auto fail = [&](const std::string& detail) {
        throw std::invalid_argument(std::string(site) + ": " + detail);
    };
    if (!kv.pool) fail("kv.pool is null");
    if (!kv.block_table) fail("kv.block_table is null");
    if (kv.page_tokens == 0) fail("page_tokens must be positive (page_tokens=0)");
    if (kv.pool->ndim() != 2)
        fail("kv.pool must be 2D [pages, page_floats] (ndim=" + std::to_string(kv.pool->ndim()) + ")");
    if (kv.block_table->ndim() != 1)
        fail("kv.block_table must be 1D [num_blocks] (ndim=" +
             std::to_string(kv.block_table->ndim()) + ")");
    if (kv.pool->dtype() != mx::bfloat16) fail("kv.pool must be bfloat16");
    if (kv.block_table->dtype() != mx::uint32) fail("kv.block_table must be uint32");
    if (kv.page_floats == 0 || static_cast<uint64_t>(kv.pool->shape(1)) != kv.page_floats)
        fail("kv.page_floats disagrees with kv.pool.shape(1) (page_floats=" +
             std::to_string(kv.page_floats) + ", pool_cols=" + std::to_string(kv.pool->shape(1)) +
             ")");
    const uint64_t slot_elems = 2ULL * kv.page_tokens * static_cast<uint64_t>(Hkv) * static_cast<uint64_t>(D);
    if (static_cast<uint64_t>(kv.slot_base) + slot_elems > kv.page_floats)
        fail("layer slot exceeds page_floats (slot_base=" + std::to_string(kv.slot_base) +
             ", slot_elems=" + std::to_string(slot_elems) +
             ", page_floats=" + std::to_string(kv.page_floats) + ")");
    if (kv.pool->size() > size_t(0xFFFFFFFFu)) {
        fail("kv.pool exceeds 32-bit element address limit 2^32-1 (pool_size=" +
             std::to_string(kv.pool->size()) + "); 64-bit pool addressing is unverified");
    }
    if (kv.ctx > 0) {
        const uint64_t needed_blocks = (static_cast<uint64_t>(kv.ctx) + kv.page_tokens - 1) / kv.page_tokens;
        if (static_cast<uint64_t>(kv.block_table->shape(0)) < needed_blocks)
            fail("kv.block_table too short for ctx (blocks=" +
                 std::to_string(kv.block_table->shape(0)) +
                 ", needed=" + std::to_string(needed_blocks) + ", ctx=" + std::to_string(kv.ctx) +
                 ", page_tokens=" + std::to_string(kv.page_tokens) + ")");
    }
}

// Every page a single table names is a page of the pool (audit 2026-12-28, D1). The kernels read bt[blk] with no
// bound, so a page past the pool was a read outside it; paged_sdpa_streams already refused one, the single-table entry
// points did not. Checked on the host, as the streams form checks its tables: a table holds at most a context's pages,
// and the engine builds every table it passes here from host data, so it is already available and reading it waits
// for no launch. Every entry is checked, padding included (the engine pads with page 0). Inside mx::compile the table
// is the program's input, a tracer with no values yet: the values each replay is fed are a plan's pages, which
// rt_plan_validator.cpp refuses past the pool's page count before any step, and the trace itself cannot read them.
void validate_table_pages(const char* site, const PagedKvView& kv) {
    if (kv.block_table->is_tracer() || kv.block_table->size() == 0) return;
    mx::array t = *kv.block_table;
    t.eval();
    if (!t.flags().row_contiguous) {
        t = mx::contiguous(t);
        t.eval();
    }
    const uint32_t* bt = t.data<uint32_t>();
    const uint64_t pages = static_cast<uint64_t>(kv.pool->shape(0));
    for (size_t b = 0; b < t.size(); ++b)
        if (bt[b] >= pages)
            throw std::invalid_argument(std::string(site) + ": block table names a page outside the pool (block=" +
                                        std::to_string(b) + ", page=" + std::to_string(bt[b]) +
                                        ", pages=" + std::to_string(pages) + ")");
}

const char* kHeader = R"METAL(
// S1-opt C1: address of key/value element row for token i of kv head `kvh`.
// Tokens [0, ctx) live in pages; [ctx, N) in new_kv [Hkv, L, D].
// Compile-time page size when PT > 0 (power-of-two P <= 1024; cap raised from 256 for the PR-PAGED-3 page-size sweep), loop-invariant
// lane_base = slot_base + plane*P*Hkv*D + kvh*D, and 32-bit pool offsets
// (validate_kv_view enforces pool.size() <= 2^32 - 1). Integer-only: no float changes.
template <typename T, int PT, typename BT>
METAL_FUNC const device T* rt_paged_kv_fast(const device T* pool, const device T* new_kv,
                                            BT bt, int i, int kvh, int ctx, int P, int page_floats,
                                            int lane_base, int row_stride, int L, int D) {
  if (i < ctx) {
    const uint ui = uint(i);
    const uint blk = PT > 0 ? ui / uint(PT) : ui / uint(P);
    const uint pos = PT > 0 ? ui % uint(PT) : ui - blk * uint(P);
    return pool + (uint(bt[blk]) * uint(page_floats) + uint(lane_base) + pos * uint(row_stride));
  }
  return new_kv + (ulong(kvh) * ulong(L) + ulong(i - ctx)) * ulong(D);
}
)METAL";

// sdpa_vector (one pass). One group per query row: 32 simdgroups of 32 lanes when the
// pipeline allows that reduction. A smaller group would change the reduction order.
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
      const device T* keys = rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table, i, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      const device T* values = rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table, i, kv_head_idx,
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
      const device T* kp = rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      const device T* vp = rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table, i + t * blocks, kv_head_idx,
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
      const device T* keys = rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table, i, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      const device T* values = rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table, i, kv_head_idx,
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

// PR-PAGED-3 arm R2 (extents): the first pass of the two-pass kernel with the block table
// replaced by runs of physically adjacent pages. runs = [first token, length, first page] per
// run, covering [0, ctx) in order. Each thread's key index only grows, so it keeps a run cursor:
// a key costs one compare against the run end, and the run table is read only when the cursor
// crosses into the next run. Inside a run, token rel sits in page run_page + rel / PT at row
// rel % PT (pages hold K then V, so a run is flat per page, not per token). One address serves K
// and V (V is P * Hkv * D after K in a page). Cached keys [0, ctx) come first, then the new keys
// [ctx, N) from new_k / new_v: the same ascending order per thread as the shipped kernel, and
// the same per-key arithmetic, so the reduction is unchanged. PT is a compile-time page size.
const char* kVec2p1Runs = R"METAL(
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
  const int page_floats = int(meta[3]);
  const int slot_base = int(meta[4]);
  const int Hkv = int(meta[5]);
  const int L = int(meta[6]);

  const int kv_head_idx = tid.x;
  const uint k_lane = uint(slot_base + kv_head_idx * D) + simd_lid * qk_per_thread;
  const uint v_skip = uint(PT * Hkv * D);
  const uint row_stride = uint(Hkv * D);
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

  int r = 0;
  int run_first = 0;
  int run_end = 0;
  uint run_page = 0;
  if (ctx > 0) {
    run_first = int(runs[0]);
    run_end = run_first + int(runs[1]);
    run_page = runs[2];
  }

  int i = block_idx;

  for (; i + (TK - 1) * blocks < ctx; i += blocks * TK) {
    uint kofs[TK];
    for (int t = 0; t < TK; t++) {
      const int ii = i + t * blocks;
      while (ii >= run_end) {
        ++r;
        run_first = int(runs[3 * r]);
        run_end = run_first + int(runs[3 * r + 1]);
        run_page = runs[3 * r + 2];
      }
      const uint rel = uint(ii - run_first);
      kofs[t] = (run_page + rel / uint(PT)) * uint(page_floats) + k_lane + (rel % uint(PT)) * row_stride;
    }
    T k_reg[TK][qk_per_thread];
    T v_reg[TK][v_per_thread];
    for (int t = 0; t < TK; t++) {
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kv_pool[kofs[t] + j];
      }
    }
    for (int t = 0; t < TK; t++) {
      for (int j = 0; j < v_per_thread; j++) {
        v_reg[t][j] = kv_pool[kofs[t] + v_skip + j];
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
      const device T* keys;
      const device T* values;
      if (i < ctx) {
        while (i >= run_end) {
          ++r;
          run_first = int(runs[3 * r]);
          run_end = run_first + int(runs[3 * r + 1]);
          run_page = runs[3 * r + 2];
        }
        const uint rel = uint(i - run_first);
        const uint ko = (run_page + rel / uint(PT)) * uint(page_floats) + k_lane + (rel % uint(PT)) * row_stride;
        keys = kv_pool + ko;
        values = kv_pool + ko + v_skip;
      } else {
        const ulong no = (ulong(kv_head_idx) * ulong(L) + ulong(i - ctx)) * ulong(D);
        keys = new_k + no + simd_lid * qk_per_thread;
        values = new_v + no + simd_lid * v_per_thread;
      }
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

// PR-PAGED-5 arm W (write-first). Step one writes the new token's K and V rows into their slot of
// their page on the GPU: the same bytes, at the same offsets, as the host row write of the served
// executor (rt_mlx_model_executor.cpp, rt_scatter_kv_rows: K at slot_base + pos * Hkv * D, V at
// slot_base + (P + pos) * Hkv * D). The pool is an input of both kernels and is written through a
// const_cast; the read kernel takes the write's token as an input so MLX orders it after the write.
// F1 (audit, 2026-12-17): writing into an MLX input through const_cast is for the PR-PAGED-5
// bench only; a served form must own the pool as an output (or a donated buffer) before it ships.
const char* kWriteNew = R"METAL(
  const uint e = thread_position_in_grid.x;
  const uint hd = meta[0];
  device T* p = const_cast<device T*>(kv_pool);
  if (e < hd) {
    p[meta[1] + e] = new_k[e];
    p[meta[2] + e] = new_v[e];
  }
  if (e == 0) {
    done[0] = 0u;
  }
)METAL";

// Step two: the shipped first pass reading every key, the new one included, through the block
// table; no new_k / new_v path and no branch on the key index. PT is a compile-time page size.
const char* kHeaderAll = R"METAL(
template <typename T, int PT, typename BT>
METAL_FUNC const device T* rt_paged_kv_fast(const device T* pool, const device T* new_kv,
                                            BT bt, int i, int kvh, int ctx, int P, int page_floats,
                                            int lane_base, int row_stride, int L, int D) {
  const uint ui = uint(i);
  return pool + (uint(bt[ui / uint(PT)]) * uint(page_floats) + uint(lane_base) + (ui % uint(PT)) * uint(row_stride));
}
)METAL";

// sdpa_vector_2pass_2. One group per query row. The reduction is 32 simdgroups of 32
// lanes; it is launched only when the pipeline reports room for all of them.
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

// Row-sharing stage 1 (lossless, no ABL branch). Same per-row arithmetic as
// sdpa_vector_2pass_1 above so every row is bitwise equal to M = 1 paged_sdpa.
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
      const device T* kp = rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
          simd_lid * qk_per_thread;
      for (int j = 0; j < qk_per_thread; j++) {
        k_reg[t][j] = kp[j];
      }
    }
    for (int t = 0; t < TK; t++) {
      const device T* vp = rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table, i + t * blocks, kv_head_idx,
          ctx, P, page_floats, v_lane_base, Hkv * D, L, D) +
          simd_lid * v_per_thread;
      for (int j = 0; j < v_per_thread; j++) {
        v_reg[t][j] = vp[j];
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
    const device T* keys = rt_paged_kv_fast<T, PT>(kv_pool, new_k, block_table, i, kv_head_idx,
        ctx, P, page_floats, k_lane_base, Hkv * D, L, D) +
        simd_lid * qk_per_thread;
    const device T* values = rt_paged_kv_fast<T, PT>(kv_pool, new_v, block_table, i, kv_head_idx,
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

std::string expand_rep(const std::string& src, int n) {
    std::string out;
    size_t pos = 0;
    for (;;) {
        const size_t a = src.find("@REP{", pos);
        if (a == std::string::npos) {
            out += src.substr(pos);
            break;
        }
        const size_t b = src.find("}@", a);
        if (b == std::string::npos) {
            throw std::logic_error("paged_sdpa: unmatched @REP{ marker in kernel source");
        }
        out += src.substr(pos, a - pos);
        const std::string body = src.substr(a + 5, b - a - 5);
        for (int r = 0; r < n; ++r) {
            std::string c = body;
            for (size_t f; (f = c.find("@@")) != std::string::npos;) {
                c.replace(f, 2, std::to_string(r));
            }
            out += c;
        }
        pos = b + 2;
    }
    return out;
}

const mx::fast::CustomKernelFunction& vec1_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector", {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
        {"out"}, kVec1, kHeader);
    return k;
}

const mx::fast::CustomKernelFunction& vec2p1_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1",
        {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
        {"partials", "sums", "maxs"}, kVec2p1, kHeader);
    return k;
}

const mx::fast::CustomKernelFunction& vec2p1_rows_kernel(int rr) {
    static std::map<int, mx::fast::CustomKernelFunction> cache;
    auto it = cache.find(rr);
    if (it == cache.end()) {
        it = cache
                 .emplace(rr, mx::fast::metal_kernel(
                                  "rt_paged_sdpa_vector_2pass_1_rows_r" + std::to_string(rr),
                                  {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
                                  {"partials", "sums", "maxs"}, expand_rep(kVec2p1Rows, rr),
                                  kHeader))
                 .first;
    }
    return it->second;
}

const mx::fast::CustomKernelFunction& vec2p2_kernel() {
    static const auto k = mx::fast::metal_kernel("rt_paged_sdpa_vector_2pass_2",
                                                 {"partials", "sums", "maxs"}, {"out"}, kVec2p2);
    return k;
}

const mx::fast::CustomKernelFunction& vec2p1_runs_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1_runs",
        {"q", "kv_pool", "new_k", "new_v", "runs", "meta", "scale"},
        {"partials", "sums", "maxs"}, kVec2p1Runs);
    return k;
}

const mx::fast::CustomKernelFunction& write_new_kernel() {
    static const auto k = mx::fast::metal_kernel("rt_paged_write_new", {"kv_pool", "new_k", "new_v", "meta"},
                                                 {"done"}, kWriteNew);
    return k;
}

const mx::fast::CustomKernelFunction& vec2p1_all_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1_all",
        {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale", "dep"},
        {"partials", "sums", "maxs"}, std::string("  if (dep[0] != 0u) { return; }\n") + kVec2p1,
        kHeaderAll);
    return k;
}

// Simd width (BD in the shaders) and the second-stage / one-pass reduction width (BN).
// The product is the threadgroup those kernels were written for. It is not a device limit.
constexpr int kLanes = 32;
constexpr int kPass2Simds = 32;

std::string indexed_copy(const char* src, const char* from, const char* to) {
    std::string s(src);
    const std::string old(from);
    const auto p = s.find(old);
    if (p == std::string::npos) {
        throw std::logic_error("paged_sdpa: tiled kernel is missing its index block");
    }
    s.replace(p, old.size(), to);
    return s;
}

const char* kPass1Index = R"METAL(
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
  const int q_batch_head_idx = (batch_idx * num_q_heads + q_head_idx);)METAL";

// Same key order as kVec2p1. Query heads and rows that do not fit in one group
// move to other groups. A whole simdgroup returns together, before any simd op.
const char* kPass1IndexTiled = R"METAL(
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
  const int gqa_factor = GQA;
  const int q_seq_len = QL;
  const int seq_tile = int(tid.z) / blocks;
  const int block_idx = int(tid.z) - seq_tile * blocks;
  const int q_in_gqa = int(tid.y) * int(tptg.y) + int(tidtg.y);
  const int q_seq_idx = seq_tile * int(tptg.z) + int(tidtg.z);
  if (q_in_gqa >= gqa_factor || q_seq_idx >= q_seq_len) {
    return;
  }
  const int q_head_idx = gqa_factor * kv_head_idx + q_in_gqa;
  const int q_batch_head_idx = q_head_idx;)METAL";

const std::string& pass1_tiled_source() {
    static const std::string src = indexed_copy(kVec2p1, kPass1Index, kPass1IndexTiled);
    return src;
}

const mx::fast::CustomKernelFunction& vec2p1_tiled_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1_tiled",
        {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
        {"partials", "sums", "maxs"}, pass1_tiled_source(), kHeader);
    return k;
}

const char* kRowsIndex = R"METAL(
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int rbase = (int(tid.y) * int(tptg.z) + int(tidtg.z)) * RR;)METAL";

// Same per-row key order. Heads that do not fit share the group axis with row tiles.
const char* kRowsIndexTiled = R"METAL(
  const int block_idx = tid.z;
  const int gqa_factor = GQA;
  const int gy = int(tptg.y);
  const int head_tiles = (gqa_factor + gy - 1) / gy;
  const int head_tile = int(tid.y) % head_tiles;
  const int row_tile = int(tid.y) / head_tiles;
  const int q_in_gqa = head_tile * gy + int(tidtg.y);
  if (q_in_gqa >= gqa_factor) {
    return;
  }
  const int q_head_idx = gqa_factor * kv_head_idx + q_in_gqa;
  const int rbase = (row_tile * int(tptg.z) + int(tidtg.z)) * RR;)METAL";

const mx::fast::CustomKernelFunction& vec2p1_rows_tiled_kernel(int rr) {
    static std::map<int, mx::fast::CustomKernelFunction> cache;
    auto it = cache.find(rr);
    if (it == cache.end()) {
        const std::string body = indexed_copy(expand_rep(kVec2p1Rows, rr).c_str(), kRowsIndex, kRowsIndexTiled);
        it = cache
                 .emplace(rr, mx::fast::metal_kernel(
                                  "rt_paged_sdpa_vector_2pass_1_rows_tiled_r" + std::to_string(rr),
                                  {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"},
                                  {"partials", "sums", "maxs"}, body, kHeader))
                 .first;
    }
    return it->second;
}

// Packet ATT (ONE_MIND.md B1-BATCH-M2): one new token of each of M sequences in one launch. The bodies of kVec1 and
// kVec2p1 with their index block replaced and nothing else: every simdgroup computes what it computes in its sequence's
// own launch. meta holds kStreamMeta numbers a launched sequence: the eight of paged_sdpa, then where its block table
// starts in block_table and which row of q, new_k and new_v is its own.
constexpr int kStreamMeta = 10;

const char* kVec1StreamsFrom = R"METAL(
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
  const int kv_head_idx = q_batch_head_idx / gqa_factor;)METAL";

const char* kVec1StreamsTo = R"METAL(
  const int q_batch_head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int stream = q_batch_head_idx / (KVH * GQA);
  const int sm = stream * 10;
  const int N = int(meta[sm + 0]);
  const int ctx = int(meta[sm + 1]);
  const int P = int(meta[sm + 2]);
  const int page_floats = int(meta[sm + 3]);
  const int slot_base = int(meta[sm + 4]);
  const int Hkv = KVH;
  const int L = int(meta[sm + 6]);
  const int table_at = int(meta[sm + 8]);
  const int from = int(meta[sm + 9]);
  const int new_at = from * KVH * L * D;
  const int q_head_idx = q_batch_head_idx - stream * KVH * GQA;
  const int kv_head_idx = q_head_idx / GQA;)METAL";

// Heads that do not fit in one group move to other groups, as in kPass1IndexTiled; a group that holds them all is tile 0.
const char* kPass1IndexStreams = R"METAL(
  const uint simd_lid = thread_index_in_simdgroup;

  const int stream = int(tid.x) / KVH;
  const int sm = stream * 10;
  const int N = int(meta[sm + 0]);
  const int ctx = int(meta[sm + 1]);
  const int P = int(meta[sm + 2]);
  const int page_floats = int(meta[sm + 3]);
  const int slot_base = int(meta[sm + 4]);
  const int Hkv = KVH;
  const int L = int(meta[sm + 6]);
  const int table_at = int(meta[sm + 8]);
  const int from = int(meta[sm + 9]);
  const int new_at = from * KVH * L * D;

  const int kv_head_idx = int(tid.x) - stream * KVH;
  const int k_lane_base = slot_base + kv_head_idx * D;
  const int v_lane_base = slot_base + P * Hkv * D + kv_head_idx * D;
  const int q_seq_len = 1;
  const int q_seq_idx = 0;
  const int block_idx = int(tid.z);
  const int q_in_gqa = int(tid.y) * int(tptg.y) + int(tidtg.y);
  if (q_in_gqa >= GQA) {
    return;
  }
  const int q_head_idx = GQA * kv_head_idx + q_in_gqa;
  const int q_batch_head_idx = stream * KVH * GQA + q_head_idx;)METAL";

// The reads of q, new_k, new_v and block_table, moved to the sequence's own rows of each.
std::string stream_reads(std::string s) {
    const auto all = [&](const std::string& from, const std::string& to, int times) {
        int n = 0;
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size(), ++n) s.replace(p, from.size(), to);
        if (n != times) throw std::logic_error("paged_sdpa_streams: the kernel body reads '" + from + "' elsewhere than expected");
    };
    const int loops = s.find("k_reg") == std::string::npos ? 1 : 2;
    all("(kv_pool, new_k, block_table,", "(kv_pool, new_k + new_at, block_table + table_at,", loops);
    all("(kv_pool, new_v, block_table,", "(kv_pool, new_v + new_at, block_table + table_at,", loops);
    all("queries = q + o_offset * D", "queries = q + (from * KVH * GQA + q_head_idx) * D", 1);
    return s;
}

const mx::fast::CustomKernelFunction& vec1_streams_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_streams", {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"}, {"out"},
        stream_reads(indexed_copy(kVec1, kVec1StreamsFrom, kVec1StreamsTo)), kHeader);
    return k;
}

const mx::fast::CustomKernelFunction& vec2p1_streams_kernel() {
    static const auto k = mx::fast::metal_kernel(
        "rt_paged_sdpa_vector_2pass_1_streams",
        {"q", "kv_pool", "new_k", "new_v", "block_table", "meta", "scale"}, {"partials", "sums", "maxs"},
        stream_reads(indexed_copy(kVec2p1, kPass1Index, kPass1IndexStreams)), kHeader);
    return k;
}

struct TileYZ {
    int y = 0;
    int z = 0;
};

// Largest (y, z) with y <= y_full, z <= z_full and lanes * y * z <= maximum.
TileYZ choose_tile(int maximum, int y_full, int z_full) {
    TileYZ best;
    if (y_full < 1 || z_full < 1 || maximum < kLanes) return best;
    int score = 0;
    for (int y = y_full; y >= 1; --y) {
        if (kLanes * y > maximum) continue;
        const int z_cap = maximum / (kLanes * y);
        if (z_cap < 1) continue;
        const int z = std::min(z_full, z_cap);
        if (y * z > score) {
            score = y * z;
            best.y = y;
            best.z = z;
        }
    }
    return best;
}

#if defined(__APPLE__)

// True when the image path's last component is exactly libmlx.dylib. A
// substring match would also take "notlibmlx.dylib.bak/other" (outside audit
// 2026-12-19, ONE_MIND.md 8.4.21).
bool is_libmlx_image(const char* image) {
    if (image == nullptr) return false;
    const char* slash = std::strrchr(image, '/');
    return std::strcmp(slash == nullptr ? image : slash + 1, "libmlx.dylib") == 0;
}

// The symbol table walk reads the image dyld mapped for this process. dyld
// has already accepted the file, so a malformed table here is a fault in the
// image, and each read is still bounded: a load command must lie inside
// sizeofcmds and be at least a load_command, and a string offset must lie
// inside the string table. A broken bound is refused by name, not walked.
template <typename Fn>
Fn resolve_mlx_local(const char* symbol) {
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char* image = _dyld_get_image_name(i);
        if (!is_libmlx_image(image)) continue;
        auto* mh = reinterpret_cast<const mach_header_64*>(_dyld_get_image_header(i));
        if (mh == nullptr || mh->magic != MH_MAGIC_64) {
            throw std::runtime_error(
                "paged_sdpa: libmlx image header is not a 64-bit Mach-O header; its symbol "
                "table is not read");
        }
        const intptr_t slide = _dyld_get_image_vmaddr_slide(i);
        const uint8_t* cursor = reinterpret_cast<const uint8_t*>(mh) + sizeof(mach_header_64);
        uint64_t left = mh->sizeofcmds;
        const symtab_command* sym = nullptr;
        const segment_command_64* linkedit = nullptr;
        for (uint32_t c = 0; c < mh->ncmds; ++c) {
            if (left < sizeof(load_command)) {
                throw std::runtime_error(
                    "paged_sdpa: libmlx load commands run past sizeofcmds (command=" +
                    std::to_string(c) + ", ncmds=" + std::to_string(mh->ncmds) + ")");
            }
            auto* cmd = reinterpret_cast<const load_command*>(cursor);
            if (cmd->cmdsize < sizeof(load_command) || cmd->cmdsize > left) {
                throw std::runtime_error(
                    "paged_sdpa: libmlx load command has a size outside the command area "
                    "(command=" + std::to_string(c) + ", cmdsize=" +
                    std::to_string(cmd->cmdsize) + ", left=" + std::to_string(left) + ")");
            }
            if (cmd->cmd == LC_SYMTAB && cmd->cmdsize >= sizeof(symtab_command)) {
                sym = reinterpret_cast<const symtab_command*>(cmd);
            }
            if (cmd->cmd == LC_SEGMENT_64 && cmd->cmdsize >= sizeof(segment_command_64)) {
                auto* seg = reinterpret_cast<const segment_command_64*>(cmd);
                if (std::strncmp(seg->segname, "__LINKEDIT", sizeof(seg->segname)) == 0) {
                    linkedit = seg;
                }
            }
            cursor += cmd->cmdsize;
            left -= cmd->cmdsize;
        }
        if (sym == nullptr || linkedit == nullptr) continue;
        const uintptr_t linkedit_base =
            static_cast<uintptr_t>(slide) + linkedit->vmaddr - linkedit->fileoff;
        auto* nl = reinterpret_cast<const nlist_64*>(linkedit_base + sym->symoff);
        const char* strs = reinterpret_cast<const char*>(linkedit_base + sym->stroff);
        const size_t want = std::strlen(symbol);
        for (uint32_t s = 0; s < sym->nsyms; ++s) {
            const uint32_t at = nl[s].n_un.n_strx;
            // The name and its terminator must lie inside the string table.
            if (at >= sym->strsize || sym->strsize - at <= want) continue;
            if (std::memcmp(strs + at, symbol, want + 1) == 0) {
                return reinterpret_cast<Fn>(static_cast<uintptr_t>(nl[s].n_value) +
                                            static_cast<uintptr_t>(slide));
            }
        }
    }
    return nullptr;
}

const char* mlx_metal_utils() {
    using UtilsFn = const char* (*)();
    static const UtilsFn fn =
        resolve_mlx_local<UtilsFn>("__ZN3mlx4core5metal5utilsEv");
    if (fn == nullptr) {
        throw std::runtime_error(
            "paged_sdpa: libmlx has no metal::utils symbol; the pipeline cannot be read");
    }
    return fn();
}

unsigned long pso_thread_maximum(void* pso) {
    if (pso == nullptr) {
        throw std::runtime_error(
            "paged_sdpa: MTL::ComputePipelineState::maxTotalThreadsPerThreadgroup is unavailable "
            "(pipeline is null)");
    }
    // Public metal-cpp method. It is the pipeline's own maximum, not a
    // number taken from the architecture string.
    return static_cast<MTL::ComputePipelineState*>(pso)->maxTotalThreadsPerThreadgroup();
}

struct CoutCapture {
    std::stringstream buf;
    std::streambuf* old;
    CoutCapture() : old(std::cout.rdbuf(buf.rdbuf())) {}
    ~CoutCapture() { std::cout.rdbuf(old); }
    CoutCapture(const CoutCapture&) = delete;
    CoutCapture& operator=(const CoutCapture&) = delete;
};

std::string metal_source_from_verbose(const std::string& printed) {
    const std::string open = "```\n";
    const auto a = printed.find(open);
    const auto b = a == std::string::npos ? std::string::npos : printed.find("\n```", a + open.size());
    if (a == std::string::npos || b == std::string::npos) {
        throw std::logic_error("paged_sdpa: Metal kernel source was not printed");
    }
    return printed.substr(a + open.size(), b - (a + open.size()));
}

std::string metal_function_name(const std::string& source) {
    const std::string mark = "[[kernel]] void ";
    const auto a = source.find(mark);
    if (a == std::string::npos) {
        throw std::logic_error("paged_sdpa: compiled kernel has no function name");
    }
    const auto b = source.find('(', a + mark.size());
    if (b == std::string::npos) {
        throw std::logic_error("paged_sdpa: compiled kernel name is truncated");
    }
    return source.substr(a + mark.size(), b - (a + mark.size()));
}

std::string pipeline_cache_key(
    const char* site,
    const std::vector<mx::array>& inputs,
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& templ) {
    std::ostringstream key;
    key << site;
    for (const auto& in : inputs) {
        key << '|';
        if (in.dtype() == mx::bfloat16) key << 'b';
        else if (in.dtype() == mx::float32) key << 'f';
        else if (in.dtype() == mx::uint32) key << 'u';
        // Any other type is keyed by its own id and width, so two types this
        // table does not name never share a row.
        else key << 'x' << static_cast<int>(in.dtype().val()) << '.' << int(in.dtype().size());
        key << (in.ndim() == 0 ? 's' : in.size() < 8 ? 'c' : 'd');
    }
    for (const auto& [name, arg] : templ) {
        key << '|' << name << '=';
        if (const auto* i = std::get_if<int>(&arg)) key << *i;
        else if (const auto* b = std::get_if<bool>(&arg)) key << (*b ? 't' : 'f');
        else if (const auto* d = std::get_if<mx::Dtype>(&arg)) {
            if (*d == mx::bfloat16) key << "bf16";
            else if (*d == mx::float32) key << "f32";
            else key << "other" << static_cast<int>(d->val()) << '.' << int(d->size());
        }
    }
    return key.str();
}

PagedPipelineMax pipeline_maximum(
    const char* site, const mx::fast::CustomKernelFunction& fn, const std::vector<mx::array>& inputs,
    const std::vector<mx::Shape>& shapes, const std::vector<mx::Dtype>& dtypes,
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>>& templ) {
    // One process-wide lock covers the table and the capture below. The table
    // is a plain map, and the capture swaps std::cout's buffer, which is one
    // per process: two threads inside it would each restore the other's
    // buffer, and the second would leave std::cout pointing at a destroyed
    // stringstream (outside audit 2026-12-19, reproduced on the M1 30 of 30;
    // ONE_MIND.md 8.4.21). Held across the pipeline build: the build runs
    // once per key, and every later call is one map lookup under the lock.
    // Limit on record: while the capture is open, text another thread writes
    // to std::cout lands in the capture and is discarded with it.
    static std::mutex mu;
    static std::map<std::string, PagedPipelineMax> cache;
    const std::lock_guard<std::mutex> lock(mu);
    const std::string key = pipeline_cache_key(site, inputs, templ);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;

    std::string printed;
    {
        CoutCapture cap;
        auto discarded = fn(inputs, shapes, dtypes, {1, 1, 1}, {1, 1, 1}, templ, std::nullopt, true, {});
        (void)discarded;
        printed = cap.buf.str();
    }
    const std::string source = metal_source_from_verbose(printed);
    const std::string fname = metal_function_name(source);
    auto& dev = mlx::core::metal::device(mx::Device::gpu);
    const mx::fast::CompileOptions options;
    auto* lib = dev.get_library(fname, options, [&] { return std::string(mlx_metal_utils()) + source; });
    void* pso = dev.get_kernel(fname, lib, "", {}, {});
    PagedPipelineMax row;
    row.kernel = fname;
    row.maximum = static_cast<int>(pso_thread_maximum(pso));
    cache.emplace(key, row);
    return row;
}

#elif defined(RT_METAL_TEXT)

// The Metal text capture (rt_mlx_device.h) has no pipeline to ask. Every kernel is given the 1,024 threads a
// threadgroup can hold; RT_METAL_TEXT_PASS1_THREADS lowers it for the first pass, whose tiled kernels are launched
// only when the plain one does not fit.
PagedPipelineMax pipeline_maximum(
    const char* site, const mx::fast::CustomKernelFunction&, const std::vector<mx::array>&,
    const std::vector<mx::Shape>&, const std::vector<mx::Dtype>&,
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>>&) {
    const std::string at(site);
    const char* set = std::getenv("RT_METAL_TEXT_PASS1_THREADS");
    const bool first_pass = at.rfind("vec2p1", 0) == 0 || at.rfind("rows", 0) == 0;
    if (!set || !first_pass) return {at, 1024};
    // A value that is not a whole number from 1 to 1,024 is refused by name, never read as 0 (atoi).
    char* end = nullptr;
    const long threads = std::strtol(set, &end, 10);
    if (end == set || *end != '\0' || threads < 1 || threads > 1024)
        throw std::invalid_argument("pipeline_maximum: RT_METAL_TEXT_PASS1_THREADS is not a whole number from 1 to 1024 (value=" +
                                    std::string(set) + ")");
    return {at, static_cast<int>(threads)};
}

#else

PagedPipelineMax pipeline_maximum(
    const char* site, const mx::fast::CustomKernelFunction&, const std::vector<mx::array>&,
    const std::vector<mx::Shape>&, const std::vector<mx::Dtype>&,
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>>&) {
    throw std::invalid_argument(std::string(site) +
                                ": pipeline maximum is read from MTLComputePipelineState and this "
                                "build has no Metal device");
}

#endif

std::vector<mx::array> pass2_signature_inputs() {
    // Size 8 is a device pointer, the same address space as a real partial buffer.
    mx::array partials = mx::zeros({8}, mx::bfloat16);
    mx::array sums = mx::zeros({8}, mx::float32);
    mx::array maxs = mx::zeros({8}, mx::float32);
    return {partials, sums, maxs};
}

int pass2_maximum(int D, int blocks) {
    const auto ins = pass2_signature_inputs();
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> templ{
        {"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}};
    return pipeline_maximum("pass2", vec2p2_kernel(), ins, {mx::Shape{8}}, {mx::bfloat16}, templ)
        .maximum;
}

std::string pass2_order_refusal(const char* site, int D, int blocks, int maximum) {
    std::ostringstream msg;
    msg << site << ": launch exceeds base GPU kVec2p2 threadgroup limit (kernel="
        << "rt_paged_sdpa_vector_2pass_2, D=" << D << ", blocks=" << blocks
        << ", pipeline_maximum=" << maximum << ", lanes=" << kLanes
        << ", simdgroups=" << kPass2Simds
        << "). The second-stage reduction is one ordered reduction across those simdgroups; "
           "splitting it would change the reduction order";
    return msg.str();
}

}  // namespace

PagedSdpaSelect paged_sdpa_select(const std::string& arch, int N, int Hq, int Hkv, int L, int D) {
    bool two_pass = false;
    int default_blocks = 0;
    std::string err;
    if (!validate_vector_shape("paged_sdpa_select", arch, N, Hq, Hkv, L, D, two_pass,
                               default_blocks, err)) {
        return unsup(err);
    }
    PagedSdpaSelect sel;
    if (!two_pass) {
        sel.kind = PagedSdpaSelect::kVector1Pass;
        sel.blocks = 0;
    } else {
        sel.kind = PagedSdpaSelect::kVector2Pass;
        sel.blocks = default_blocks;
    }
    return sel;
}

PagedSdpaSelect paged_sdpa_select_with_blocks(const std::string& arch, int N, int Hq, int Hkv,
                                              int L, int D, int blocks) {
    if (blocks <= 0 || blocks % 32 != 0) {
        return unsup("paged_sdpa_select_with_blocks: blocks must be a positive multiple of 32 "
                     "(blocks=" +
                     std::to_string(blocks) + ")");
    }
    bool two_pass = false;
    int default_blocks = 0;
    std::string err;
    if (!validate_vector_shape("paged_sdpa_select_with_blocks", arch, N, Hq, Hkv, L, D, two_pass,
                               default_blocks, err)) {
        return unsup(err);
    }
    if (!two_pass) {
        return unsup("paged_sdpa_select_with_blocks: shape selects 1-pass vector kernel, not "
                     "2-pass (N=" +
                     std::to_string(N) + ", Hq=" + std::to_string(Hq) +
                     ", Hkv=" + std::to_string(Hkv) + ", blocks=" + std::to_string(blocks) + ")");
    }
    // The pipeline maximum is not consulted here. The launch refuses a
    // second stage whose ordered reduction does not fit.
    PagedSdpaSelect sel;
    sel.kind = PagedSdpaSelect::kVector2Pass;
    sel.blocks = blocks;
    return sel;
}

mx::array paged_sdpa(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                     const PagedKvView& kv, float scale, const PagedSdpaSelect& sel,
                     mx::StreamOrDevice s, const mx::array* n_ctx) {
    if (sel.kind == PagedSdpaSelect::kUnsupported) {
        throw std::invalid_argument(
            sel.refusal.empty() ? "paged_sdpa: unsupported selection (kind=kUnsupported)"
                                : "paged_sdpa: " + sel.refusal);
    }
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.ndim() != 3 || new_v.shape() != new_k.shape()) {
        throw std::invalid_argument(
            "paged_sdpa: expected q [Hq,L,D] and matching new_k/new_v [Hkv,n_new,D] (q_ndim=" +
            std::to_string(q.ndim()) + ", k_ndim=" + std::to_string(new_k.ndim()) +
            ", v_ndim=" + std::to_string(new_v.ndim()) + ")");
    }
    const int Hq = q.shape(0), L = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0), n_new = new_k.shape(1);
    if (Hkv <= 0 || Hq <= 0 || Hq % Hkv != 0) {
        throw std::invalid_argument("paged_sdpa: invalid head counts (Hq=" + std::to_string(Hq) +
                                    ", Hkv=" + std::to_string(Hkv) + ")");
    }
    if (L < 1 || L > 8 || n_new < L) {
        throw std::invalid_argument("paged_sdpa: invalid query/new lengths (L=" + std::to_string(L) +
                                    ", n_new=" + std::to_string(n_new) + ")");
    }
    if (new_k.shape(2) != D || !(D == 64 || D == 96 || D == 128 || D == 256)) {
        throw std::invalid_argument(
            "paged_sdpa: head dim mismatch or unsupported D (q_D=" + std::to_string(D) +
            ", k_D=" + std::to_string(new_k.shape(2)) + ")");
    }
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 ||
        new_v.dtype() != mx::bfloat16) {
        throw std::invalid_argument("paged_sdpa: q, new_k and new_v must all be bfloat16");
    }
    validate_kv_view("paged_sdpa", kv, Hkv, D);
    validate_table_pages("paged_sdpa", kv);

    const int gqa = Hq / Hkv;
    if (L * gqa > 32) {
        throw std::invalid_argument("paged_sdpa: L * gqa exceeds 32 (L=" + std::to_string(L) +
                                    ", gqa=" + std::to_string(gqa) + ")");
    }
    const uint32_t N = kv.ctx + static_cast<uint32_t>(n_new);
    const uint32_t meta_vals[8] = {N,
                                   kv.ctx,
                                   kv.page_tokens,
                                   kv.page_floats,
                                   kv.slot_base,
                                   static_cast<uint32_t>(Hkv),
                                   static_cast<uint32_t>(n_new),
                                   static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    if (n_ctx) {
        if (n_ctx->ndim() != 1 || n_ctx->shape(0) != 2 || n_ctx->dtype() != mx::uint32)
            throw std::invalid_argument("paged_sdpa: n_ctx must be uint32 [2] = {N, ctx} (ndim=" +
                                        std::to_string(n_ctx->ndim()) + ")");
        meta = mx::concatenate({*n_ctx, mx::array(meta_vals + 2, mx::Shape{6}, mx::uint32)}, 0, s);
    }
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const bool causal = L > 1;
    const uint32_t P = kv.page_tokens;
    const int pt = (P > 0 && P <= 1024 && (P & (P - 1)) == 0) ? static_cast<int>(P) : 0;
    const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, *kv.block_table, meta, sc};
    if (sel.kind == PagedSdpaSelect::kVector1Pass) {
        const std::vector<std::pair<std::string, mx::fast::TemplateArg>> templ{
            {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"DO_CAUSAL", causal}, {"PT", pt}};
        const int threads = kLanes * kPass2Simds;
        const auto limit = pipeline_maximum("vec1", vec1_kernel(), ins, {mx::Shape{Hq, L, D}},
                                            {mx::bfloat16}, templ);
        if (threads > limit.maximum) {
            throw std::invalid_argument(
                "paged_sdpa: launch refused: kernel rt_paged_sdpa_vector pipeline_maximum=" +
                std::to_string(limit.maximum) + " is below the ordered reduction of " +
                std::to_string(kPass2Simds) + " simdgroups of " + std::to_string(kLanes) +
                " lanes (D=" + std::to_string(D) +
                "). Splitting that reduction would change its order");
        }
        return vec1_kernel()(ins, {mx::Shape{Hq, L, D}}, {mx::bfloat16}, {Hq * threads, L, 1},
                             {threads, 1, 1}, templ, std::nullopt, false, s)[0];
    }
    const int blocks = sel.blocks;
    if (blocks <= 0 || blocks % 32 != 0) {
        throw std::invalid_argument(
            "paged_sdpa: 2-pass blocks must be a positive multiple of 32 (blocks=" +
            std::to_string(blocks) + ")");
    }
    const std::vector<mx::Shape> p1_shapes{mx::Shape{Hq * L * blocks * D}, mx::Shape{Hq * L * blocks},
                                          mx::Shape{Hq * L * blocks}};
    const std::vector<mx::Dtype> p1_dtypes{mx::bfloat16, mx::float32, mx::float32};
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p1_templ{
        {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks},
        {"DO_CAUSAL", causal}, {"PT", pt}};
    const int p2_max = pass2_maximum(D, blocks);
    const int p2_threads = kLanes * kPass2Simds;
    if (p2_threads > p2_max) {
        throw std::invalid_argument(pass2_order_refusal("paged_sdpa", D, blocks, p2_max));
    }
    const int full_threads = kLanes * gqa * L;
    const auto p1_limit = pipeline_maximum("vec2p1", vec2p1_kernel(), ins, p1_shapes, p1_dtypes, p1_templ);
    std::vector<mx::array> p1;
    if (full_threads <= p1_limit.maximum) {
        p1 = vec2p1_kernel()(ins, p1_shapes, p1_dtypes, {Hkv * kLanes, gqa, blocks * L},
                             {kLanes, gqa, L}, p1_templ, std::nullopt, false, s);
    } else {
        // The dot product stays inside one simdgroup. Extra query rows are other groups.
        std::vector<std::pair<std::string, mx::fast::TemplateArg>> tiled_templ = p1_templ;
        tiled_templ.push_back({"GQA", gqa});
        tiled_templ.push_back({"QL", L});
        const auto tiled_limit = pipeline_maximum("vec2p1_tiled", vec2p1_tiled_kernel(), ins, p1_shapes,
                                                  p1_dtypes, tiled_templ);
        const TileYZ tile = choose_tile(tiled_limit.maximum, gqa, L);
        if (tile.y < 1 || tile.z < 1) {
            throw std::invalid_argument(
                "paged_sdpa: launch refused: kernel rt_paged_sdpa_vector_2pass_1 pipeline_maximum=" +
                std::to_string(tiled_limit.maximum) + " is below one simdgroup of " +
                std::to_string(kLanes) + " lanes (D=" + std::to_string(D) + ", gqa=" +
                std::to_string(gqa) + ", L=" + std::to_string(L) +
                "). Splitting the dot-product simd_sum would change its order");
        }
        const int gqa_tiles = (gqa + tile.y - 1) / tile.y;
        const int seq_tiles = (L + tile.z - 1) / tile.z;
        p1 = vec2p1_tiled_kernel()(
            ins, p1_shapes, p1_dtypes,
            {Hkv * kLanes, gqa_tiles * tile.y, blocks * seq_tiles * tile.z},
            {kLanes, tile.y, tile.z}, tiled_templ, std::nullopt, false, s);
    }
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p2_templ{
        {"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}};
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16},
                           {Hq * p2_threads, L, 1}, {p2_threads, 1, 1}, p2_templ, std::nullopt,
                           false, s)[0];
}

std::vector<PagedRun> paged_runs_from_block_table(const std::vector<uint32_t>& block_table,
                                                  uint32_t ctx, uint32_t page_tokens) {
    if (page_tokens == 0) {
        throw std::invalid_argument("paged_runs_from_block_table: page_tokens must be positive");
    }
    const uint64_t blocks = (static_cast<uint64_t>(ctx) + page_tokens - 1) / page_tokens;
    if (block_table.size() < blocks) {
        throw std::invalid_argument("paged_runs_from_block_table: block_table too short for ctx (blocks=" +
                                    std::to_string(block_table.size()) + ", needed=" +
                                    std::to_string(blocks) + ")");
    }
    std::vector<PagedRun> runs;
    for (uint64_t b = 0; b < blocks; ++b) {
        const uint32_t first = static_cast<uint32_t>(b * page_tokens);
        const uint32_t len = static_cast<uint32_t>(std::min<uint64_t>(page_tokens, ctx - first));
        if (!runs.empty() && runs.back().first_page + runs.back().length / page_tokens == block_table[b] &&
            runs.back().length % page_tokens == 0) {
            runs.back().length += len;
        } else {
            runs.push_back({first, len, block_table[b]});
        }
    }
    return runs;
}

static void validate_runs(const char* site, const PagedRunsView& kv, int Hkv, int D) {
    auto fail = [&](const std::string& detail) {
        throw std::invalid_argument(std::string(site) + ": " + detail);
    };
    if (!kv.pool) fail("kv.pool is null");
    if (!kv.runs) fail("kv.runs is null");
    const uint32_t P = kv.page_tokens;
    if (P == 0 || P > 1024 || (P & (P - 1)) != 0)
        fail("page_tokens must be a power of two in 1..1024 (page_tokens=" + std::to_string(P) + ")");
    if (kv.pool->ndim() != 2) fail("kv.pool must be 2D [pages, page_floats]");
    if (kv.pool->dtype() != mx::bfloat16) fail("kv.pool must be bfloat16");
    if (kv.page_floats == 0 || static_cast<uint64_t>(kv.pool->shape(1)) != kv.page_floats)
        fail("kv.page_floats disagrees with kv.pool.shape(1) (page_floats=" +
             std::to_string(kv.page_floats) + ", pool_cols=" + std::to_string(kv.pool->shape(1)) + ")");
    const uint64_t slot_elems = 2ULL * P * static_cast<uint64_t>(Hkv) * static_cast<uint64_t>(D);
    if (static_cast<uint64_t>(kv.slot_base) + slot_elems > kv.page_floats)
        fail("layer slot exceeds page_floats (slot_base=" + std::to_string(kv.slot_base) + ")");
    if (kv.pool->size() > size_t(0xFFFFFFFFu))
        fail("kv.pool exceeds 32-bit element address limit 2^32-1 (pool_size=" +
             std::to_string(kv.pool->size()) + ")");
    const uint64_t pages = static_cast<uint64_t>(kv.pool->shape(0));
    std::vector<bool> used(pages, false);
    uint64_t next = 0;
    for (size_t k = 0; k < kv.runs->size(); ++k) {
        const PagedRun& run = (*kv.runs)[k];
        const std::string at = "run " + std::to_string(k) + " (first=" + std::to_string(run.first) +
                               ", length=" + std::to_string(run.length) +
                               ", first_page=" + std::to_string(run.first_page) + ")";
        if (run.length == 0) fail(at + ": length is zero");
        if (run.first != next)
            fail(at + ": first must be " + std::to_string(next) +
                 (run.first < next ? " (overlaps the previous run)" : " (leaves a gap before it)"));
        if (run.first % P != 0) fail(at + ": first is not on a page boundary (page_tokens=" + std::to_string(P) + ")");
        next = static_cast<uint64_t>(run.first) + run.length;
        if (next > kv.ctx) fail(at + ": ends at " + std::to_string(next) + ", past ctx=" + std::to_string(kv.ctx));
        if (run.length % P != 0 && next != kv.ctx)
            fail(at + ": a partial page is allowed only in the last run");
        const uint64_t npages = (static_cast<uint64_t>(run.length) + P - 1) / P;
        if (static_cast<uint64_t>(run.first_page) + npages > pages)
            fail(at + ": first_page + pages exceeds the pool (pool_pages=" + std::to_string(pages) + ")");
        for (uint64_t g = run.first_page; g < run.first_page + npages; ++g) {
            if (used[g]) fail(at + ": page " + std::to_string(g) + " is already used by an earlier run");
            used[g] = true;
        }
    }
    if (next != kv.ctx)
        fail("runs cover [0, " + std::to_string(next) + "), not [0, ctx=" + std::to_string(kv.ctx) + ")");
}

mx::array paged_sdpa_runs(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                          const PagedRunsView& kv, float scale, const PagedSdpaSelect& sel,
                          mx::StreamOrDevice s) {
    if (sel.kind != PagedSdpaSelect::kVector2Pass) {
        throw std::invalid_argument("paged_sdpa_runs: only the two-pass vector kernel has a runs form (kind=" +
                                    std::to_string(static_cast<int>(sel.kind)) + ")");
    }
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.ndim() != 3 || new_v.shape() != new_k.shape()) {
        throw std::invalid_argument("paged_sdpa_runs: expected q [Hq,L,D] and matching new_k/new_v [Hkv,n_new,D]");
    }
    const int Hq = q.shape(0), L = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0), n_new = new_k.shape(1);
    if (Hkv <= 0 || Hq <= 0 || Hq % Hkv != 0)
        throw std::invalid_argument("paged_sdpa_runs: invalid head counts (Hq=" + std::to_string(Hq) +
                                    ", Hkv=" + std::to_string(Hkv) + ")");
    if (L < 1 || L > 8 || n_new < L)
        throw std::invalid_argument("paged_sdpa_runs: invalid query/new lengths (L=" + std::to_string(L) +
                                    ", n_new=" + std::to_string(n_new) + ")");
    if (new_k.shape(2) != D || !(D == 64 || D == 96 || D == 128 || D == 256))
        throw std::invalid_argument("paged_sdpa_runs: head dim mismatch or unsupported D (q_D=" +
                                    std::to_string(D) + ")");
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 || new_v.dtype() != mx::bfloat16)
        throw std::invalid_argument("paged_sdpa_runs: q, new_k and new_v must all be bfloat16");
    validate_runs("paged_sdpa_runs", kv, Hkv, D);
    const int gqa = Hq / Hkv;
    if (L * gqa > 32)
        throw std::invalid_argument("paged_sdpa_runs: L * gqa exceeds 32 (L=" + std::to_string(L) +
                                    ", gqa=" + std::to_string(gqa) + ")");
    const int blocks = sel.blocks;
    if (blocks <= 0 || blocks % 32 != 0)
        throw std::invalid_argument("paged_sdpa_runs: blocks must be a positive multiple of 32 (blocks=" +
                                    std::to_string(blocks) + ")");
    std::vector<uint32_t> flat;
    flat.reserve(3 * kv.runs->size() + 3);
    for (const auto& run : *kv.runs) {
        flat.push_back(run.first);
        flat.push_back(run.length);
        flat.push_back(run.first_page);
    }
    if (flat.empty()) flat.assign(3, 0u);  // ctx == 0: the kernel reads no run
    mx::array runs(flat.data(), mx::Shape{static_cast<int>(flat.size())}, mx::uint32);
    const uint32_t N = kv.ctx + static_cast<uint32_t>(n_new);
    const uint32_t meta_vals[8] = {N, kv.ctx, kv.page_tokens, kv.page_floats, kv.slot_base,
                                   static_cast<uint32_t>(Hkv), static_cast<uint32_t>(n_new),
                                   static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, runs, meta, sc};
    const std::vector<mx::Shape> p1_shapes{mx::Shape{Hq * L * blocks * D}, mx::Shape{Hq * L * blocks},
                                          mx::Shape{Hq * L * blocks}};
    const std::vector<mx::Dtype> p1_dtypes{mx::bfloat16, mx::float32, mx::float32};
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p1_templ{
        {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks},
        {"DO_CAUSAL", L > 1}, {"PT", static_cast<int>(kv.page_tokens)}};
    const int p2_max = pass2_maximum(D, blocks);
    const int p2_threads = kLanes * kPass2Simds;
    if (p2_threads > p2_max) throw std::invalid_argument(pass2_order_refusal("paged_sdpa_runs", D, blocks, p2_max));
    const int full_threads = kLanes * gqa * L;
    const auto p1_limit =
        pipeline_maximum("vec2p1_runs", vec2p1_runs_kernel(), ins, p1_shapes, p1_dtypes, p1_templ);
    if (full_threads > p1_limit.maximum) {
        throw std::invalid_argument(
            "paged_sdpa_runs: launch refused: kernel rt_paged_sdpa_vector_2pass_1_runs pipeline_maximum=" +
            std::to_string(p1_limit.maximum) + " is below " + std::to_string(full_threads) +
            " threads (gqa=" + std::to_string(gqa) + ", L=" + std::to_string(L) +
            "); the runs form has no tiled launch");
    }
    const auto p1 = vec2p1_runs_kernel()(ins, p1_shapes, p1_dtypes, {Hkv * kLanes, gqa, blocks * L},
                                         {kLanes, gqa, L}, p1_templ, std::nullopt, false, s);
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p2_templ{
        {"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}};
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, L, D}}, {mx::bfloat16},
                           {Hq * p2_threads, L, 1}, {p2_threads, 1, 1}, p2_templ, std::nullopt,
                           false, s)[0];
}

mx::array paged_sdpa_write_first(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                                 const PagedKvView& kv, uint32_t write_token, float scale,
                                 const PagedSdpaSelect& sel, mx::StreamOrDevice s) {
    auto fail = [](const std::string& d) { throw std::invalid_argument("paged_sdpa_write_first: " + d); };
    if (sel.kind != PagedSdpaSelect::kVector2Pass) fail("only the two-pass vector kernel has a write-first form");
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.ndim() != 3 || new_v.shape() != new_k.shape())
        fail("expected q [Hq,1,D] and matching new_k/new_v [Hkv,1,D]");
    const int Hq = q.shape(0), L = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0);
    if (L != 1 || new_k.shape(1) != 1) fail("one new token only (L=" + std::to_string(L) +
                                            ", n_new=" + std::to_string(new_k.shape(1)) + ")");
    if (Hkv <= 0 || Hq % Hkv != 0 || Hq / Hkv > 32) fail("invalid head counts");
    if (new_k.shape(2) != D || !(D == 64 || D == 96 || D == 128 || D == 256)) fail("head dim mismatch or unsupported D");
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 || new_v.dtype() != mx::bfloat16)
        fail("q, new_k and new_v must all be bfloat16");
    validate_kv_view("paged_sdpa_write_first", kv, Hkv, D);
    validate_table_pages("paged_sdpa_write_first", kv);
    const uint32_t P = kv.page_tokens;
    if (P > 1024 || (P & (P - 1)) != 0) fail("page_tokens must be a power of two in 1..1024 (page_tokens=" + std::to_string(P) + ")");
    if (write_token != kv.ctx)
        fail("wrong slot: write_token=" + std::to_string(write_token) + " but the new token is token ctx=" +
             std::to_string(kv.ctx));
    const uint32_t N = kv.ctx + 1;
    const uint64_t blocks_needed = (static_cast<uint64_t>(N) + P - 1) / P;
    if (static_cast<uint64_t>(kv.block_table->shape(0)) < blocks_needed)
        fail("block table too short for ctx + 1 (blocks=" + std::to_string(kv.block_table->shape(0)) +
             ", needed=" + std::to_string(blocks_needed) + ")");
    mx::array bt = *kv.block_table;
    bt.eval();
    const uint32_t blk = kv.ctx / P, pos = kv.ctx % P;
    const uint32_t page = bt.data<uint32_t>()[blk];
    if (page >= static_cast<uint32_t>(kv.pool->shape(0)))
        fail("the new token's page is outside the pool (block=" + std::to_string(blk) + ", page=" +
             std::to_string(page) + ", pool_pages=" + std::to_string(kv.pool->shape(0)) + ")");
    const int blocks = sel.blocks;
    if (blocks <= 0 || blocks % 32 != 0) fail("blocks must be a positive multiple of 32");
    const uint32_t hd = static_cast<uint32_t>(Hkv) * static_cast<uint32_t>(D);
    const uint64_t kbase = static_cast<uint64_t>(page) * kv.page_floats + kv.slot_base + static_cast<uint64_t>(pos) * hd;
    const uint64_t vbase = static_cast<uint64_t>(page) * kv.page_floats + kv.slot_base +
                           static_cast<uint64_t>(P + pos) * hd;
    const uint32_t wmeta_vals[3] = {hd, static_cast<uint32_t>(kbase), static_cast<uint32_t>(vbase)};
    mx::array wmeta(wmeta_vals, mx::Shape{3}, mx::uint32);
    const auto nk = mx::contiguous(new_k, false, s), nv = mx::contiguous(new_v, false, s);
    const int wthreads = 256;
    const auto done = write_new_kernel()({*kv.pool, nk, nv, wmeta}, {mx::Shape{1}}, {mx::uint32},
                                         {((static_cast<int>(hd) + wthreads - 1) / wthreads) * wthreads, 1, 1},
                                         {wthreads, 1, 1}, {{"T", mx::bfloat16}}, std::nullopt, false, s)[0];
    const int gqa = Hq / Hkv;
    const uint32_t meta_vals[8] = {N, N, P, kv.page_floats, kv.slot_base, static_cast<uint32_t>(Hkv), 1u,
                                   static_cast<uint32_t>(gqa)};
    mx::array meta(meta_vals, mx::Shape{8}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const std::vector<mx::array> ins{q, *kv.pool, nk, nv, *kv.block_table, meta, sc, done};
    const std::vector<mx::Shape> p1_shapes{mx::Shape{Hq * blocks * D}, mx::Shape{Hq * blocks}, mx::Shape{Hq * blocks}};
    const std::vector<mx::Dtype> p1_dtypes{mx::bfloat16, mx::float32, mx::float32};
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p1_templ{
        {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", 4}, {"BLOCKS", blocks}, {"DO_CAUSAL", false},
        {"PT", static_cast<int>(P)}};
    const int p2_max = pass2_maximum(D, blocks);
    const int p2_threads = kLanes * kPass2Simds;
    if (p2_threads > p2_max) throw std::invalid_argument(pass2_order_refusal("paged_sdpa_write_first", D, blocks, p2_max));
    const auto p1_limit = pipeline_maximum("vec2p1_all", vec2p1_all_kernel(), ins, p1_shapes, p1_dtypes, p1_templ);
    if (kLanes * gqa > p1_limit.maximum)
        fail("launch refused: kernel rt_paged_sdpa_vector_2pass_1_all pipeline_maximum=" +
             std::to_string(p1_limit.maximum) + " is below " + std::to_string(kLanes * gqa) + " threads");
    const auto p1 = vec2p1_all_kernel()(ins, p1_shapes, p1_dtypes, {Hkv * kLanes, gqa, blocks}, {kLanes, gqa, 1},
                                        p1_templ, std::nullopt, false, s);
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, 1, D}}, {mx::bfloat16}, {Hq * p2_threads, 1, 1},
                           {p2_threads, 1, 1}, {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}, std::nullopt,
                           false, s)[0];
}

mx::array paged_sdpa_rows(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                          const PagedKvView& kv, float scale, const std::string& arch,
                          const PagedSdpaRowsConfig& cfg, mx::StreamOrDevice s) {
    if (!is_power_of_two(cfg.rows_per_simdgroup) || cfg.rows_per_simdgroup > 32) {
        throw std::invalid_argument(
            "paged_sdpa_rows: rows_per_simdgroup must be a power of two in 1..32 "
            "(rows_per_simdgroup=" +
            std::to_string(cfg.rows_per_simdgroup) + ")");
    }
    if (cfg.tile_k < 1 || cfg.tile_k > 8) {
        throw std::invalid_argument(
            "paged_sdpa_rows: tile_k must be in 1..8 (tile_k=" + std::to_string(cfg.tile_k) + ")");
    }
    if (cfg.blocks < 0 || (cfg.blocks > 0 && cfg.blocks % 32 != 0)) {
        throw std::invalid_argument(
            "paged_sdpa_rows: blocks must be 0 or a positive multiple of 32 (blocks=" +
            std::to_string(cfg.blocks) + ")");
    }
    if (cfg.max_simdgroups_per_tg < 1 || cfg.max_simdgroups_per_tg > 32) {
        throw std::invalid_argument(
            "paged_sdpa_rows: max_simdgroups_per_tg must be in 1..32 (max_simdgroups_per_tg=" +
            std::to_string(cfg.max_simdgroups_per_tg) + ")");
    }
    if (q.ndim() != 3 || new_k.ndim() != 3 || new_v.ndim() != 3 || new_v.shape() != new_k.shape()) {
        throw std::invalid_argument(
            "paged_sdpa_rows: expected q [Hq,M,D] and matching new_k/new_v [Hkv,M,D] (q_ndim=" +
            std::to_string(q.ndim()) + ", k_ndim=" + std::to_string(new_k.ndim()) +
            ", v_ndim=" + std::to_string(new_v.ndim()) + ")");
    }
    const int Hq = q.shape(0), M = q.shape(1), D = q.shape(2);
    const int Hkv = new_k.shape(0);
    if (Hkv <= 0 || Hq <= 0 || Hq % Hkv != 0) {
        throw std::invalid_argument("paged_sdpa_rows: invalid head counts (Hq=" +
                                    std::to_string(Hq) + ", Hkv=" + std::to_string(Hkv) + ")");
    }
    if (M < 1 || M > 32 || new_k.shape(1) != M) {
        throw std::invalid_argument("paged_sdpa_rows: require 1 <= M <= 32 and n_new == M (M=" +
                                    std::to_string(M) +
                                    ", n_new=" + std::to_string(new_k.shape(1)) + ")");
    }
    if (new_k.shape(2) != D || !(D == 64 || D == 96 || D == 128 || D == 256)) {
        throw std::invalid_argument(
            "paged_sdpa_rows: head dim mismatch or unsupported D (q_D=" + std::to_string(D) +
            ", k_D=" + std::to_string(new_k.shape(2)) + ")");
    }
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 ||
        new_v.dtype() != mx::bfloat16) {
        throw std::invalid_argument("paged_sdpa_rows: q, new_k and new_v must all be bfloat16");
    }
    validate_kv_view("paged_sdpa_rows", kv, Hkv, D);
    validate_table_pages("paged_sdpa_rows", kv);

    const int gqa = Hq / Hkv;
    if (gqa > cfg.max_simdgroups_per_tg) {
        throw std::invalid_argument(
            "paged_sdpa_rows: gqa exceeds max_simdgroups_per_tg (gqa=" + std::to_string(gqa) +
            ", max_simdgroups_per_tg=" + std::to_string(cfg.max_simdgroups_per_tg) + ")");
    }

    const int n_first = static_cast<int>(kv.ctx) + 1;
    const int n_last = static_cast<int>(kv.ctx) + M;
    PagedSdpaSelect sel;
    if (cfg.blocks > 0) {
        sel = paged_sdpa_select_with_blocks(arch, n_first, Hq, Hkv, 1, D, cfg.blocks);
        if (sel.kind != PagedSdpaSelect::kVector2Pass) {
            throw std::invalid_argument("paged_sdpa_rows: " + sel.refusal);
        }
    } else {
        sel = paged_sdpa_select(arch, n_first, Hq, Hkv, 1, D);
        if (sel.kind != PagedSdpaSelect::kVector2Pass) {
            const std::string why = sel.refusal.empty()
                                        ? "M=1 selection at N=ctx+1 is 1-pass, not 2-pass (N=" +
                                              std::to_string(n_first) + ")"
                                        : sel.refusal;
            throw std::invalid_argument("paged_sdpa_rows: " + why);
        }
        // Audit F2: on architectures whose default block count changes with N,
        // row invariance against M=1 holds only when blocks is constant across
        // [ctx + 1, ctx + M]. Refuse unless the caller pins cfg.blocks explicitly.
        const auto sel_last = paged_sdpa_select(arch, n_last, Hq, Hkv, 1, D);
        if (sel_last.kind != PagedSdpaSelect::kVector2Pass || sel_last.blocks != sel.blocks) {
            throw std::invalid_argument(
                "paged_sdpa_rows: arch default blocks changes across [ctx+1, ctx+M]; pass "
                "explicit cfg.blocks (arch=" +
                arch + ", n_first=" + std::to_string(n_first) +
                ", blocks_first=" + std::to_string(sel.blocks) +
                ", n_last=" + std::to_string(n_last) +
                ", blocks_last=" + std::to_string(sel_last.blocks) + ")");
        }
    }

    const int blocks = sel.blocks;
    int rr = 1;
    while (rr < std::min(M, cfg.rows_per_simdgroup)) rr *= 2;
    int mt = std::min((M + rr - 1) / rr, cfg.max_simdgroups_per_tg / gqa);
    const int tk = cfg.tile_k;
    const uint32_t N = kv.ctx + static_cast<uint32_t>(M);
    const uint32_t meta_vals[9] = {N,
                                   kv.ctx,
                                   kv.page_tokens,
                                   kv.page_floats,
                                   kv.slot_base,
                                   static_cast<uint32_t>(Hkv),
                                   static_cast<uint32_t>(M),
                                   static_cast<uint32_t>(gqa),
                                   static_cast<uint32_t>(M)};
    mx::array meta(meta_vals, mx::Shape{9}, mx::uint32);
    mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const uint32_t P = kv.page_tokens;
    const int pt = (P > 0 && P <= 1024 && (P & (P - 1)) == 0) ? static_cast<int>(P) : 0;
    const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, *kv.block_table, meta, sc};
    const std::vector<mx::Shape> p1_shapes{mx::Shape{Hq * M * blocks * D}, mx::Shape{Hq * M * blocks},
                                          mx::Shape{Hq * M * blocks}};
    const std::vector<mx::Dtype> p1_dtypes{mx::bfloat16, mx::float32, mx::float32};
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> row_templ{
        {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"TK", tk}, {"BLOCKS", blocks}, {"RR", rr}, {"PT", pt}};
    const int p2_max = pass2_maximum(D, blocks);
    const int p2_threads = kLanes * kPass2Simds;
    if (p2_threads > p2_max) {
        throw std::invalid_argument(pass2_order_refusal("paged_sdpa_rows", D, blocks, p2_max));
    }
    const auto row_limit =
        pipeline_maximum("rows", vec2p1_rows_kernel(rr), ins, p1_shapes, p1_dtypes, row_templ);
    while (mt > 1 && kLanes * gqa * mt > row_limit.maximum) --mt;
    std::vector<mx::array> p1;
    if (kLanes * gqa * mt <= row_limit.maximum) {
        const int tiles = (M + mt * rr - 1) / (mt * rr);
        p1 = vec2p1_rows_kernel(rr)(ins, p1_shapes, p1_dtypes, {Hkv * kLanes, gqa * tiles, blocks * mt},
                                    {kLanes, gqa, mt}, row_templ, std::nullopt, false, s);
    } else {
        auto tiled_templ = row_templ;
        tiled_templ.push_back({"GQA", gqa});
        const auto tiled_limit = pipeline_maximum("rows_tiled", vec2p1_rows_tiled_kernel(rr), ins,
                                                  p1_shapes, p1_dtypes, tiled_templ);
        int gy = gqa;
        int mz = mt;
        while (kLanes * gy * mz > tiled_limit.maximum) {
            if (mz > 1) --mz;
            else if (gy > 1) --gy;
            else break;
        }
        if (gy < 1 || mz < 1 || kLanes * gy * mz > tiled_limit.maximum) {
            throw std::invalid_argument(
                "paged_sdpa_rows: launch refused: kernel rt_paged_sdpa_vector_2pass_1_rows pipeline_maximum=" +
                std::to_string(tiled_limit.maximum) + " is below one simdgroup of " +
                std::to_string(kLanes) + " lanes (D=" + std::to_string(D) + ", gqa=" +
                std::to_string(gqa) + ", M=" + std::to_string(M) + ", rows_per_simdgroup=" +
                std::to_string(rr) +
                "). Splitting the dot-product simd_sum would change its order");
        }
        const int tiles = (M + mz * rr - 1) / (mz * rr);
        const int head_tiles = (gqa + gy - 1) / gy;
        p1 = vec2p1_rows_tiled_kernel(rr)(
            ins, p1_shapes, p1_dtypes,
            {Hkv * kLanes, gy * head_tiles * tiles, blocks * mz}, {kLanes, gy, mz}, tiled_templ,
            std::nullopt, false, s);
    }
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> p2_templ{
        {"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}};
    return vec2p2_kernel()({p1[0], p1[1], p1[2]}, {mx::Shape{Hq, M, D}}, {mx::bfloat16},
                           {Hq * p2_threads, M, 1}, {p2_threads, 1, 1}, p2_templ, std::nullopt,
                           false, s)[0];
}

mx::array paged_sdpa_streams(const mx::array& q, const mx::array& new_k, const mx::array& new_v,
                             const PagedKvStreams& kv, float scale, const std::string& arch, mx::StreamOrDevice s) {
    const char* site = "paged_sdpa_streams";
    const auto bad = [&](const std::string& what) { throw std::invalid_argument(std::string(site) + ": " + what); };
    const int M = int(kv.ctx.size());
    if (M < 1) bad("no sequences (ctx is empty)");
    if (q.ndim() != 4 || new_k.ndim() != 4 || new_v.shape() != new_k.shape() || q.shape(2) != 1)
        bad("expected q [M,Hq,1,D] and matching new_k/new_v [M,Hkv,n_new,D]");
    const int Hq = q.shape(1), D = q.shape(3), Hkv = new_k.shape(1), n_new = new_k.shape(2);
    if (q.shape(0) != M || new_k.shape(0) != M || new_k.shape(3) != D || n_new < 1)
        bad("shapes disagree (sequences=" + std::to_string(M) + ", q_rows=" + std::to_string(q.shape(0)) +
            ", k_rows=" + std::to_string(new_k.shape(0)) + ", n_new=" + std::to_string(n_new) + ")");
    if (q.dtype() != mx::bfloat16 || new_k.dtype() != mx::bfloat16 || new_v.dtype() != mx::bfloat16)
        bad("q, new_k and new_v must all be bfloat16");
    if (kv.block_tables.size() != size_t(M)) bad("one block table a sequence (tables=" + std::to_string(kv.block_tables.size()) + ")");
    if (!kv.pool) bad("kv.pool is null");

    std::vector<uint32_t> table;
    // Launches: the sequences whose own launch is the same kernel with the same split.
    struct Launch { PagedSdpaSelect sel; std::vector<int> rows; std::vector<uint32_t> meta; };
    std::vector<Launch> launches;
    for (int i = 0; i < M; ++i) {
        const auto& bt = kv.block_tables[size_t(i)];
        const uint32_t ctx = kv.ctx[size_t(i)], N = ctx + uint32_t(n_new);
        const auto sel = paged_sdpa_select(arch, int(N), Hq, Hkv, 1, D);
        if (sel.kind == PagedSdpaSelect::kUnsupported) bad("sequence " + std::to_string(i) + ": " + sel.refusal);
        // The checks of its own launch: the slot inside the page, the pool's size, a table that covers ctx.
        const uint32_t none = 0;
        const mx::array t(bt.empty() ? &none : bt.data(), mx::Shape{int(bt.size())}, mx::uint32);
        validate_kv_view(site, {kv.pool, &t, ctx, kv.page_tokens, kv.page_floats, kv.slot_base}, Hkv, D);
        for (const uint32_t page : bt)
            if (page >= uint32_t(kv.pool->shape(0)))
                bad("sequence " + std::to_string(i) + ": block table names a page outside the pool (page=" +
                    std::to_string(page) + ", pages=" + std::to_string(kv.pool->shape(0)) + ")");
        size_t g = 0;
        while (g < launches.size() && (launches[g].sel.kind != sel.kind || launches[g].sel.blocks != sel.blocks)) ++g;
        if (g == launches.size()) launches.push_back({sel, {}, {}});
        launches[g].rows.push_back(i);
        for (const uint32_t v : {N, ctx, kv.page_tokens, kv.page_floats, kv.slot_base, uint32_t(Hkv), uint32_t(n_new),
                                 uint32_t(Hq / Hkv), uint32_t(table.size()), uint32_t(i)})
            launches[g].meta.push_back(v);
        table.insert(table.end(), bt.begin(), bt.end());
    }
    if (table.empty()) table.push_back(0);
    const mx::array tables(table.data(), mx::Shape{int(table.size())}, mx::uint32);
    const mx::array sc(&scale, mx::Shape{1}, mx::float32);
    const int gqa = Hq / Hkv, P = int(kv.page_tokens), pt = P <= 1024 && is_power_of_two(P) ? P : 0;
    const int reduction = kLanes * kPass2Simds;

    std::vector<mx::array> outs;
    std::vector<int> order;
    for (const Launch& l : launches) {
        const int R = int(l.rows.size());
        order.insert(order.end(), l.rows.begin(), l.rows.end());
        const mx::array meta(l.meta.data(), mx::Shape{R * kStreamMeta}, mx::uint32);
        const std::vector<mx::array> ins{q, *kv.pool, new_k, new_v, tables, meta, sc};
        std::vector<std::pair<std::string, mx::fast::TemplateArg>> templ{
            {"T", mx::bfloat16}, {"D", D}, {"V", D}, {"DO_CAUSAL", false}, {"PT", pt}, {"KVH", Hkv}, {"GQA", gqa}};
        const mx::Shape out_shape{R * Hq, 1, D};
        if (l.sel.kind == PagedSdpaSelect::kVector1Pass) {
            const auto limit = pipeline_maximum("vec1_streams", vec1_streams_kernel(), ins, {out_shape}, {mx::bfloat16}, templ);
            if (reduction > limit.maximum)
                bad("launch refused: pipeline_maximum=" + std::to_string(limit.maximum) +
                    " is below the ordered reduction of " + std::to_string(reduction) + " threads");
            outs.push_back(vec1_streams_kernel()(ins, {out_shape}, {mx::bfloat16}, {R * Hq * reduction, 1, 1},
                                                 {reduction, 1, 1}, templ, std::nullopt, false, s)[0]);
            continue;
        }
        const int blocks = l.sel.blocks;
        templ.push_back({"TK", 4});
        templ.push_back({"BLOCKS", blocks});
        const std::vector<mx::Shape> shapes{mx::Shape{R * Hq * blocks * D}, mx::Shape{R * Hq * blocks},
                                            mx::Shape{R * Hq * blocks}};
        const std::vector<mx::Dtype> dtypes{mx::bfloat16, mx::float32, mx::float32};
        const int p2_max = pass2_maximum(D, blocks);
        if (reduction > p2_max) throw std::invalid_argument(pass2_order_refusal(site, D, blocks, p2_max));
        const auto limit = pipeline_maximum("vec2p1_streams", vec2p1_streams_kernel(), ins, shapes, dtypes, templ);
        const TileYZ tile = choose_tile(limit.maximum, gqa, 1);
        if (tile.y < 1)
            bad("launch refused: pipeline_maximum=" + std::to_string(limit.maximum) + " is below one simdgroup of " +
                std::to_string(kLanes) + " lanes");
        const int tiles = (gqa + tile.y - 1) / tile.y;
        const auto p1 = vec2p1_streams_kernel()(ins, shapes, dtypes, {R * Hkv * kLanes, tiles * tile.y, blocks},
                                                {kLanes, tile.y, 1}, templ, std::nullopt, false, s);
        // The second pass reads one query head at a time and knows no sequence: it is paged_sdpa's own.
        outs.push_back(vec2p2_kernel()({p1[0], p1[1], p1[2]}, {out_shape}, {mx::bfloat16}, {R * Hq * reduction, 1, 1},
                                       {reduction, 1, 1}, {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}},
                                       std::nullopt, false, s)[0]);
    }
    if (outs.size() == 1) return mx::reshape(outs[0], {M, Hq, 1, D}, s);
    std::vector<int> back(size_t(M), 0);
    for (int at = 0; at < M; ++at) back[size_t(order[size_t(at)])] = at;
    return mx::take(mx::reshape(mx::concatenate(outs, 0, s), {M, Hq, 1, D}, s),
                    mx::array(back.data(), mx::Shape{M}, mx::int32), 0, s);
}

void paged_sdpa_print_pipeline_maxima() {
    (void)pass1_tiled_source();
    (void)vec2p1_rows_tiled_kernel(1);
    const auto dev = [](mx::Dtype dt, int n) { return mx::zeros({n}, dt); };
    const auto one = dev(mx::float32, 1);
    const auto meta8 = dev(mx::uint32, 8);
    const auto meta9 = dev(mx::uint32, 9);
    const auto bt = dev(mx::uint32, 32);
    const auto bf = dev(mx::bfloat16, 32);
    const std::vector<mx::array> vec_ins{bf, bf, bf, bf, bt, meta8, one};
    const std::vector<mx::array> row_ins{bf, bf, bf, bf, bt, meta9, one};
    auto emit = [](const PagedPipelineMax& row) {
        std::printf("PIPELINE kernel=%s maximum=%d\n", row.kernel.c_str(), row.maximum);
        std::fflush(stdout);
    };
    for (int D : {64, 128, 256}) {
        for (bool causal : {false, true}) {
            const int pt = 16;
            emit(pipeline_maximum(
                "print_vec1", vec1_kernel(), vec_ins, {mx::Shape{32}}, {mx::bfloat16},
                {{"T", mx::bfloat16}, {"D", D}, {"V", D}, {"DO_CAUSAL", causal}, {"PT", pt}}));
        }
    }
    for (int D : {128, 256}) {
        for (int blocks : {32, 64, 96, 128}) {
            for (bool causal : {false, true}) {
                emit(pipeline_maximum(
                    "print_vec2p1", vec2p1_kernel(), vec_ins,
                    {mx::Shape{32}, mx::Shape{32}, mx::Shape{32}},
                    {mx::bfloat16, mx::float32, mx::float32},
                    {{"T", mx::bfloat16},
                     {"D", D},
                     {"V", D},
                     {"TK", 4},
                     {"BLOCKS", blocks},
                     {"DO_CAUSAL", causal},
                     {"PT", 16}}));
            }
            emit(pipeline_maximum("print_pass2", vec2p2_kernel(), pass2_signature_inputs(),
                                  {mx::Shape{8}}, {mx::bfloat16},
                                  {{"T", mx::bfloat16}, {"D", D}, {"BLOCKS", blocks}}));
        }
    }
    for (int D : {128, 256}) {
        for (int rr : {1, 2, 4, 8, 16, 32}) {
            emit(pipeline_maximum(
                "print_rows", vec2p1_rows_kernel(rr), row_ins,
                {mx::Shape{32}, mx::Shape{32}, mx::Shape{32}},
                {mx::bfloat16, mx::float32, mx::float32},
                {{"T", mx::bfloat16},
                 {"D", D},
                 {"V", D},
                 {"TK", 4},
                 {"BLOCKS", 64},
                 {"RR", rr},
                 {"PT", 16}}));
        }
    }
}

}  // namespace rt

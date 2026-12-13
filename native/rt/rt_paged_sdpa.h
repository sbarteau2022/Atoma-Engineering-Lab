// S1 paged decode attention: MLX's vector SDPA kernels (MLX 0.32.5,
// kernels/sdpa_vector.h: sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_2)
// ported as mx::fast::metal_kernel custom kernels whose only change is the
// K/V address function: keys [0, ctx) come from the paged pool through the
// block table, keys [ctx, ctx+L) from this step's new K/V.
//
// Design: docs/RT_S1_PAGED_DECODE_DESIGN.md. Gates: docs/RT_S1_PAGED_DECODE_PREREGISTRATION.md.
// Evidence label: PROPOSED until U-BIT passes.
#pragma once

#include <cstdint>
#include <string>

#include "mlx/mlx.h"

namespace rt {

struct PagedSdpaSelect {
    enum Kind { kVector1Pass, kVector2Pass, kUnsupported } kind = kUnsupported;
    int blocks = 0;  // 2-pass only
};

// Mirrors MLX eval_gpu kernel and `blocks` selection for the vector path
// (q_len <= 8 and q_len * gqa <= 32, no mask, no sinks, no window). `arch` is
// mx::metal::device_info()["architecture"]. The `_gqa` 2-pass variant is
// reported as unsupported (its HPT selection is not visible in the header);
// callers fall back to the gather path.
PagedSdpaSelect paged_sdpa_select(const std::string& arch, int N, int Hq, int Hkv, int L, int D);

struct PagedKvView {
    const mlx::core::array* pool;         // [pages, page_floats] bf16
    const mlx::core::array* block_table;  // [num_blocks] uint32
    uint32_t ctx;                         // cached tokens in pages
    uint32_t page_tokens;                 // P
    uint32_t page_floats;                 // elements per page row
    uint32_t slot_base;                   // element offset of this layer's slot in a page
};

// q: [Hq, L, D] bf16; new_k/new_v: [Hkv, n_new, D] bf16 with n_new >= L (the query rows are the
// last L of the n_new new tokens; for S1 n_new == L). Returns [Hq, L, D] bf16.
// Causal over the L new rows when L > 1 (MLX's vector rule). Throws
// std::invalid_argument when sel.kind == kUnsupported or shapes disagree.
mlx::core::array paged_sdpa(const mlx::core::array& q, const mlx::core::array& new_k,
                            const mlx::core::array& new_v, const PagedKvView& kv, float scale,
                            const PagedSdpaSelect& sel, mlx::core::StreamOrDevice s = {});

// S1V (design §7): rows per causal group so each group is a vector-kernel shape
// (min(8, 32 / gqa)); 0 if the head counts are invalid.
int paged_sdpa_group_rows(int Hq, int Hkv);

// S1V: q [Hq, L, D] with new_k/new_v [Hkv, L, D] (the L new tokens), any L >= 1. Rows are split
// into consecutive causal groups of paged_sdpa_group_rows rows; group [r0, r1) attends to keys
// [0, ctx + r1) through paged_sdpa with its own MLX-mirrored selection. Returns [Hq, L, D] bf16.
mlx::core::array paged_sdpa_grouped(const mlx::core::array& q, const mlx::core::array& new_k,
                                    const mlx::core::array& new_v, const PagedKvView& kv, float scale,
                                    const std::string& arch, mlx::core::StreamOrDevice s = {});

// M1 row-sharing: q [Hq, M, D], new_k/new_v [Hkv, M, D] (the M new tokens), 1 <= M <= 32. One kernel pass over the
// paged K/V serves all M rows; row r attends keys [0, ctx + r] and is bitwise equal to the M = 1 paged_sdpa call
// (ctx + r cached tokens + 1 new token) because `blocks` is chosen from ctx alone (select at N = ctx + 1, L = 1) and
// every row accumulates over the same split sequence. Requires that selection to be the 2-pass vector kernel
// (throws std::invalid_argument otherwise). Not wired into the engine. Returns [Hq, M, D] bf16.
mlx::core::array paged_sdpa_rows(const mlx::core::array& q, const mlx::core::array& new_k,
                                 const mlx::core::array& new_v, const PagedKvView& kv, float scale,
                                 const std::string& arch, mlx::core::StreamOrDevice s = {});

}  // namespace rt

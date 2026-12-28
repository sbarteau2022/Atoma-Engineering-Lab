// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_paged_sdpa.h.
// Intake IR-A-PAGED-01 (ONE_MIND.md 4.6).
//
// S1 paged decode attention: MLX's vector SDPA kernels (MLX 0.32.5,
// kernels/sdpa_vector.h: sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_2)
// ported as mx::fast::metal_kernel custom kernels whose only change is the
// K/V address function: keys [0, ctx) come from the paged pool through the
// block table, keys [ctx, ctx + n_new) from this step's new K/V.
//
// Refactored under IR-A-PAGED-01:
//   - Zero environment variable reads; ablation branch stripped from the Metal shader.
//   - Block count and row-sharing parameters are typed arguments.
//   - Every unsupported shape, dtype (including new_v, audit F1), zero page_tokens
//     (audit S1), or arch block-count transition (audit F2) is refused by name.
//   - Lossless only (Q12): no grouped verify path, no int4 K/V, no trim path.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace rt {

struct PagedSdpaSelect {
    enum Kind { kVector1Pass, kVector2Pass, kUnsupported } kind = kUnsupported;
    int blocks = 0;       // 2-pass only (positive multiple of 32)
    std::string refusal;  // non-empty when kind == kUnsupported
};

// Mirrors MLX eval_gpu kernel and default `blocks` selection for the vector path
// (1 <= L <= 8 and L * gqa <= 32, D in {64, 96, 128, 256}, no mask, no sinks,
// no window). `arch` is mx::metal::device_info()["architecture"].
// Reads no environment variables. On any unsupported shape, returns
// kind == kUnsupported with `refusal` naming the offending constraint.
PagedSdpaSelect paged_sdpa_select(const std::string& arch, int N, int Hq, int Hkv, int L, int D);

// `paged_sdpa_select` and `paged_sdpa_select_with_blocks` are functions of
// the architecture string and the shape, and of the explicit block count
// for the second. They do not read a pipeline. The thread maximum is not a
// function of the architecture string: one chip compiles a different
// maximum for each shader. The launch reads
// `MTL::ComputePipelineState::maxTotalThreadsPerThreadgroup` and refuses
// when the ordered reduction does not fit.
//
// Same shape validation as paged_sdpa_select, with an explicit typed `blocks`
// count for the 2-pass vector kernel.
// Requires `blocks > 0 && blocks % 32 == 0` (no silent rounding) and a shape
// eligible for the 2-pass vector kernel. Refuses by name in `refusal` otherwise.
PagedSdpaSelect paged_sdpa_select_with_blocks(const std::string& arch, int N, int Hq, int Hkv,
                                              int L, int D, int blocks);

struct PagedKvView {
    const mlx::core::array* pool = nullptr;         // [pages, page_floats] bf16
    const mlx::core::array* block_table = nullptr;  // [num_blocks] uint32
    uint32_t ctx = 0;                               // cached tokens in pages
    uint32_t page_tokens = 0;                       // P (> 0)
    uint32_t page_floats = 0;                       // elements per page row
    uint32_t slot_base = 0;                         // element offset of this layer's slot in a page
};

// q: [Hq, L, D] bf16; new_k/new_v: [Hkv, n_new, D] bf16 with n_new >= L (the query rows are the
// last L of the n_new new tokens; for S1 n_new == L). Returns [Hq, L, D] bf16.
// Causal over the L new rows when L > 1 (MLX's vector rule). Throws
// std::invalid_argument naming the offending field when sel.kind == kUnsupported
// or inputs disagree, and when a block table that holds values (not a tracer inside mx::compile) names a page
// outside the pool ("block table names a page outside the pool (block=..., page=..., pages=...)"; audit
// 2026-12-28, D1). paged_sdpa_rows and paged_sdpa_write_first refuse the same.
// `n_ctx` (packet T-S1a): when given, a uint32 [2] array {N, ctx} that the kernel's meta takes in
// place of kv.ctx + n_new and kv.ctx, so a traced step program holds no context length. The
// selection `sel` must still be the one for that N; kv.ctx is then read only by the checks.
mlx::core::array paged_sdpa(const mlx::core::array& q, const mlx::core::array& new_k,
                            const mlx::core::array& new_v, const PagedKvView& kv, float scale,
                            const PagedSdpaSelect& sel, mlx::core::StreamOrDevice s = {},
                            const mlx::core::array* n_ctx = nullptr);

// PR-PAGED-3 arm R2 (extents). A run is `length` tokens starting at token `first`, held in
// physically adjacent pages starting at pool page `first_page`. Runs cover [0, ctx) in order,
// start on page boundaries, use each pool page at most once, and only the last may end mid-page.
struct PagedRun {
    uint32_t first = 0;
    uint32_t length = 0;
    uint32_t first_page = 0;
};
struct PagedRunsView {
    const mlx::core::array* pool = nullptr;      // [pages, page_floats] bf16
    const std::vector<PagedRun>* runs = nullptr;  // host copy; validated before launch
    uint32_t ctx = 0;
    uint32_t page_tokens = 0;  // power of two in 1..1024, compiled as a constant
    uint32_t page_floats = 0;
    uint32_t slot_base = 0;
};
// Merges consecutive blocks whose pages are physically adjacent into one run.
std::vector<PagedRun> paged_runs_from_block_table(const std::vector<uint32_t>& block_table,
                                                  uint32_t ctx, uint32_t page_tokens);
// Same contract and result as paged_sdpa with a two-pass selection, byte for byte, with K/V
// addressed by runs instead of the block table. Refuses by name (std::invalid_argument) any
// run that leaves a gap, overlaps, is off a page boundary, reuses a page or leaves the pool,
// and any selection other than the two-pass kernel.
mlx::core::array paged_sdpa_runs(const mlx::core::array& q, const mlx::core::array& new_k,
                                 const mlx::core::array& new_v, const PagedRunsView& kv, float scale,
                                 const PagedSdpaSelect& sel, mlx::core::StreamOrDevice s = {});
// PR-PAGED-5 arm W (write-first), one new token: writes new_k/new_v [Hkv, 1, D] into token ctx's
// slot of its page (block ctx / P of kv.block_table) on the GPU, the same bytes and offsets as the
// served executor's host row write, then reads all ctx + 1 keys through the block table in one loop
// with no new-key path. The pool is modified in place. Returns [Hq, 1, D] bf16, byte-equal to
// paged_sdpa on the same inputs. write_token must equal kv.ctx (refused as a wrong slot otherwise);
// a block table shorter than ceil((ctx + 1) / P) is refused before launch.
mlx::core::array paged_sdpa_write_first(const mlx::core::array& q, const mlx::core::array& new_k,
                                        const mlx::core::array& new_v, const PagedKvView& kv,
                                        uint32_t write_token, float scale, const PagedSdpaSelect& sel,
                                        mlx::core::StreamOrDevice s = {});
// Typed configuration for paged_sdpa_rows. No environment variables are read.
struct PagedSdpaRowsConfig {
    int rows_per_simdgroup = 1;    // power of two in [1, 32]
    int tile_k = 4;                // keys prefetched per inner loop step, in [1, 8]
    int blocks = 0;                // 0 = use paged_sdpa_select default; else positive multiple of 32
    int max_simdgroups_per_tg = 8; // threadgroup cap in simdgroups, in [1, 32] (must be >= gqa)
};

// Row-invariant verify attention: q [Hq, M, D], new_k/new_v [Hkv, M, D] (the M new tokens),
// 1 <= M <= 32. One kernel pass over the paged K/V serves all M rows; row r attends keys
// [0, ctx + r] and is bitwise equal to the M = 1 paged_sdpa call (ctx + r cached tokens + 1
// new token) with the same `blocks`.
// When cfg.blocks == 0, verifies that paged_sdpa_select gives the same 2-pass `blocks` at
// N = ctx + 1 and N = ctx + M (audit F2); refuses by name if an architecture's default block
// count changes across [ctx + 1, ctx + M]. Returns [Hq, M, D] bf16.
mlx::core::array paged_sdpa_rows(const mlx::core::array& q, const mlx::core::array& new_k,
                                 const mlx::core::array& new_v, const PagedKvView& kv, float scale,
                                 const std::string& arch, const PagedSdpaRowsConfig& cfg = {},
                                 mlx::core::StreamOrDevice s = {});

// Packet ATT: one new token of each of M sequences, each with its own block table and cached length.
struct PagedKvStreams {
    const mlx::core::array* pool = nullptr;            // [pages, page_floats] bf16
    std::vector<std::vector<uint32_t>> block_tables;   // [M], pages of each sequence in order
    std::vector<uint32_t> ctx;                         // [M] cached tokens in pages
    uint32_t page_tokens = 0;
    uint32_t page_floats = 0;
    uint32_t slot_base = 0;
};
// q [M, Hq, 1, D], new_k/new_v [M, Hkv, n_new, D]. Returns [M, Hq, 1, D] bf16, row i bitwise equal to paged_sdpa of
// sequence i alone with the selection paged_sdpa_select gives its key count ctx[i] + n_new. That selection never
// depends on M: sequences whose selection differs run in separate launches, the others share one. Refuses by name
// what paged_sdpa refuses, and a block table that names a page outside the pool.
mlx::core::array paged_sdpa_streams(const mlx::core::array& q, const mlx::core::array& new_k,
                                    const mlx::core::array& new_v, const PagedKvStreams& kv, float scale,
                                    const std::string& arch, mlx::core::StreamOrDevice s = {});

// One compiled pipeline. `maximum` is MTLComputePipelineState::maxTotalThreadsPerThreadgroup
// for that pipeline, read from the pipeline. `kernel` is the Metal function name.
struct PagedPipelineMax {
    std::string kernel;
    int maximum = 0;
};

// Compiles the pipelines the paged kernels use for the supported head sizes and
// prints `PIPELINE <kernel> maximum=<n>` for each. The number is not a source constant.
void paged_sdpa_print_pipeline_maxima();

}  // namespace rt

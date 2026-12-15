// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/rt_mlx_executor.h
// (copy of sandbox/mlx-executor, unchanged apart from this header).
// Intake IR-A-MLX-01 (ONE_MIND.md 4.6).
// MLX-backed executor (RT_EXECUTOR_MLX), first slice. PROPOSED.
//
// Scope v0 (checked at construction and per plan; violations return
// RT_UNSUPPORTED exactly like the reference executor's own rejections):
//  - Fresh prefill only: every sequence's context_len must be 0 (so
//    snapshot_in is always "none" when the model has recurrent layers,
//    per the ABI v2 invariant). Continuation from existing pages is not
//    yet supported by this executor.
//  - No RT_LAYER_SLIDING_ATTENTION layers and no kv_source >= 0
//    (KV-sharing) layers in the model. Both are follow-up work.
//
// Everything these allow (RT_LAYER_FULL_ATTENTION, RT_LAYER_GATED_DELTA,
// RT_LAYER_MAMBA2, RT_LAYER_MLP_ONLY, RoPE/TPPE/NoPE, GQA, MoE as a
// no-op exactly like the reference) is computed the same way the
// reference executor defines it (same hashes, same position encoding,
// same recurrent decay, same sampling), with two parts of that
// computation moved onto MLX instead of hand-written C++ loops:
//   1. The attention forward (QK^T softmax V) per sequence per layer,
//      via mlx::core::fast::scaled_dot_product_attention.
//   2. The final logit projection, as one matmul against two weight
//      matrices built once at construction from the same per-vocab
//      hashes the reference recomputes on every request.
//
// The recurrent-state update and sampling stay identical CPU code to
// the reference executor (same formulas, same order): both are O(L)
// reductions where MLX dispatch overhead would dominate the real cost.
//
// Evidence label: COMPONENT-TESTED against the reference executor at
// toy scale within a stated tolerance (native/rt/tests/test_mlx_executor.cpp);
// not bit-identical, because softmax/matmul accumulation order differs.
#pragma once
#include "rt_executor.h"

namespace rt {

std::unique_ptr<Executor> make_mlx_executor(const rt_model_desc& model, uint32_t page_tokens);

}  // namespace rt

// Real-weight MLX executor (RT_EXECUTOR_MLX + rt_weights_desc). PROPOSED.
// Design and frozen gates: docs/RT_MOE_E2E_DESIGN.md.
//
// Scope (this slice): tensor naming RT_TENSORS_SAFETENSORS_V1; layer kinds
// FULL_ATTENTION (RT_POS_ROPE, half-split, rope_split == rope_dims / 2,
// rope_freq_dims == rope_dims, no KV sharing) and GATED_DELTA; mlp kind MOE.
// Anything else is RT_UNSUPPORTED at construction. Drafts are RT_UNSUPPORTED
// per sequence. Activations are float32; sequences in a plan run one at a
// time in plan order. Past K/V is read from, and new K/V written to, the f32
// host pages in KvLayout order; recurrent state lives in the snapshot as, per
// gated-delta layer in layer order, [state Hv*Dv*Dk | conv (K-1)*(2*Hk*Dk + Hv*Dv)].
#pragma once
#include "rt_executor.h"

namespace rt {

// Checks an rt_weights_desc against an already validated model (rules in
// rt_abi.h). Throws Failure(RT_INVALID_ARGUMENT / RT_UNSUPPORTED). No MLX.
void validate_weights(const rt_model_desc& model, const rt_weights_desc& weights);

// Loads every shard, checks every tensor the forward uses, then returns.
std::unique_ptr<Executor> make_mlx_model_executor(const rt_model_desc& model, const rt_weights_desc& weights,
                                                  uint32_t page_tokens);

}  // namespace rt

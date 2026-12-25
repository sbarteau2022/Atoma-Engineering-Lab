// Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b,
// native/rt/rt_mlx_model_executor.h. Intake IR-A-MLX-01, stage I7 (ONE_MIND.md 4.6).
// Real-weight MLX executor (RT_EXECUTOR_MLX + rt_weights_desc + rt_mlx_settings). PROPOSED.
//
// Scope: tensor naming RT_TENSORS_SAFETENSORS_V1; layer kinds FULL_ATTENTION
// (RT_POS_ROPE, half-split, rope_split == rope_dims / 2, rope_freq_dims ==
// rope_dims, no KV sharing) and GATED_DELTA; feed-forward kinds MOE (source
// code) and DENSE (new code in this repository). Anything else is
// RT_UNSUPPORTED at construction, naming the layer. Activations are bfloat16;
// the page pool must be bfloat16 and the snapshot pool float32. Sequences in a plan
// run one at a time in plan order. Past K/V is read from, and new K/V written
// to, the pages in KvLayout order; recurrent state lives in the snapshot as,
// per gated-delta layer in layer order,
// [state Hv*Dv*Dk | conv (K-1)*(2*Hk*Dk + Hv*Dv)].
//
// The executor reads no environment variable. Its switches are rt_mlx_settings.
// What changed from the source is listed at the top of the .cpp.
#pragma once
#include "rt_executor.h"

namespace rt {

// Empty when the file at `path` has this SHA-256, else why not.
std::string mlx_file_refusal(const std::string& path, const std::string& sha256_hex);

// Holds the files of `loaded` to `files`, pairs of "<SHA-256> <file name>", by name, wherever they lie. A file whose name
// is not in `files` is refused if it is MLX's library (the first of `loaded`), its shaders or from the wheel's directory
// of side libraries, and passed over otherwise. On macOS only the library and the shaders are looked at. The build states `files` (RT_MLX_FILES, om-engine-sys's build.rs); the first executor of a process looks at what
// the loader has in fact taken, wherever it lies.
std::string mlx_library_refusal(const std::vector<std::string>& loaded, const char* files);

// Checks an rt_weights_desc against an already validated model (rules in
// rt_abi.h). Throws Failure(RT_INVALID_ARGUMENT / RT_UNSUPPORTED). No MLX.
void validate_weights(const rt_model_desc& model, const rt_weights_desc& weights);

// Checks an rt_mlx_settings (rules in rt_abi.h). Throws
// Failure(RT_INVALID_ARGUMENT). No MLX.
void validate_mlx_settings(const rt_mlx_settings& settings);

// A valid settings value (paged read, fast MoE decode, no profile, no ignored
// prefix). The engine never assumes it: rt_engine_create_mlx takes the caller's.
rt_mlx_settings default_mlx_settings();

// Refuses what a sequence step asks and no parity run of this executor covers:
// draft tokens, embed spans, seeded sampling. Throws Failure(RT_UNSUPPORTED)
// naming it. With `verify_arm` (RT_MLX_ARM_VERIFY) the drafts PR-VERIFY-M-1
// asks for are let through, and no others. No MLX.
void validate_mlx_step(const rt_seq_plan& seq, bool verify_arm = false, size_t seqs_in_plan = 1);

// Loads every shard, checks every tensor the forward reads and refuses every
// tensor it does not, builds and runs the compiled functions once, then returns.
std::unique_ptr<Executor> make_mlx_model_executor(const rt_model_desc& model, const rt_weights_desc& weights,
                                                  const rt_weight_conventions& conventions,
                                                  const rt_mlx_settings& settings, uint32_t page_tokens);

}  // namespace rt

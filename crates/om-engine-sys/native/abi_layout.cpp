// Reports how the C++ compiler laid out the descriptors of rt_abi.h that the
// Rust mirror (src/abi.rs) transcribes by hand: every field offset, then the
// struct size, struct by struct. The Rust side compares the list with its own
// before a descriptor crosses the boundary (om_engine_sys::abi::verify_layout).
//
// Provenance: new code, written for this repository (ONE_MIND.md section
// 3.3; intake record IR-A-ADAPT-01, section 4.6). The source pinned sizes
// only. The header it reads is native/rt/rt_abi.h (intake IR-A-ENG-01).

#include "rt_abi.h"

#include <cstddef>
#include <cstdint>

#define O(type, field) static_cast<uint32_t>(offsetof(type, field))
#define S(type) static_cast<uint32_t>(sizeof(type))

namespace {

const uint32_t kLayout[] = {
    O(rt_layer_desc, kind),
    O(rt_layer_desc, mlp_kind),
    O(rt_layer_desc, window),
    O(rt_layer_desc, position_scheme),
    O(rt_layer_desc, q_heads),
    O(rt_layer_desc, kv_heads),
    O(rt_layer_desc, head_dim),
    O(rt_layer_desc, rope_dims),
    O(rt_layer_desc, rope_split),
    O(rt_layer_desc, rope_freq_dims),
    O(rt_layer_desc, rope_layout),
    O(rt_layer_desc, kv_source),
    O(rt_layer_desc, rope_theta),
    O(rt_layer_desc, attn_scale),
    O(rt_layer_desc, state_bytes),
    S(rt_layer_desc),

    O(rt_tppe_desc, arm),
    O(rt_tppe_desc, radial_law),
    O(rt_tppe_desc, omega_fast),
    O(rt_tppe_desc, omega_slow),
    O(rt_tppe_desc, coupling_fast),
    O(rt_tppe_desc, coupling_slow),
    O(rt_tppe_desc, drive_fast),
    O(rt_tppe_desc, drive_slow),
    O(rt_tppe_desc, radial_start),
    O(rt_tppe_desc, radial_span),
    O(rt_tppe_desc, radial_gain),
    O(rt_tppe_desc, multiscale_base),
    S(rt_tppe_desc),

    O(rt_injection, site),
    O(rt_injection, layer),
    O(rt_injection, level),
    O(rt_injection, reserved),
    S(rt_injection),

    O(rt_model_desc, abi_version),
    O(rt_model_desc, layer_count),
    O(rt_model_desc, layers),
    O(rt_model_desc, hidden_size),
    O(rt_model_desc, vocab_size),
    O(rt_model_desc, recurrent_state_bytes),
    O(rt_model_desc, dtype),
    O(rt_model_desc, reserved0),
    O(rt_model_desc, weights_manifest),
    O(rt_model_desc, tppe),
    O(rt_model_desc, weights_sha256),
    O(rt_model_desc, injections),
    O(rt_model_desc, injection_count),
    O(rt_model_desc, feature_levels),
    S(rt_model_desc),

    O(rt_quant_rule, module),
    O(rt_quant_rule, group_size),
    O(rt_quant_rule, bits),
    S(rt_quant_rule),

    O(rt_weights_desc, abi_version),
    O(rt_weights_desc, tensor_naming),
    O(rt_weights_desc, shard_count),
    O(rt_weights_desc, quant_rule_count),
    O(rt_weights_desc, shards),
    O(rt_weights_desc, quant_rules),
    O(rt_weights_desc, prefix),
    O(rt_weights_desc, quant_group_size),
    O(rt_weights_desc, quant_bits),
    O(rt_weights_desc, norm_eps),
    O(rt_weights_desc, attn_output_gate),
    O(rt_weights_desc, attn_qk_norm),
    O(rt_weights_desc, moe_experts),
    O(rt_weights_desc, moe_top_k),
    O(rt_weights_desc, moe_intermediate),
    O(rt_weights_desc, moe_shared_intermediate),
    O(rt_weights_desc, moe_norm_topk_prob),
    O(rt_weights_desc, gd_key_heads),
    O(rt_weights_desc, gd_value_heads),
    O(rt_weights_desc, gd_key_dim),
    O(rt_weights_desc, gd_value_dim),
    O(rt_weights_desc, gd_conv_kernel),
    O(rt_weights_desc, tie_embeddings),
    S(rt_weights_desc),
};

} // namespace

extern "C" {

// Copies up to `capacity` entries into `out` and returns how many the header
// has. `version` receives RT_ABI_VERSION as this file was compiled.
uint32_t om_abi_layout(uint32_t* out, uint32_t capacity, uint32_t* version) {
    const uint32_t count = static_cast<uint32_t>(sizeof(kLayout) / sizeof(kLayout[0]));
    if (version != nullptr) *version = RT_ABI_VERSION;
    if (out != nullptr) {
        for (uint32_t i = 0; i < count && i < capacity; ++i) out[i] = kLayout[i];
    }
    return count;
}

} // extern "C"

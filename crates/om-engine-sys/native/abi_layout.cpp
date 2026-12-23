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

    O(rt_weight_conventions, abi_version),
    O(rt_weight_conventions, ffn_activation),
    O(rt_weight_conventions, gd_conv_activation),
    O(rt_weight_conventions, gd_gate_activation),
    O(rt_weight_conventions, gd_conv_layout),
    O(rt_weight_conventions, gd_l2_eps),
    O(rt_weight_conventions, norm_offset),
    S(rt_weight_conventions),

    O(rt_mlx_settings, abi_version),
    O(rt_mlx_settings, attn_read),
    O(rt_mlx_settings, moe_path),
    O(rt_mlx_settings, profile),
    O(rt_mlx_settings, ignored_prefix_count),
    O(rt_mlx_settings, test_arm),
    O(rt_mlx_settings, math),
    O(rt_mlx_settings, reserved),
    O(rt_mlx_settings, ignored_prefixes),
    S(rt_mlx_settings),

    O(rt_overlap_stats, on),
    O(rt_overlap_stats, held),
    O(rt_overlap_stats, enqueued),
    O(rt_overlap_stats, used),
    O(rt_overlap_stats, dropped),
    S(rt_overlap_stats),
    O(rt_memory_stats, active_bytes),
    O(rt_memory_stats, cache_bytes),
    O(rt_memory_stats, peak_active_bytes),
    O(rt_memory_stats, cache_limit_bytes),
    S(rt_memory_stats),

    O(rt_error, status),
    O(rt_error, message),
    S(rt_error),

    O(rt_pool_desc, page_tokens),
    O(rt_pool_desc, page_count),
    O(rt_pool_desc, host_page_count),
    O(rt_pool_desc, snapshot_count),
    O(rt_pool_desc, max_in_flight),
    O(rt_pool_desc, executor),
    S(rt_pool_desc),

    O(rt_engine_caps, abi_version),
    O(rt_engine_caps, layer_count),
    O(rt_engine_caps, attention_layers),
    O(rt_engine_caps, recurrent_layers),
    O(rt_engine_caps, max_kv_heads),
    O(rt_engine_caps, max_head_dim),
    O(rt_engine_caps, page_tokens),
    O(rt_engine_caps, page_count),
    O(rt_engine_caps, snapshot_count),
    O(rt_engine_caps, determinism_modes),
    O(rt_engine_caps, max_in_flight),
    O(rt_engine_caps, executor),
    O(rt_engine_caps, page_bytes),
    O(rt_engine_caps, snapshot_bytes),
    O(rt_engine_caps, page_dtype),
    O(rt_engine_caps, snapshot_dtype),
    S(rt_engine_caps),

    O(rt_page_ref, index),
    O(rt_page_ref, generation),
    S(rt_page_ref),

    O(rt_snapshot_ref, index),
    O(rt_snapshot_ref, generation),
    S(rt_snapshot_ref),

    O(rt_embed_ref, index),
    O(rt_embed_ref, generation),
    S(rt_embed_ref),

    O(rt_embed_span, query_offset),
    O(rt_embed_span, rows),
    O(rt_embed_span, embed),
    O(rt_embed_span, embed_row),
    O(rt_embed_span, reserved),
    S(rt_embed_span),

    O(rt_sample_spec, kind),
    O(rt_sample_spec, temperature),
    O(rt_sample_spec, top_p),
    O(rt_sample_spec, top_k),
    O(rt_sample_spec, seed),
    S(rt_sample_spec),

    O(rt_seq_plan, seq_id),
    O(rt_seq_plan, query_len),
    O(rt_seq_plan, context_len),
    O(rt_seq_plan, first_position),
    O(rt_seq_plan, block_offset),
    O(rt_seq_plan, block_count),
    O(rt_seq_plan, flags),
    O(rt_seq_plan, snapshot_in),
    O(rt_seq_plan, snapshot_out),
    O(rt_seq_plan, sample),
    O(rt_seq_plan, draft_offset),
    O(rt_seq_plan, draft_count),
    O(rt_seq_plan, emit_logits),
    O(rt_seq_plan, reserved),
    O(rt_seq_plan, embed_offset),
    O(rt_seq_plan, embed_count),
    S(rt_seq_plan),

    O(rt_step_plan, abi_version),
    O(rt_step_plan, mode),
    O(rt_step_plan, plan_id),
    O(rt_step_plan, seqs),
    O(rt_step_plan, seq_count),
    O(rt_step_plan, token_count),
    O(rt_step_plan, tokens),
    O(rt_step_plan, cu_seqlens),
    O(rt_step_plan, block_table),
    O(rt_step_plan, block_table_len),
    O(rt_step_plan, draft_token_count),
    O(rt_step_plan, draft_tokens),
    O(rt_step_plan, embed_spans),
    O(rt_step_plan, embed_span_count),
    O(rt_step_plan, reserved_v3),
    S(rt_step_plan),

    O(rt_seq_result, seq_id),
    O(rt_seq_result, token_offset),
    O(rt_seq_result, token_count),
    O(rt_seq_result, accepted_drafts),
    O(rt_seq_result, status),
    O(rt_seq_result, snapshot_out),
    S(rt_seq_result),

    O(rt_step_result, plan_id),
    O(rt_step_result, status),
    O(rt_step_result, seq_count),
    O(rt_step_result, seqs),
    O(rt_step_result, seq_capacity),
    O(rt_step_result, token_capacity),
    O(rt_step_result, tokens),
    O(rt_step_result, token_count),
    O(rt_step_result, reserved),
    O(rt_step_result, logits),
    O(rt_step_result, logits_capacity),
    O(rt_step_result, logits_count),
    O(rt_step_result, encode_ns),
    O(rt_step_result, gpu_ns),
    O(rt_step_result, receipt_sha256),
    S(rt_step_result),

    O(rt_step_detail, ticket),
    O(rt_step_detail, prev_ticket),
    O(rt_step_detail, submit_ns),
    O(rt_step_detail, start_ns),
    O(rt_step_detail, exec_end_ns),
    O(rt_step_detail, done_ns),
    O(rt_step_detail, collect_ns),
    O(rt_step_detail, gap_ns),
    O(rt_step_detail, prev_callback_ns),
    O(rt_step_detail, submit_cost_ns),
    O(rt_step_detail, receipt_ns),
    O(rt_step_detail, gpu_ns),
    O(rt_step_detail, digest_check_ns),
    O(rt_step_detail, seq_count),
    O(rt_step_detail, failed_seqs),
    O(rt_step_detail, tokens_out),
    O(rt_step_detail, queue_depth),
    O(rt_step_detail, failure),
    O(rt_step_detail, reserved),
    S(rt_step_detail),

    // Packet SV-1 (2026-12-15): an addition; RT_ABI_VERSION is unchanged.
    O(rt_accel_arch, kind),
    O(rt_accel_arch, known),
    O(rt_accel_arch, families_asked),
    O(rt_accel_arch, families),
    O(rt_accel_arch, features_probed),
    O(rt_accel_arch, features),
    O(rt_accel_arch, arch_id),
    O(rt_accel_arch, note),
    S(rt_accel_arch),

    // Outside audit 2026-12-19 (ONE_MIND.md 8.4.21): the two hardware records
    // the Rust side reads had a pinned size and unchecked offsets.
    O(rt_substrate, os),
    O(rt_substrate, arch),
    O(rt_substrate, logical_cores),
    O(rt_substrate, perf_cores),
    O(rt_substrate, memory_bytes),
    O(rt_substrate, page_bytes),
    O(rt_substrate, backends),
    O(rt_substrate, known),
    O(rt_substrate, reserved),
    O(rt_substrate, cpu_name),
    S(rt_substrate),
    O(rt_accel, kind),
    O(rt_accel, unified_memory),
    O(rt_accel, working_set_bytes),
    O(rt_accel, max_buffer_bytes),
    O(rt_accel, known),
    O(rt_accel, reserved),
    O(rt_accel, name),
    S(rt_accel),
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

//! Raw mirror of `native/rt/rt_abi.h` (ABI v4), as far as this crate calls it.
//!
//! Provenance: rebuilt from `src/rt/abi.rs` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`; intake record
//! IR-A-ADAPT-01 (ONE_MIND.md §4.6). It carries the layer, model,
//! TPPE, injection, quantization and weights descriptors and their constants,
//! and the pool, step, result and probe types of the calls bound in
//! `crate::engine` and the crate root.
//!
//! The sizes are pinned at compile time, [`verify_layout`] compares every
//! field offset with what the C++ compiler gives the header
//! (`native/abi_layout.cpp`), and `tests/abi_header.rs` compares constants,
//! field types and call signatures with the header's text.
//!
//! Beside the `#[repr(C)]` types and constants there is only the layout check
//! ([`verify_layout`] and what it compares). [`crate::raw`] and
//! [`crate::weights`] build the types from the typed forms.
#![allow(non_camel_case_types)]

use om_ir::OmError;
use std::ffi::c_char;
use std::mem::{offset_of, size_of};

pub const RT_ABI_VERSION: u32 = 4;

pub const RT_LAYER_FULL_ATTENTION: u32 = 1;
pub const RT_LAYER_GATED_DELTA: u32 = 2;
pub const RT_LAYER_SLIDING_ATTENTION: u32 = 3;
pub const RT_LAYER_MAMBA2: u32 = 4;
pub const RT_LAYER_MLP_ONLY: u32 = 5;

pub const RT_MLP_DENSE: u32 = 1;
pub const RT_MLP_MOE: u32 = 2;
pub const RT_MLP_NONE: u32 = 3;

pub const RT_POS_NONE: u32 = 0;
pub const RT_POS_ROPE: u32 = 1;
pub const RT_POS_TPPE: u32 = 2;

pub const RT_ROPE_HALF_SPLIT: u32 = 1;
pub const RT_ROPE_INTERLEAVED: u32 = 2;

pub const RT_TPPE_MULTISCALE_SPIRAL_V3: u32 = 1;
pub const RT_TPPE_TWO_ANGLE_V2: u32 = 2;
pub const RT_TPPE_LINEAR_LOG_V1: u32 = 1;
pub const RT_TPPE_LOG_V1: u32 = 2;

pub const RT_DTYPE_F32: u32 = 1;
pub const RT_DTYPE_BF16: u32 = 2;
pub const RT_DTYPE_F16: u32 = 3;

pub const RT_INJECT_INPUT: u32 = 0;
pub const RT_INJECT_AFTER_LAYER: u32 = 1;

/// Status codes (`RT_OK` ... `RT_UNKNOWN_TICKET`).
pub const RT_OK: i32 = 0;
pub const RT_INVALID_ARGUMENT: i32 = 1;
pub const RT_STALE_REF: i32 = 2;
pub const RT_OUT_OF_PAGES: i32 = 3;
pub const RT_BUSY: i32 = 4;
pub const RT_NOT_READY: i32 = 5;
pub const RT_UNSUPPORTED: i32 = 6;
pub const RT_INTERNAL: i32 = 7;
pub const RT_SHUTDOWN: i32 = 8;
pub const RT_UNKNOWN_TICKET: i32 = 9;

/// `rt_seq_plan.flags`: the one query token is the token the engine sampled
/// for the sequence in the step it ran just before (packet ASYNC-1).
pub const RT_SEQ_RELAY: u32 = 1;
/// `rt_capture_read` kinds and the bound on held captures (packet ASYNC-1).
pub const RT_CAPTURE_PAGE: u32 = 1;
pub const RT_CAPTURE_SNAPSHOT: u32 = 2;
pub const RT_CAPTURE_MAX_HELD: u32 = 8;

pub const RT_EXECUTOR_REFERENCE: u32 = 1;
pub const RT_EXECUTOR_MLX: u32 = 2;

pub const RT_MODE_DETERMINISTIC: u32 = 1;
pub const RT_MODE_FAST: u32 = 2;

pub const RT_SAMPLE_GREEDY: u32 = 0;
pub const RT_SAMPLE_SEEDED: u32 = 1;

/// Tensor naming: standard safetensors hybrid-MoE layout (`rt_abi.h`).
pub const RT_TENSORS_SAFETENSORS_V1: u32 = 1;

/// `rt_engine_set_step_program` modes (packet T-S1a).
pub const RT_STEP_PROGRAM_OFF: u32 = 0;
pub const RT_STEP_PROGRAM_COMPILED: u32 = 1;
pub const RT_STEP_PROGRAM_FUSED: u32 = 2;

/// `rt_engine_set_math` modes (packet T-S1c).
pub const RT_MATH_LIBRARY: u32 = 0;
pub const RT_MATH_PINNED: u32 = 1;
/// Pinned math plus the exact quantized matrix-vector product (packet T-S1d).
pub const RT_MATH_EXACT: u32 = 2;
/// The whole step in block fixed point (packet FX-5a). Chosen at creation only, through
/// `rt_mlx_settings::math`; `rt_engine_set_math` refuses it on an engine created otherwise.
pub const RT_MATH_FIXED: u32 = 3;

/// `rt_engine_set_gdn_verify` modes (packet GDN-REPLAY).
pub const RT_GDN_VERIFY_KEEP: u32 = 0;
pub const RT_GDN_VERIFY_REPLAY: u32 = 1;

pub const RT_TOP_IDS: usize = 8;
pub const RT_TOP_LAST: usize = 64;

pub const RT_MLX_ATTN_GATHER_SDPA: u32 = 1;
pub const RT_MLX_ATTN_PAGED_DECODE: u32 = 2;
pub const RT_MLX_MOE_DECODE_FAST: u32 = 1;
pub const RT_MLX_MOE_GENERAL: u32 = 2;
pub const RT_MLX_ARM_NONE: u32 = 0;
pub const RT_MLX_ARM_VERIFY: u32 = 4;
pub const RT_MLX_GD_LIBRARY: u32 = 0;
pub const RT_MLX_GD_ONE_TOKEN: u32 = 1;

pub const RT_OS_UNKNOWN: u32 = 0;
pub const RT_OS_LINUX: u32 = 1;
pub const RT_OS_MACOS: u32 = 2;
pub const RT_ARCH_UNKNOWN: u32 = 0;
pub const RT_ARCH_X86_64: u32 = 1;
pub const RT_ARCH_ARM64: u32 = 2;
pub const RT_SUBSTRATE_KNOWN_CORES: u32 = 1;
pub const RT_SUBSTRATE_KNOWN_PERF_CORES: u32 = 2;
pub const RT_SUBSTRATE_KNOWN_MEMORY: u32 = 4;
pub const RT_SUBSTRATE_KNOWN_CPU_NAME: u32 = 8;
pub const RT_ACCEL_NONE: u32 = 0;
pub const RT_ACCEL_METAL: u32 = 1;
pub const RT_ACCEL_MLX_CPU: u32 = 2;
pub const RT_ACCEL_CUDA: u32 = 3;
pub const RT_ACCEL_KNOWN_NAME: u32 = 1;
pub const RT_ACCEL_KNOWN_WORKING_SET: u32 = 2;
pub const RT_ACCEL_KNOWN_MAX_BUFFER: u32 = 4;
pub const RT_ACCEL_ARCH_KNOWN_ID: u32 = 1;

/// Weight conventions (`rt_weight_conventions`, packet MC-1).
pub const RT_ACT_SILU: u32 = 1;
pub const RT_CONV_LAYOUT_CHANNEL_KERNEL: u32 = 1;
pub const RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL: u32 = 2;
pub const RT_NORM_ROLE_INPUT: usize = 0;
pub const RT_NORM_ROLE_POST_ATTENTION: usize = 1;
pub const RT_NORM_ROLE_FINAL: usize = 2;
pub const RT_NORM_ROLE_Q: usize = 3;
pub const RT_NORM_ROLE_K: usize = 4;
pub const RT_NORM_ROLE_GATED: usize = 5;
pub const RT_NORM_ROLE_COUNT: usize = 6;

/// Per-layer geometry; the rules are written above the struct in `rt_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_layer_desc {
    pub kind: u32,
    pub mlp_kind: u32,
    pub window: u32,
    pub position_scheme: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rope_dims: u32,
    pub rope_split: u32,
    pub rope_freq_dims: u32,
    pub rope_layout: u32,
    pub kv_source: i32,
    pub rope_theta: f32,
    pub attn_scale: f32,
    pub state_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_tppe_desc {
    pub arm: u32,
    pub radial_law: u32,
    pub omega_fast: f64,
    pub omega_slow: f64,
    pub coupling_fast: f64,
    pub coupling_slow: f64,
    pub drive_fast: f64,
    pub drive_slow: f64,
    pub radial_start: f64,
    pub radial_span: f64,
    pub radial_gain: f64,
    pub multiscale_base: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_injection {
    pub site: u32,
    pub layer: u32,
    pub level: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_model_desc {
    pub abi_version: u32,
    pub layer_count: u32,
    pub layers: *const rt_layer_desc,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub recurrent_state_bytes: u64,
    pub dtype: u32,
    pub reserved0: u32,
    pub weights_manifest: *const c_char,
    pub tppe: *const rt_tppe_desc,
    pub weights_sha256: [u8; 32],
    pub injections: *const rt_injection,
    pub injection_count: u32,
    pub feature_levels: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_quant_rule {
    pub module: *const c_char,
    pub group_size: u32,
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_weights_desc {
    pub abi_version: u32,
    pub tensor_naming: u32,
    pub shard_count: u32,
    pub quant_rule_count: u32,
    pub shards: *const *const c_char,
    pub quant_rules: *const rt_quant_rule,
    pub prefix: *const c_char,
    pub quant_group_size: u32,
    pub quant_bits: u32,
    pub norm_eps: f32,
    pub attn_output_gate: u32,
    pub attn_qk_norm: u32,
    pub moe_experts: u32,
    pub moe_top_k: u32,
    pub moe_intermediate: u32,
    pub moe_shared_intermediate: u32,
    pub moe_norm_topk_prob: u32,
    pub gd_key_heads: u32,
    pub gd_value_heads: u32,
    pub gd_key_dim: u32,
    pub gd_value_dim: u32,
    pub gd_conv_kernel: u32,
    pub tie_embeddings: u32,
}

/// `rt_weight_conventions`: facts of a family's reference code that its
/// configuration does not carry (packet MC-1).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_weight_conventions {
    pub abi_version: u32,
    pub ffn_activation: u32,
    pub gd_conv_activation: u32,
    pub gd_gate_activation: u32,
    pub gd_conv_layout: u32,
    pub gd_l2_eps: f32,
    pub norm_offset: [f32; RT_NORM_ROLE_COUNT],
}

/// `rt_mlx_settings`: the MLX executor's switches.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_mlx_settings {
    pub abi_version: u32,
    pub attn_read: u32,
    pub moe_path: u32,
    pub profile: u32,
    pub ignored_prefix_count: u32,
    pub test_arm: u32,
    /// `RT_MATH_*`, the math the engine is created with.
    pub math: u32,
    /// `RT_MLX_GD_*`, the gated-delta update of a call of one token.
    pub gd_token: u32,
    pub ignored_prefixes: *const *const c_char,
}

/// `rt_overlap_stats`: what became of the steps enqueued ahead.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_overlap_stats {
    pub on: u32,
    pub held: u32,
    pub enqueued: u64,
    pub used: u64,
    pub dropped: u64,
}

/// `rt_memory_stats`: what MLX's allocator holds, for the whole process.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_memory_stats {
    pub active_bytes: u64,
    pub cache_bytes: u64,
    pub peak_active_bytes: u64,
    pub cache_limit_bytes: u64,
}

/// `rt_error`: a status and a NUL-terminated message.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_error {
    pub status: i32,
    pub message: [c_char; 256],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_pool_desc {
    pub page_tokens: u32,
    pub page_count: u32,
    pub host_page_count: u32,
    pub snapshot_count: u32,
    pub max_in_flight: u32,
    pub executor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_engine_caps {
    pub abi_version: u32,
    pub layer_count: u32,
    pub attention_layers: u32,
    pub recurrent_layers: u32,
    pub max_kv_heads: u32,
    pub max_head_dim: u32,
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    pub determinism_modes: u32,
    pub max_in_flight: u32,
    pub executor: u32,
    pub page_bytes: u64,
    pub snapshot_bytes: u64,
    pub page_dtype: u32,
    pub snapshot_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct rt_page_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct rt_snapshot_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct rt_embed_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_embed_span {
    pub query_offset: u32,
    pub rows: u32,
    pub embed: rt_embed_ref,
    pub embed_row: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_sample_spec {
    pub kind: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_seq_plan {
    pub seq_id: u64,
    pub query_len: u32,
    pub context_len: u32,
    pub first_position: u32,
    pub block_offset: u32,
    pub block_count: u32,
    pub flags: u32,
    pub snapshot_in: rt_snapshot_ref,
    pub snapshot_out: rt_snapshot_ref,
    pub sample: rt_sample_spec,
    pub draft_offset: u32,
    pub draft_count: u32,
    pub emit_logits: u32,
    pub reserved: u32,
    pub embed_offset: u32,
    pub embed_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_step_plan {
    pub abi_version: u32,
    pub mode: u32,
    pub plan_id: u64,
    pub seqs: *const rt_seq_plan,
    pub seq_count: u32,
    pub token_count: u32,
    pub tokens: *const u32,
    pub cu_seqlens: *const u32,
    pub block_table: *const rt_page_ref,
    pub block_table_len: u32,
    pub draft_token_count: u32,
    pub draft_tokens: *const u32,
    pub embed_spans: *const rt_embed_span,
    pub embed_span_count: u32,
    pub reserved_v3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_seq_result {
    pub seq_id: u64,
    pub token_offset: u32,
    pub token_count: u32,
    pub accepted_drafts: u32,
    pub status: i32,
    pub snapshot_out: rt_snapshot_ref,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_step_result {
    pub plan_id: u64,
    pub status: i32,
    pub seq_count: u32,
    pub seqs: *mut rt_seq_result,
    pub seq_capacity: u32,
    pub token_capacity: u32,
    pub tokens: *mut u32,
    pub token_count: u32,
    pub reserved: u32,
    pub logits: *mut f32,
    pub logits_capacity: u64,
    pub logits_count: u64,
    pub encode_ns: u64,
    pub gpu_ns: u64,
    pub receipt_sha256: [u8; 32],
}

/// `rt_accel_arch` (packet SV-1): the accelerator's architecture string, GPU
/// families and compile probes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_accel_arch {
    pub kind: u32,
    pub known: u32,
    pub families_asked: u32,
    pub families: u32,
    pub features_probed: u32,
    pub features: u32,
    pub arch_id: [c_char; 64],
    pub note: [c_char; 128],
}

/// `rt_substrate` (packet P2-15): the host the engine runs on.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_substrate {
    pub os: u32,
    pub arch: u32,
    pub logical_cores: u32,
    pub perf_cores: u32,
    pub memory_bytes: u64,
    pub page_bytes: u32,
    pub backends: u32,
    pub known: u32,
    pub reserved: u32,
    pub cpu_name: [c_char; 96],
}

/// `rt_accel` (packet P2-15): the accelerator the engine could run on.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_accel {
    pub kind: u32,
    pub unified_memory: u32,
    pub working_set_bytes: u64,
    pub max_buffer_bytes: u64,
    pub known: u32,
    pub reserved: u32,
    pub name: [c_char; 96],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_step_detail {
    pub ticket: u64,
    pub prev_ticket: u64,
    pub submit_ns: u64,
    pub start_ns: u64,
    pub exec_end_ns: u64,
    pub done_ns: u64,
    pub collect_ns: u64,
    pub gap_ns: u64,
    pub prev_callback_ns: u64,
    pub submit_cost_ns: u64,
    pub receipt_ns: u64,
    pub gpu_ns: u64,
    /// Packet SV-7, ONE_MIND.md §8.4.9. Content-digest check cost of this step.
    pub digest_check_ns: u64,
    pub seq_count: u32,
    pub failed_seqs: u32,
    pub tokens_out: u32,
    pub queue_depth: u32,
    pub failure: rt_error,
    pub reserved: u32,
}

// Size pins: equal to the RT_STATIC_ASSERT values in rt_abi.h.
const _: () = {
    assert!(size_of::<rt_layer_desc>() == 64);
    assert!(size_of::<rt_tppe_desc>() == 88);
    assert!(size_of::<rt_injection>() == 16);
    assert!(size_of::<rt_model_desc>() == 104);
    assert!(size_of::<rt_quant_rule>() == 16);
    assert!(size_of::<rt_weights_desc>() == 104);
    assert!(size_of::<rt_weight_conventions>() == 48);
    assert!(size_of::<rt_mlx_settings>() == 40);
    assert!(size_of::<rt_overlap_stats>() == 32);
    assert!(size_of::<rt_memory_stats>() == 32);
    assert!(size_of::<rt_error>() == 260);
    assert!(size_of::<rt_pool_desc>() == 24);
    assert!(size_of::<rt_engine_caps>() == 72);
    assert!(size_of::<rt_page_ref>() == 8);
    assert!(size_of::<rt_snapshot_ref>() == 8);
    assert!(size_of::<rt_embed_ref>() == 8);
    assert!(size_of::<rt_embed_span>() == 24);
    assert!(size_of::<rt_sample_spec>() == 24);
    assert!(size_of::<rt_seq_plan>() == 96);
    assert!(size_of::<rt_step_plan>() == 88);
    assert!(size_of::<rt_seq_result>() == 32);
    assert!(size_of::<rt_step_result>() == 120);
    assert!(size_of::<rt_step_detail>() == 384);
    assert!(size_of::<rt_accel_arch>() == 216);
    assert!(size_of::<rt_substrate>() == 136);
    assert!(size_of::<rt_accel>() == 128);
};

macro_rules! layout {
    ($($ty:ident { $($field:ident),+ $(,)? })+) => {
        &[$(
            $((concat!(stringify!($ty), ".", stringify!($field)), offset_of!($ty, $field)),)+
            (concat!("sizeof(", stringify!($ty), ")"), size_of::<$ty>()),
        )+]
    };
}

/// Every field offset and struct size of this mirror, in the order
/// `native/abi_layout.cpp` reports the header's.
pub const LAYOUT: &[(&str, usize)] = layout! {
    rt_layer_desc {
        kind, mlp_kind, window, position_scheme, q_heads, kv_heads, head_dim, rope_dims,
        rope_split, rope_freq_dims, rope_layout, kv_source, rope_theta, attn_scale, state_bytes,
    }
    rt_tppe_desc {
        arm, radial_law, omega_fast, omega_slow, coupling_fast, coupling_slow, drive_fast,
        drive_slow, radial_start, radial_span, radial_gain, multiscale_base,
    }
    rt_injection { site, layer, level, reserved }
    rt_model_desc {
        abi_version, layer_count, layers, hidden_size, vocab_size, recurrent_state_bytes, dtype,
        reserved0, weights_manifest, tppe, weights_sha256, injections, injection_count,
        feature_levels,
    }
    rt_quant_rule { module, group_size, bits }
    rt_weights_desc {
        abi_version, tensor_naming, shard_count, quant_rule_count, shards, quant_rules, prefix,
        quant_group_size, quant_bits, norm_eps, attn_output_gate, attn_qk_norm, moe_experts,
        moe_top_k, moe_intermediate, moe_shared_intermediate, moe_norm_topk_prob, gd_key_heads,
        gd_value_heads, gd_key_dim, gd_value_dim, gd_conv_kernel, tie_embeddings,
    }
    rt_weight_conventions {
        abi_version, ffn_activation, gd_conv_activation, gd_gate_activation, gd_conv_layout,
        gd_l2_eps, norm_offset,
    }
    rt_mlx_settings {
        abi_version, attn_read, moe_path, profile, ignored_prefix_count, test_arm, math,
        gd_token, ignored_prefixes,
    }
    rt_overlap_stats { on, held, enqueued, used, dropped }
    rt_memory_stats { active_bytes, cache_bytes, peak_active_bytes, cache_limit_bytes }
    rt_error { status, message }
    rt_pool_desc { page_tokens, page_count, host_page_count, snapshot_count, max_in_flight, executor }
    rt_engine_caps {
        abi_version, layer_count, attention_layers, recurrent_layers, max_kv_heads, max_head_dim,
        page_tokens, page_count, snapshot_count, determinism_modes, max_in_flight, executor,
        page_bytes, snapshot_bytes, page_dtype, snapshot_dtype,
    }
    rt_page_ref { index, generation }
    rt_snapshot_ref { index, generation }
    rt_embed_ref { index, generation }
    rt_embed_span { query_offset, rows, embed, embed_row, reserved }
    rt_sample_spec { kind, temperature, top_p, top_k, seed }
    rt_seq_plan {
        seq_id, query_len, context_len, first_position, block_offset, block_count, flags,
        snapshot_in, snapshot_out, sample, draft_offset, draft_count, emit_logits, reserved,
        embed_offset, embed_count,
    }
    rt_step_plan {
        abi_version, mode, plan_id, seqs, seq_count, token_count, tokens, cu_seqlens, block_table,
        block_table_len, draft_token_count, draft_tokens, embed_spans, embed_span_count,
        reserved_v3,
    }
    rt_seq_result { seq_id, token_offset, token_count, accepted_drafts, status, snapshot_out }
    rt_step_result {
        plan_id, status, seq_count, seqs, seq_capacity, token_capacity, tokens, token_count,
        reserved, logits, logits_capacity, logits_count, encode_ns, gpu_ns, receipt_sha256,
    }
    rt_step_detail {
        ticket, prev_ticket, submit_ns, start_ns, exec_end_ns, done_ns, collect_ns, gap_ns,
        prev_callback_ns, submit_cost_ns, receipt_ns, gpu_ns, digest_check_ns, seq_count, failed_seqs,
        tokens_out,
        queue_depth, failure, reserved,
    }
    rt_accel_arch {
        kind, known, families_asked, families, features_probed, features, arch_id, note,
    }
    rt_substrate {
        os, arch, logical_cores, perf_cores, memory_bytes, page_bytes, backends, known, reserved,
        cpu_name,
    }
    rt_accel {
        kind, unified_memory, working_set_bytes, max_buffer_bytes, known, reserved, name,
    }
};

fn compare(header: &[u32]) -> Result<(), OmError> {
    if header.len() != LAYOUT.len() {
        return Err(OmError::Refused(format!(
            "abi.layout: the Rust mirror and rt_abi.h list a different number of fields \
             (rust={}, header={})",
            LAYOUT.len(),
            header.len()
        )));
    }
    for ((name, rust), header) in LAYOUT.iter().zip(header) {
        if *rust as u64 != u64::from(*header) {
            return Err(OmError::Refused(format!(
                "abi.layout: the Rust mirror and rt_abi.h disagree (field={name}, rust={rust}, \
                 header={header})"
            )));
        }
    }
    Ok(())
}

/// Compare this mirror with the header as the C++ compiler laid it out, and
/// with the header's ABI version. To be called before the first descriptor
/// crosses into C.
pub fn verify_layout() -> Result<(), OmError> {
    let (version, header) = crate::ffi::abi_layout();
    if version != RT_ABI_VERSION {
        return Err(OmError::Refused(format!(
            "abi.version: the Rust mirror and rt_abi.h are different ABI versions \
             (rust={RT_ABI_VERSION}, header={version})"
        )));
    }
    compare(&header)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mirror_has_the_layout_the_compiler_gave_the_header() {
        verify_layout().unwrap();
        let (_, header) = crate::ffi::abi_layout();
        assert_eq!(header.len(), LAYOUT.len());
        assert_eq!(header.len(), 258, "232 fields and 26 struct sizes");
    }

    /// Two fields of one width that trade places inside a hardware record are
    /// named (outside audit 2026-12-19, ONE_MIND.md 8.4.21).
    #[test]
    fn a_moved_field_of_the_hardware_records_is_named() {
        let at = |name: &str| LAYOUT.iter().position(|(n, _)| *n == name).unwrap();
        let (_, header) = crate::ffi::abi_layout();
        let mut moved = header.clone();
        moved.swap(at("rt_substrate.page_bytes"), at("rt_substrate.backends"));
        assert_eq!(
            compare(&moved).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h disagree (field=rt_substrate.page_bytes, \
             rust=24, header=28)"
        );
        let mut moved = header;
        moved.swap(
            at("rt_accel.working_set_bytes"),
            at("rt_accel.max_buffer_bytes"),
        );
        assert_eq!(
            compare(&moved).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h disagree (field=rt_accel.working_set_bytes, \
             rust=8, header=16)"
        );
        assert_eq!(LAYOUT[at("sizeof(rt_substrate)")].1, 136);
        assert_eq!(LAYOUT[at("sizeof(rt_accel)")].1, 128);
    }

    #[test]
    fn a_moved_field_is_named() {
        let (_, mut header) = crate::ffi::abi_layout();
        // rt_layer_desc.window and .position_scheme are both u32: swapping
        // them keeps every size and moves two offsets.
        header.swap(2, 3);
        assert_eq!(
            compare(&header).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h disagree (field=rt_layer_desc.window, \
             rust=8, header=12)"
        );
        header.pop();
        assert_eq!(
            compare(&header).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h list a different number of fields \
             (rust=258, header=257)"
        );
    }
}

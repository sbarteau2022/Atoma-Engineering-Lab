//! Raw mirror of `native/rt/rt_abi.h`. Evidence label: PROPOSED.
//!
//! This module contains only `#[repr(C)]` types, constants and `extern "C"`
//! declarations. Safe wrappers live in `engine.rs`. Every struct size is pinned
//! by a compile-time assertion that must match the header's static asserts.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void};

pub const RT_ABI_VERSION: u32 = 3;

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

pub const RT_EXECUTOR_REFERENCE: u32 = 1;
pub const RT_EXECUTOR_MLX: u32 = 2;

pub const RT_MODE_DETERMINISTIC: u32 = 1;
pub const RT_MODE_FAST: u32 = 2;

pub const RT_SAMPLE_GREEDY: u32 = 0;
pub const RT_SAMPLE_SEEDED: u32 = 1;

#[repr(C)]
pub struct rt_engine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rt_error {
    pub status: i32,
    pub message: [c_char; 256],
}

impl Default for rt_error {
    fn default() -> Self {
        Self {
            status: RT_OK,
            message: [0; 256],
        }
    }
}

/// ABI v2 per-layer geometry; rules in `rt_abi.h`.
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

impl Default for rt_layer_desc {
    fn default() -> Self {
        Self {
            kind: 0,
            mlp_kind: 0,
            window: 0,
            position_scheme: RT_POS_NONE,
            q_heads: 0,
            kv_heads: 0,
            head_dim: 0,
            rope_dims: 0,
            rope_split: 0,
            rope_freq_dims: 0,
            rope_layout: 0,
            kv_source: -1,
            rope_theta: 0.0,
            attn_scale: 0.0,
            state_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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

pub const RT_INJECT_INPUT: u32 = 0;
pub const RT_INJECT_AFTER_LAYER: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct rt_injection {
    pub site: u32,
    pub layer: u32,
    pub level: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct rt_pool_desc {
    pub page_tokens: u32,
    pub page_count: u32,
    pub host_page_count: u32,
    pub snapshot_count: u32,
    pub max_in_flight: u32,
    pub executor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    /// Bytes of one page in `page_dtype` (elements x element size).
    pub page_bytes: u64,
    pub snapshot_bytes: u64,
    /// `RT_DTYPE_*` of the pool's KV elements (B1).
    pub page_dtype: u32,
    /// `RT_DTYPE_*` of the pool's recurrent-state elements (B1).
    pub snapshot_dtype: u32,
}

/// One KV slot of a page (see `rt_abi.h`, "State export/import").
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rt_kv_slot_desc {
    pub base_float: u64,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub model_layer: u32,
    pub reserved0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rt_page_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rt_snapshot_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rt_host_ref {
    pub slot: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rt_embed_ref {
    pub index: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct rt_embed_span {
    pub query_offset: u32,
    pub rows: u32,
    pub embed: rt_embed_ref,
    pub embed_row: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct rt_sample_spec {
    pub kind: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct rt_seq_result {
    pub seq_id: u64,
    pub token_offset: u32,
    pub token_count: u32,
    pub accepted_drafts: u32,
    pub status: i32,
    pub snapshot_out: rt_snapshot_ref,
}

#[repr(C)]
#[derive(Clone, Copy)]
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct rt_engine_stats {
    pub in_flight: u32,
    pub pages_free: u32,
    pub pages_used: u32,
    pub pages_pinned: u32,
    pub host_slots_free: u32,
    pub snapshots_free: u32,
    pub submitted: u64,
    pub completed: u64,
    pub rejected: u64,
}

pub type rt_complete_fn = Option<unsafe extern "C" fn(ctx: *mut c_void, ticket: u64)>;

/// Tensor naming: standard safetensors hybrid-MoE layout (rt_abi.h).
pub const RT_TENSORS_SAFETENSORS_V1: u32 = 1;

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

// Layout pins: must equal the RT_STATIC_ASSERT values in rt_abi.h.
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<rt_error>() == 260);
    assert!(size_of::<rt_layer_desc>() == 64);
    assert!(size_of::<rt_tppe_desc>() == 88);
    assert!(size_of::<rt_injection>() == 16);
    assert!(size_of::<rt_model_desc>() == 104);
    assert!(size_of::<rt_pool_desc>() == 24);
    assert!(size_of::<rt_engine_caps>() == 72);
    assert!(size_of::<rt_page_ref>() == 8);
    assert!(size_of::<rt_kv_slot_desc>() == 24);
    assert!(size_of::<rt_snapshot_ref>() == 8);
    assert!(size_of::<rt_host_ref>() == 8);
    assert!(size_of::<rt_embed_ref>() == 8);
    assert!(size_of::<rt_embed_span>() == 24);
    assert!(size_of::<rt_sample_spec>() == 24);
    assert!(size_of::<rt_seq_plan>() == 96);
    assert!(size_of::<rt_step_plan>() == 88);
    assert!(size_of::<rt_seq_result>() == 32);
    assert!(size_of::<rt_step_result>() == 120);
    assert!(size_of::<rt_engine_stats>() == 48);
    assert!(size_of::<rt_quant_rule>() == 16);
    assert!(size_of::<rt_weights_desc>() == 104);
};

#[cfg(feature = "rt-engine")]
extern "C" {
    pub fn rt_abi_version() -> u32;
    pub fn rt_version() -> *const c_char;
    pub fn rt_engine_create(
        model: *const rt_model_desc,
        pool: *const rt_pool_desc,
        on_complete: rt_complete_fn,
        ctx: *mut c_void,
        err: *mut rt_error,
    ) -> *mut rt_engine;
    pub fn rt_engine_create_weighted(
        model: *const rt_model_desc,
        weights: *const rt_weights_desc,
        pool: *const rt_pool_desc,
        on_complete: rt_complete_fn,
        ctx: *mut c_void,
        err: *mut rt_error,
    ) -> *mut rt_engine;
    pub fn rt_engine_destroy(engine: *mut rt_engine);
    pub fn rt_engine_describe(
        engine: *const rt_engine,
        out: *mut rt_engine_caps,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_engine_stats_get(
        engine: *const rt_engine,
        out: *mut rt_engine_stats,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_submit(
        engine: *mut rt_engine,
        plan: *const rt_step_plan,
        ticket: *mut u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_collect(
        engine: *mut rt_engine,
        ticket: u64,
        out: *mut rt_step_result,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_alloc(
        engine: *mut rt_engine,
        count: u32,
        out: *mut rt_page_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_free(
        engine: *mut rt_engine,
        pages: *const rt_page_ref,
        count: u32,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_copy(
        engine: *mut rt_engine,
        src: rt_page_ref,
        dst: rt_page_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_spill(
        engine: *mut rt_engine,
        page: rt_page_ref,
        out: *mut rt_host_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_restore(
        engine: *mut rt_engine,
        host: rt_host_ref,
        out: *mut rt_page_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_alloc(
        engine: *mut rt_engine,
        count: u32,
        out: *mut rt_snapshot_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_free(
        engine: *mut rt_engine,
        snaps: *const rt_snapshot_ref,
        count: u32,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_kv_slot_count(engine: *const rt_engine) -> u32;
    pub fn rt_kv_slot_get(
        engine: *const rt_engine,
        index: u32,
        out: *mut rt_kv_slot_desc,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_read(
        engine: *mut rt_engine,
        page: rt_page_ref,
        out: *mut f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_write(
        engine: *mut rt_engine,
        page: rt_page_ref,
        input: *const f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_read(
        engine: *mut rt_engine,
        snap: rt_snapshot_ref,
        out: *mut f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_write(
        engine: *mut rt_engine,
        snap: rt_snapshot_ref,
        input: *const f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_read_raw(
        engine: *mut rt_engine,
        page: rt_page_ref,
        out: *mut u8,
        bytes: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_page_write_raw(
        engine: *mut rt_engine,
        page: rt_page_ref,
        input: *const u8,
        bytes: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_read_raw(
        engine: *mut rt_engine,
        snap: rt_snapshot_ref,
        out: *mut u8,
        bytes: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_snapshot_write_raw(
        engine: *mut rt_engine,
        snap: rt_snapshot_ref,
        input: *const u8,
        bytes: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_pool_init(
        engine: *mut rt_engine,
        slot_count: u32,
        max_rows: u32,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_alloc(
        engine: *mut rt_engine,
        count: u32,
        out: *mut rt_embed_ref,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_free(
        engine: *mut rt_engine,
        embeds: *const rt_embed_ref,
        count: u32,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_write(
        engine: *mut rt_engine,
        embed: rt_embed_ref,
        rows: u32,
        input: *const f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_read(
        engine: *mut rt_engine,
        embed: rt_embed_ref,
        rows: u32,
        out: *mut f32,
        floats: u64,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_embed_stats_get(
        engine: *const rt_engine,
        slot_count: *mut u32,
        max_rows: *mut u32,
        free_count: *mut u32,
        pinned_count: *mut u32,
        err: *mut rt_error,
    ) -> i32;
    pub fn rt_submit_with_embeds(
        engine: *mut rt_engine,
        plan: *const rt_step_plan,
        embeds: *const rt_embed_ref,
        embed_count: u32,
        ticket: *mut u64,
        err: *mut rt_error,
    ) -> i32;
}

/// Read the NUL-terminated message from an `rt_error`.
pub fn error_message(err: &rt_error) -> String {
    let bytes: Vec<u8> = err
        .message
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
